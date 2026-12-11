//! Tier 3 Multi-Threaded ReBeL / CFR+ Gin Rummy Solver.
//! Combines:
//!   1. Sequence-Aware Neural `BeliefNet` Posterior + Calibrated Importance Sampling
//!   2. Joint 2-Ply `(Take -> Optimal Discard/Knock)` Root Expansion
//!   3. Exact Deterministic Knock Showdowns (`defend_best_mask`)
//!   4. Exact Late-Game / Wall Endgame Solver (`stock <= 6`)
//!   5. Public-Belief `ApexValueNet` + Second-Order Theory-of-Mind Blending
//!   6. Regularized CFR+ Equilibrium Refinement + Online Exploitative Adaptation

use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::thread;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[cfg(not(target_arch = "wasm32"))]
struct Timer(Instant);
#[cfg(not(target_arch = "wasm32"))]
impl Timer {
    #[inline]
    fn start() -> Self {
        Self(Instant::now())
    }
    #[inline]
    fn elapsed_ms(&self) -> u64 {
        self.0.elapsed().as_millis() as u64
    }
}

#[cfg(target_arch = "wasm32")]
struct Timer;
#[cfg(target_arch = "wasm32")]
impl Timer {
    #[inline]
    fn start() -> Self {
        Self
    }
    #[inline]
    fn elapsed_ms(&self) -> u64 {
        0
    }
}

use crate::belief::{
    enumerate_worlds_exact, sample_worlds_mcmc, MatchOpponentProfile, OppArchetype, PublicInfo,
    World,
};
use crate::belief_net::{dw_to_bin, get_global_belief_ensemble, DW_BINS};
use crate::cards::{analyze_mask, deadwood_mask, Rng};
use crate::cfr::{solve_subgame_cfr, NUM_REGIMES};
use crate::endgame::{eval_endgame_world_with_policy, solve_endgame_cfr};
use crate::eval::{
    apex_rollout_action, apex_rollout_action_with_policy, best_discard_11_top_k,
    should_knock_rollout, ApexWeights, ContKnockPolicy, MatchEquity,
};
use crate::game::{settle_knock_fast, Action, FastState, LogKind, Phase, PlayerView, ResultKind};
use crate::nn::{sigmoid, Mlp};
use crate::seq_belief::{get_global_seq_belief_net, SeqBeliefNet};
use crate::two_tower_value::{
    build_match_equity_lut, extract_plan_features, extract_world_features,
    get_global_two_tower_net, EncodedPlan, EncodedWorld, TwoTowerValueNet, PLAN_IN, PTS_BINS,
    WORLD_IN,
};
use crate::value_net::{
    extract_value_features, forward_batch_value_ensemble, get_global_value_ensemble,
    SecondOrderInfo, VALUE_IN, VALUE_OUT,
};

#[derive(Clone, Debug)]
pub struct SearchConfig {
    pub stage1_worlds: usize,
    pub stage2_worlds: usize,
    pub extra_batch_worlds: usize,
    pub max_extra_batches: usize,
    pub keep_top: usize,
    pub clear_z: f64,
    pub eval_all_candidates: bool,
    pub threads: usize,
    pub match_equity: bool,
    pub continue_edge: f64,
    pub use_neural: bool,
    pub use_cfr: bool,
    pub use_endgame: bool,
    pub use_endgame_cfr: bool,
    /// Blend weight on `ApexValueNet` Public-Belief evaluation for non-knock plans (`0.0..0.5`).
    pub neural_value_blend: f64,
    /// Geometric Radon-Nikodym tilt exponent aligning sampled world deadwood to `BeliefNet`.
    pub rn_exponent: f64,
    /// Optional explicit single-model overrides (used when pitting Gen k+1 vs Gen k in the same process!).
    pub belief_net_override: Option<Arc<Mlp>>,
    pub value_net_override: Option<Arc<Mlp>>,
    /// Optional multi-model ensemble overrides (takes precedence over single-model override when non-empty!).
    pub belief_ensemble_override: Option<Vec<Arc<Mlp>>>,
    pub value_ensemble_override: Option<Vec<Arc<Mlp>>>,
    /// Optional Phase 4B Causal Sequence BeliefNet override.
    pub seq_belief_override: Option<Arc<SeqBeliefNet>>,
    /// Optional Phase 4C World-Conditional Two-Tower `ValueNet` override.
    pub two_tower_override: Option<Arc<TwoTowerValueNet>>,
    /// Blend weight on Phase 4C `TwoTowerValueNet` vs full rollout (`0.0` = off, `0.70` = hybrid, `1.0` = pure leaf!).
    pub two_tower_blend: f64,
    pub weights: ApexWeights,
}

impl SearchConfig {
    /// Full-strength localhost Tier 4 Grandmaster config (~120–320ms on 18 cores, up to 54,000 worlds!).
    pub fn grandmaster() -> Self {
        Self {
            stage1_worlds: 3600,
            stage2_worlds: 14400,
            extra_batch_worlds: 12000,
            max_extra_batches: 3,
            keep_top: 5,
            clear_z: 2.65,
            eval_all_candidates: false,
            threads: 0,
            match_equity: true,
            continue_edge: 0.0, // Audit #3: clean zero bias (undercut tail is now exact via Wang-Landau MCMC!)
            use_neural: true,
            use_cfr: false,     // Audit #4: drop inert/noisy regime CFR+
            use_endgame: true,
            use_endgame_cfr: true,
            neural_value_blend: 0.45,
            rn_exponent: 0.45,  // Post-merge global RN alignment preserving exact dw=1..10 tail!
            belief_net_override: None,
            value_net_override: None,
            belief_ensemble_override: None,
            value_ensemble_override: None,
            seq_belief_override: None,
            two_tower_override: None,
            two_tower_blend: 0.45,
            weights: ApexWeights::default(),
        }
    }

    /// Coach analysis config: evaluates EVERY legal move accurately on 1 thread
    /// (Coach parallelizes across all turns of the hand concurrently!).
    pub fn coach_single_turn() -> Self {
        Self {
            stage1_worlds: 0,
            stage2_worlds: 3600,
            extra_batch_worlds: 0,
            max_extra_batches: 0,
            keep_top: 32,
            clear_z: 99.0,
            eval_all_candidates: true,
            threads: 1,
            match_equity: true,
            continue_edge: 0.0,
            use_neural: true,
            use_cfr: false,
            use_endgame: true,
            use_endgame_cfr: true,
            neural_value_blend: 0.45,
            rn_exponent: 0.45,
            belief_net_override: None,
            value_net_override: None,
            belief_ensemble_override: None,
            value_ensemble_override: None,
            seq_belief_override: None,
            two_tower_override: None,
            two_tower_blend: 0.45,
            weights: ApexWeights::default(),
        }
    }

    /// Tournament benchmark config (fast enough for hundreds of full matches while ultra-strong).
    pub fn tournament() -> Self {
        Self {
            stage1_worlds: 320,
            stage2_worlds: 960,
            extra_batch_worlds: 600,
            max_extra_batches: 2,
            keep_top: 4,
            clear_z: 2.15,
            eval_all_candidates: false,
            threads: 1,
            match_equity: true,
            continue_edge: 0.0,
            use_neural: true,
            use_cfr: false,
            use_endgame: true,
            use_endgame_cfr: true,
            neural_value_blend: 0.45,
            rn_exponent: 0.45,
            belief_net_override: None,
            value_net_override: None,
            belief_ensemble_override: None,
            value_ensemble_override: None,
            seq_belief_override: None,
            two_tower_override: None,
            two_tower_blend: 0.45,
            weights: ApexWeights::default(),
        }
    }

    /// Self-play data generation config (blazing fast for generating hundreds of thousands of ReBeL targets!).
    pub fn self_play_gen() -> Self {
        Self {
            stage1_worlds: 120,
            stage2_worlds: 360,
            extra_batch_worlds: 0,
            max_extra_batches: 0,
            keep_top: 4,
            clear_z: 99.0,
            eval_all_candidates: false,
            threads: 1,
            match_equity: true,
            continue_edge: 0.0,
            use_neural: true,
            use_cfr: false,
            use_endgame: true,
            use_endgame_cfr: true,
            neural_value_blend: 0.45,
            rn_exponent: 0.45,
            belief_net_override: None,
            value_net_override: None,
            belief_ensemble_override: None,
            value_ensemble_override: None,
            seq_belief_override: None,
            two_tower_override: None,
            two_tower_blend: 0.45,
            weights: ApexWeights::default(),
        }
    }

    /// Heavy tournament config (near-Grandmaster strength for final validation).
    pub fn tournament_heavy() -> Self {
        Self {
            stage1_worlds: 540,
            stage2_worlds: 2000,
            extra_batch_worlds: 1200,
            max_extra_batches: 2,
            keep_top: 4,
            clear_z: 2.25,
            eval_all_candidates: false,
            threads: 1,
            match_equity: true,
            continue_edge: 0.0,
            use_neural: true,
            use_cfr: false,
            use_endgame: true,
            use_endgame_cfr: true,
            neural_value_blend: 0.45,
            rn_exponent: 0.45,
            belief_net_override: None,
            value_net_override: None,
            belief_ensemble_override: None,
            value_ensemble_override: None,
            seq_belief_override: None,
            two_tower_override: None,
            two_tower_blend: 0.45,
            weights: ApexWeights::default(),
        }
    }

    /// Browser WASM live config: full Tier 4 engine (tournament strength, ~100-220ms/move in-browser).
    pub fn wasm_live() -> Self {
        Self {
            stage1_worlds: 280,
            stage2_worlds: 920,
            extra_batch_worlds: 560,
            max_extra_batches: 2,
            keep_top: 4,
            clear_z: 2.15,
            eval_all_candidates: false,
            threads: 1,
            match_equity: true,
            continue_edge: 0.0,
            use_neural: true,
            use_cfr: false,
            use_endgame: true,
            use_endgame_cfr: true,
            neural_value_blend: 0.45,
            rn_exponent: 0.45,
            belief_net_override: None,
            value_net_override: None,
            belief_ensemble_override: None,
            value_ensemble_override: None,
            seq_belief_override: None,
            two_tower_override: None,
            two_tower_blend: 0.45,
            weights: ApexWeights::default(),
        }
    }

    /// Browser WASM multi-worker pool config scaling world depth with active Web Workers.
    pub fn wasm_live_pool(num_workers: usize) -> Self {
        let n = num_workers.clamp(1, 8);
        if n <= 1 {
            return Self::wasm_live();
        }
        Self {
            stage1_worlds: (280 * n).min(2400),
            stage2_worlds: (920 * n).min(8000),
            extra_batch_worlds: (560 * n).min(5600),
            max_extra_batches: if n >= 4 { 3 } else { 2 },
            keep_top: if n >= 4 { 5 } else { 4 },
            clear_z: if n >= 4 { 2.45 } else { 2.15 },
            threads: n,
            ..Self::wasm_live()
        }
    }

    /// Browser WASM Coach config: evaluates every legal move per turn in ~1-3s total client-side.
    pub fn coach_wasm() -> Self {
        Self {
            stage1_worlds: 0,
            stage2_worlds: 720,
            extra_batch_worlds: 0,
            max_extra_batches: 0,
            keep_top: 32,
            clear_z: 99.0,
            eval_all_candidates: true,
            threads: 1,
            match_equity: true,
            continue_edge: 0.0,
            use_neural: true,
            use_cfr: false,
            use_endgame: true,
            use_endgame_cfr: true,
            neural_value_blend: 0.45,
            rn_exponent: 0.45,
            belief_net_override: None,
            value_net_override: None,
            belief_ensemble_override: None,
            value_ensemble_override: None,
            seq_belief_override: None,
            two_tower_override: None,
            two_tower_blend: 0.45,
            weights: ApexWeights::default(),
        }
    }

    /// Pure v1 Apex (non-neural, non-CFR) baseline for apples-to-apples Tier 3 vs Tier 1 A/B comparison!
    pub fn v1_baseline() -> Self {
        Self {
            use_neural: false,
            use_cfr: false,
            use_endgame: false,
            use_endgame_cfr: false,
            neural_value_blend: 0.0,
            two_tower_blend: 0.0,
            rn_exponent: 0.0,
            ..Self::tournament()
        }
    }
}

#[derive(Clone, Debug)]
pub struct CandidateEval {
    pub action: Action,
    pub win_prob: f64,
    pub expected_pts: f64,
    pub se_win_prob: f64,
    pub undercut_prob: Option<f64>,
    pub gin_prob: f64,
    pub cfr_prob: f64,
    pub worlds: usize,
}

#[derive(Clone, Debug)]
pub struct SearchResult {
    pub best_action: Action,
    pub candidates: Vec<CandidateEval>,
    pub total_worlds: usize,
    pub elapsed_ms: u64,
    pub opp_est_dw: f64,
    pub opp_knock_threat: f64,
    pub cfr_value: f64,
    pub cfr_entropy: f64,
    pub neural_active: bool,
    pub endgame_active: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Plan {
    root_action: Action,
    followup: Option<Action>,
    cont_policy: ContKnockPolicy,
}

#[derive(Clone)]
struct StockCardOption {
    knock_info: Option<(u8, Vec<crate::cards::Meld>)>,
    encoded_plan: Option<EncodedPlan>,
}

#[derive(Clone)]
struct PlanPrepared {
    plan: Plan,
    knock_info: Option<(u8, Vec<crate::cards::Meld>)>,
    /// Optional legacy neural Public-Belief evaluation of the resulting 10-card state
    neural_pbs_wp: Option<f64>,
    neural_pbs_pts: Option<f64>,
    /// Stock Expectimax cache: for `Action::Stock`, neural-selected optimal 1st-ply discard for each drawn card `0..52` (-1 if none).
    stock_best_disc: Option<[i8; 52]>,
    /// Phase 4C World-Conditional `TwoTowerValueNet` pre-encoded plan (`PlanTower` run ONCE per move!).
    encoded_plan: Option<EncodedPlan>,
    /// Phase 4C `TwoTowerValueNet` Stock Expectimax options indexed by drawn stock card `0..52`.
    stock_tt: Option<Arc<Vec<Vec<StockCardOption>>>>,
}

/// Extracts our own Second-Order Belief exposure from the public log (`my_known_taken`, `my_recent_discs`).
pub fn extract_my_second_order(v: &PlayerView) -> SecondOrderInfo {
    let mut my_known_taken_mask = 0u64;
    let mut my_recent_disc_mask = 0u64;
    let mut my_takes_count = 0usize;
    let n = v.log.len();
    for (idx, e) in v.log.iter().enumerate() {
        if e.p != v.me {
            continue;
        }
        match e.kind {
            LogKind::Take(c) => {
                my_known_taken_mask |= 1u64 << c;
                my_takes_count += 1;
            }
            LogKind::Disc { c, .. } => {
                my_known_taken_mask &= !(1u64 << c);
                if n.saturating_sub(idx) <= 8 {
                    my_recent_disc_mask |= 1u64 << c;
                }
            }
            _ => {}
        }
    }
    SecondOrderInfo {
        my_known_taken_mask,
        my_recent_disc_mask,
        my_takes_count,
        just_discarded: None,
    }
}

fn build_plans(v: &PlayerView, include_non_knock_gin: bool) -> Vec<Plan> {
    match v.phase {
        Phase::Forced => vec![Plan {
            root_action: Action::Stock,
            followup: None,
            cont_policy: ContKnockPolicy::Balanced,
        }],
        Phase::First | Phase::Draw => {
            let alt = if v.phase == Phase::First {
                Action::Pass
            } else {
                Action::Stock
            };
            let mut plans = Vec::with_capacity(24);
            plans.push(Plan {
                root_action: alt,
                followup: None,
                cont_policy: ContKnockPolicy::Balanced,
            });
            let cur_dw = deadwood_mask(v.hand_mask);
            let legal_knock = v.knock_limit.min(10);
            if !include_non_knock_gin && legal_knock >= 1 && cur_dw <= legal_knock.saturating_add(8) {
                plans.push(Plan {
                    root_action: alt,
                    followup: None,
                    cont_policy: ContKnockPolicy::GinHunt,
                });
            }
            let top = v.top_pile();
            let h11 = v.hand_mask | (1u64 << top);
            let mut min_dw = 255u8;
            let mut opts = Vec::with_capacity(10);
            for &c in &v.hand {
                let dw = deadwood_mask(h11 ^ (1u64 << c));
                if dw < min_dw {
                    min_dw = dw;
                }
                opts.push((c, dw));
            }
            for (c, dw) in opts {
                if dw == 0 {
                    plans.push(Plan {
                        root_action: Action::Take,
                        followup: Some(Action::Disc { c, knock: true }),
                        cont_policy: ContKnockPolicy::Balanced,
                    });
                } else {
                    if dw <= legal_knock {
                        plans.push(Plan {
                            root_action: Action::Take,
                            followup: Some(Action::Disc { c, knock: true }),
                            cont_policy: ContKnockPolicy::Balanced,
                        });
                    }
                    if dw <= min_dw + 14 {
                        plans.push(Plan {
                            root_action: Action::Take,
                            followup: Some(Action::Disc { c, knock: false }),
                            cont_policy: ContKnockPolicy::Balanced,
                        });
                    }
                }
            }
            plans
        }
        Phase::Disc => {
            let legal_knock = v.knock_limit.min(10);
            let mut plans = Vec::with_capacity(26);
            let mut disc_dws: Vec<(u8, u8)> = Vec::with_capacity(11);
            let mut has_legal_nongin_knock = false;
            for &c in &v.hand {
                if c as i8 == v.taken {
                    continue;
                }
                let dw = deadwood_mask(v.hand_mask ^ (1u64 << c));
                disc_dws.push((c, dw));
                if dw == 0 {
                    plans.push(Plan {
                        root_action: Action::Disc { c, knock: true },
                        followup: None,
                        cont_policy: ContKnockPolicy::Balanced,
                    });
                    if include_non_knock_gin {
                        plans.push(Plan {
                            root_action: Action::Disc { c, knock: false },
                            followup: None,
                            cont_policy: ContKnockPolicy::Balanced,
                        });
                    }
                } else {
                    if dw <= legal_knock {
                        has_legal_nongin_knock = true;
                        plans.push(Plan {
                            root_action: Action::Disc { c, knock: true },
                            followup: None,
                            cont_policy: ContKnockPolicy::Balanced,
                        });
                    }
                    plans.push(Plan {
                        root_action: Action::Disc { c, knock: false },
                        followup: None,
                        cont_policy: ContKnockPolicy::Balanced,
                    });
                }
            }
            // Multi-threshold policy-family maximization (outer-max across sampled worlds!):
            // Whenever a legal non-Gin knock exists, compare Knocking against BOTH GinHunt
            // and FastKnock continuations for our lowest-deadwood non-knock discards!
            if has_legal_nongin_knock && !include_non_knock_gin {
                disc_dws.sort_unstable_by_key(|&(_, dw)| dw);
                for &(c, dw) in disc_dws.iter().take(2) {
                    if dw > 0 {
                        plans.push(Plan {
                            root_action: Action::Disc { c, knock: false },
                            followup: None,
                            cont_policy: ContKnockPolicy::GinHunt,
                        });
                        plans.push(Plan {
                            root_action: Action::Disc { c, knock: false },
                            followup: None,
                            cont_policy: ContKnockPolicy::FastKnock,
                        });
                    }
                }
            }
            plans
        }
        Phase::Over => vec![],
    }
}

fn prepare_plans(
    v: &PlayerView,
    info: &PublicInfo,
    profile: &MatchOpponentProfile,
    plans: &[Plan],
    value_nets: &[Arc<Mlp>],
    two_tower: Option<&TwoTowerValueNet>,
    two_tower_blend: f64,
    w: &ApexWeights,
    match_equity: bool,
) -> Vec<PlanPrepared> {
    let base_s2 = extract_my_second_order(v);
    let mut pile_mask = 0u64;
    for &c in &v.pile {
        pile_mask |= 1u64 << c;
    }

    let use_tt = two_tower.is_some() && two_tower_blend > 0.0 && v.stock_count > 6;
    let has_vnet = !use_tt && !value_nets.is_empty() && v.stock_count > 6;

    // 1. Stock Expectimax (Audit #7): for EVERY unseen card `sc` in Phase::Draw,
    // evaluate top-3 post-draw discards in ONE batched AMX GEMM and take MAX over discards
    // so `Stock` competes fairly against 2-ply `Take`, while caching `best_stock_disc[sc]`!
    let mut stock_best_disc_cache = [-1i8; 52];
    let mut has_stock_disc_cache = false;
    let stock_neural_ev: Option<(f64, f64)> = if has_vnet && v.phase == Phase::Draw {
        let unseen = &info.unseen;
        if !unseen.is_empty() {
            let def_mult = w.def_base + w.def_stage_slope * info.stage as f64;
            let mut batch_x: Vec<f32> = Vec::with_capacity(unseen.len() * 3 * VALUE_IN);
            let mut card_meta: Vec<(u8, f64, usize, usize, Option<(u8, f64, f64)>)> =
                Vec::with_capacity(unseen.len());
            let mut disc_cards: Vec<u8> = Vec::with_capacity(unseen.len() * 3);
            let mut feat_buf = [0.0f32; VALUE_IN];
            let eq = MatchEquity::global();

            for &sc in unseen {
                let p_stock = (1.0 - info.hold_prob[sc as usize]).clamp(0.05, 1.0);
                let h11 = v.hand_mask | (1u64 << sc);
                let seen_after = info.seen_mask | (1u64 << sc);
                let (top_c, top_dw, k) = best_discard_11_top_k(
                    h11,
                    -1,
                    seen_after,
                    info.known_opp_mask,
                    info.opp_disc_mask,
                    info.opp_decl_mask,
                    info.stage + 1,
                    def_mult,
                    w,
                    Some(&info.card_danger),
                    v.knock_limit,
                );
                if k >= 1 && top_dw[0] == 0 {
                    // Instant Gin if we draw `sc`!
                    let est_opp_dw = info.neural.as_ref().map(|b| b.est_dw).unwrap_or(24.0);
                    let gin_pts = 25.0 + est_opp_dw;
                    let gin_wp = eq.signed_points_equity_to_target(
                        v.score[0],
                        v.score[1],
                        v.target_score,
                        v.dealer,
                        v.me,
                        gin_pts.round() as i32,
                    );
                    card_meta.push((sc, p_stock, 0, 0, Some((top_c[0], gin_wp, gin_pts))));
                    continue;
                }
                let start_row = disc_cards.len();
                for j in 0..k {
                    let dc = top_c[j];
                    let h10 = h11 ^ (1u64 << dc);
                    let mut s2 = base_s2;
                    s2.my_known_taken_mask &= !(1u64 << dc);
                    s2.just_discarded = Some(dc);
                    extract_value_features(
                        h10,
                        pile_mask | (1u64 << dc),
                        info.stage + 1,
                        v.stock_count.saturating_sub(1),
                        v.score[0],
                        v.score[1],
                        v.dealer == v.me,
                        info,
                        info.neural.as_ref(),
                        &s2,
                        profile,
                        &mut feat_buf,
                    );
                    batch_x.extend_from_slice(&feat_buf);
                    disc_cards.push(dc);
                }
                card_meta.push((sc, p_stock, start_row, k, None));
            }

            let out = if !disc_cards.is_empty() {
                forward_batch_value_ensemble(value_nets, &batch_x, disc_cards.len())
            } else {
                Vec::new()
            };

            let mut wsum = 0.0;
            let mut wp_sum = 0.0;
            let mut pts_sum = 0.0;
            for (sc, pw, start_row, k, instant_gin) in card_meta {
                if let Some((dc, g_wp, g_pts)) = instant_gin {
                    stock_best_disc_cache[sc as usize] = dc as i8;
                    wsum += pw;
                    wp_sum += pw * g_wp;
                    pts_sum += pw * g_pts;
                } else if k > 0 {
                    let mut best_obj = f64::NEG_INFINITY;
                    let mut best_wp = 0.5;
                    let mut best_pts = 0.0;
                    let mut best_dc = disc_cards[start_row];
                    for j in 0..k {
                        let r_idx = start_row + j;
                        let row = &out[r_idx * VALUE_OUT..(r_idx + 1) * VALUE_OUT];
                        let wp = (sigmoid(row[0]) as f64).clamp(0.001, 0.999);
                        let pts = (row[1] as f64 * 40.0).clamp(-90.0, 90.0);
                        let obj = plan_objective(wp, pts, match_equity);
                        if obj > best_obj {
                            best_obj = obj;
                            best_wp = wp;
                            best_pts = pts;
                            best_dc = disc_cards[r_idx];
                        }
                    }
                    stock_best_disc_cache[sc as usize] = best_dc as i8;
                    wsum += pw;
                    wp_sum += pw * best_wp;
                    pts_sum += pw * best_pts;
                }
            }
            has_stock_disc_cache = true;
            Some((wp_sum / wsum.max(1e-9), pts_sum / wsum.max(1e-9)))
        } else {
            None
        }
    } else {
        None
    };

    // 2. Prepare knock info & batch ALL non-knock Disc / (Take -> Disc) plans into ONE AMX GEMM!
    let mut out_plans: Vec<PlanPrepared> = Vec::with_capacity(plans.len());
    let mut batch_indices: Vec<usize> = Vec::with_capacity(plans.len());
    let mut batch_feats: Vec<f32> = Vec::new();
    let mut feat_buf = [0.0f32; VALUE_IN];

    for (pi, &plan) in plans.iter().enumerate() {
        let knock_info = match (plan.root_action, plan.followup) {
            (Action::Disc { c, knock: true }, None) => {
                let an = analyze_mask(v.hand_mask ^ (1u64 << c));
                Some((an.dw, an.melds))
            }
            (Action::Take, Some(Action::Disc { c, knock: true })) => {
                let h11 = v.hand_mask | (1u64 << v.top_pile());
                let an = analyze_mask(h11 ^ (1u64 << c));
                Some((an.dw, an.melds))
            }
            _ => None,
        };

        let mut neural_pbs_wp = None;
        let mut neural_pbs_pts = None;
        let mut stock_best_disc = None;

        if knock_info.is_none() && has_vnet {
            match (plan.root_action, plan.followup) {
                (Action::Stock, None) => {
                    if let Some((wp, pts)) = stock_neural_ev {
                        neural_pbs_wp = Some(wp);
                        neural_pbs_pts = Some(pts);
                    }
                    if has_stock_disc_cache {
                        stock_best_disc = Some(stock_best_disc_cache);
                    }
                }
                (Action::Disc { c, knock: false }, None) => {
                    let h10 = v.hand_mask ^ (1u64 << c);
                    let mut s2 = base_s2;
                    s2.my_known_taken_mask &= !(1u64 << c);
                    s2.just_discarded = Some(c);
                    extract_value_features(
                        h10,
                        pile_mask | (1u64 << c),
                        info.stage,
                        v.stock_count,
                        v.score[0],
                        v.score[1],
                        v.dealer == v.me,
                        info,
                        info.neural.as_ref(),
                        &s2,
                        profile,
                        &mut feat_buf,
                    );
                    batch_indices.push(pi);
                    batch_feats.extend_from_slice(&feat_buf);
                }
                (Action::Take, Some(Action::Disc { c, knock: false })) => {
                    let top = v.top_pile();
                    let h10 = (v.hand_mask | (1u64 << top)) ^ (1u64 << c);
                    let mut s2 = base_s2;
                    s2.my_known_taken_mask |= 1u64 << top;
                    s2.my_known_taken_mask &= !(1u64 << c);
                    s2.my_takes_count += 1;
                    s2.just_discarded = Some(c);
                    extract_value_features(
                        h10,
                        (pile_mask & !(1u64 << top)) | (1u64 << c),
                        info.stage,
                        v.stock_count,
                        v.score[0],
                        v.score[1],
                        v.dealer == v.me,
                        info,
                        info.neural.as_ref(),
                        &s2,
                        profile,
                        &mut feat_buf,
                    );
                    batch_indices.push(pi);
                    batch_feats.extend_from_slice(&feat_buf);
                }
                _ => {}
            }
        }

        out_plans.push(PlanPrepared {
            plan,
            knock_info,
            neural_pbs_wp,
            neural_pbs_pts,
            stock_best_disc,
            encoded_plan: None,
            stock_tt: None,
        });
    }

    if !batch_indices.is_empty() {
        let b = batch_indices.len();
        let out = forward_batch_value_ensemble(value_nets, &batch_feats, b);
        for (bi, &pi) in batch_indices.iter().enumerate() {
            let row = &out[bi * VALUE_OUT..(bi + 1) * VALUE_OUT];
            out_plans[pi].neural_pbs_wp = Some((sigmoid(row[0]) as f64).clamp(0.001, 0.999));
            out_plans[pi].neural_pbs_pts = Some((row[1] as f64 * 40.0).clamp(-90.0, 90.0));
        }
    }

    // 3. Phase 4C World-Conditional `TwoTowerValueNet` Plan Encoding (ONE batched AMX/SIMD GEMM!)
    if use_tt {
        let tt = two_tower.unwrap();
        let mut tt_plan_indices: Vec<usize> = Vec::with_capacity(out_plans.len());
        let mut tt_batch_x: Vec<f32> = Vec::new();
        let mut tt_meta: Vec<(u8, Option<u8>)> = Vec::new();
        let mut pbuf = [0.0f32; PLAN_IN];

        for (pi, pp) in out_plans.iter().enumerate() {
            if pp.knock_info.is_some() {
                continue;
            }
            match (pp.plan.root_action, pp.plan.followup) {
                (Action::Disc { c, knock: false }, None) => {
                    let h10 = v.hand_mask ^ (1u64 << c);
                    let mut s2 = base_s2;
                    s2.my_known_taken_mask &= !(1u64 << c);
                    s2.just_discarded = Some(c);
                    let dw = extract_plan_features(
                        h10,
                        pile_mask | (1u64 << c),
                        info.stage,
                        v.stock_count,
                        v.knock_limit,
                        &s2,
                        &mut pbuf,
                    );
                    tt_plan_indices.push(pi);
                    tt_batch_x.extend_from_slice(&pbuf);
                    tt_meta.push((dw, Some(c)));
                }
                (Action::Take, Some(Action::Disc { c, knock: false })) => {
                    let top = v.top_pile();
                    let h10 = (v.hand_mask | (1u64 << top)) ^ (1u64 << c);
                    let mut s2 = base_s2;
                    s2.my_known_taken_mask |= 1u64 << top;
                    s2.my_known_taken_mask &= !(1u64 << c);
                    s2.my_takes_count += 1;
                    s2.just_discarded = Some(c);
                    let dw = extract_plan_features(
                        h10,
                        (pile_mask & !(1u64 << top)) | (1u64 << c),
                        info.stage,
                        v.stock_count,
                        v.knock_limit,
                        &s2,
                        &mut pbuf,
                    );
                    tt_plan_indices.push(pi);
                    tt_batch_x.extend_from_slice(&pbuf);
                    tt_meta.push((dw, Some(c)));
                }
                _ => {}
            }
        }

        if !tt_plan_indices.is_empty() {
            let encoded = tt.encode_plans(&tt_batch_x, &tt_meta);
            for (ei, &pi) in tt_plan_indices.iter().enumerate() {
                out_plans[pi].encoded_plan = Some(encoded[ei].clone());
            }
        }

        // Phase 4C Belief-Marginalized Stock Expectimax: pre-encode top-3 post-draw discards for EVERY unseen
        // stock card ONCE per move, pick the single non-peeking optimal discard via 16 representative MCMC worlds,
        // and populate BOTH `stock_best_disc_cache` (for rollout leg!) and `stock_tt` (for TwoTower leg!)!
        if v.phase == Phase::Draw && !info.unseen.is_empty() {
            let def_mult = w.def_base + w.def_stage_slope * info.stage as f64;
            let k_lim = v.knock_limit.min(10);
            let eq = MatchEquity::global();
            let eq_lut = build_match_equity_lut(
                v.score[0],
                v.score[1],
                v.target_score,
                v.dealer,
                v.me,
                eq,
            );
            let mut stock_opts: Vec<Vec<StockCardOption>> = vec![Vec::new(); 52];
            let mut tt_stock_disc_cache = [-1i8; 52];
            let mut s_batch_x: Vec<f32> = Vec::with_capacity(info.unseen.len() * 3 * PLAN_IN);
            let mut s_meta: Vec<(u8, Option<u8>)> = Vec::with_capacity(info.unseen.len() * 3);
            // Per unseen card: (sc_u, start_row, k_rows, top_c[3], opt_knock_info)
            let mut sc_entries: Vec<(usize, usize, usize, [u8; 3], Option<(u8, u8, Vec<crate::cards::Meld>)>)> =
                Vec::with_capacity(info.unseen.len());

            for &sc in &info.unseen {
                if (info.known_opp_mask & (1u64 << sc)) != 0 {
                    continue;
                }
                let h11 = v.hand_mask | (1u64 << sc);
                let seen_after = info.seen_mask | (1u64 << sc);
                let (top_c, top_dw, k) = best_discard_11_top_k(
                    h11,
                    -1,
                    seen_after,
                    info.known_opp_mask,
                    info.opp_disc_mask,
                    info.opp_decl_mask,
                    info.stage + 1,
                    def_mult,
                    w,
                    Some(&info.card_danger),
                    v.knock_limit,
                );
                let sc_u = sc as usize;
                if k == 0 {
                    continue;
                }
                if top_dw[0] == 0 {
                    let h10 = h11 ^ (1u64 << top_c[0]);
                    let an = analyze_mask(h10);
                    tt_stock_disc_cache[sc_u] = top_c[0] as i8;
                    stock_opts[sc_u].push(StockCardOption {
                        knock_info: Some((0, an.melds)),
                        encoded_plan: None,
                    });
                    continue;
                }
                let opt_knock = if top_dw[0] <= k_lim {
                    let an = analyze_mask(h11 ^ (1u64 << top_c[0]));
                    Some((top_c[0], an.dw, an.melds))
                } else {
                    None
                };
                let start_row = s_meta.len();
                for j in 0..k {
                    let dc = top_c[j];
                    let h10 = h11 ^ (1u64 << dc);
                    let mut s2 = base_s2;
                    s2.my_known_taken_mask &= !(1u64 << dc);
                    s2.just_discarded = Some(dc);
                    let dw_f = extract_plan_features(
                        h10,
                        pile_mask | (1u64 << dc),
                        info.stage + 1,
                        v.stock_count.saturating_sub(1),
                        v.knock_limit,
                        &s2,
                        &mut pbuf,
                    );
                    s_batch_x.extend_from_slice(&pbuf);
                    s_meta.push((dw_f, Some(dc)));
                }
                sc_entries.push((sc_u, start_row, k, top_c, opt_knock));
            }

            if !s_meta.is_empty() {
                let enc_stock = tt.encode_plans(&s_batch_x, &s_meta);
                // Encode 24 fast representative MCMC opponent worlds and condition each unseen stock card `sc`
                // strictly on worlds where `sc` is NOT in `rw.opp_mask` (`P(W | sc drawn from stock)`).
                let mut m_rng = Rng::from_seed(
                    v.hand_mask ^ ((info.stage as u64).wrapping_mul(0x9e3779b97f4a7c15)) ^ 0x570C_0024,
                );
                let rep_worlds = sample_worlds_mcmc(info, 24, 0, false, &mut m_rng);
                let mut rw_feats = vec![0.0f32; rep_worlds.len() * WORLD_IN];
                let mut rw_meta = Vec::with_capacity(rep_worlds.len());
                let mut wbuf = [0.0f32; WORLD_IN];
                for (wi, rw) in rep_worlds.iter().enumerate() {
                    let dw = extract_world_features(
                        rw.opp_mask,
                        pile_mask,
                        info.known_opp_mask,
                        info.opp_disc_mask,
                        info.opp_takes,
                        info.stage,
                        v.stock_count,
                        v.knock_limit,
                        &mut wbuf,
                    );
                    rw_feats[wi * WORLD_IN..(wi + 1) * WORLD_IN].copy_from_slice(&wbuf);
                    rw_meta.push((rw.opp_mask, dw));
                }
                let rep_ew = tt.encode_worlds(&rw_feats, &rw_meta);

                for (sc_u, start_row, k, top_c, opt_knock) in sc_entries {
                    let sc_bit = 1u64 << sc_u;
                    let mut best_j = 0usize;
                    let mut best_obj = f64::NEG_INFINITY;
                    for j in 0..k {
                        let ep = &enc_stock[start_row + j];
                        let mut sw = 0.0;
                        let mut sobj = 0.0;
                        for (wi, rw) in rep_worlds.iter().enumerate() {
                            if (rw.opp_mask & sc_bit) != 0 {
                                continue;
                            }
                            let (twp, tpts, _) = tt.eval_pair(ep, &rep_ew[wi], v.knock_limit, &eq_lut);
                            sw += rw.weight;
                            sobj += rw.weight * plan_objective(twp, tpts, match_equity);
                        }
                        if sw <= 1e-12 {
                            for (wi, rw) in rep_worlds.iter().enumerate() {
                                let (twp, tpts, _) = tt.eval_pair(ep, &rep_ew[wi], v.knock_limit, &eq_lut);
                                sw += rw.weight;
                                sobj += rw.weight * plan_objective(twp, tpts, match_equity);
                            }
                        }
                        let avg_obj = sobj / sw.max(1e-12);
                        if avg_obj > best_obj {
                            best_obj = avg_obj;
                            best_j = j;
                        }
                    }
                    tt_stock_disc_cache[sc_u] = top_c[best_j] as i8;

                    // Also check if immediate legal knock beats continuing on average over valid worlds!
                    let mut choose_knock = false;
                    if let Some((_kc, k_dw, ref k_melds)) = opt_knock {
                        let mut sw = 0.0;
                        let mut kobj = 0.0;
                        for rw in &rep_worlds {
                            if (rw.opp_mask & sc_bit) != 0 {
                                continue;
                            }
                            let spts = settle_knock_fast(k_dw, k_melds, rw.opp_mask);
                            let kwp = eq.signed_points_equity_to_target(
                                v.score[0],
                                v.score[1],
                                v.target_score,
                                v.dealer,
                                v.me,
                                spts,
                            );
                            sw += rw.weight;
                            kobj += rw.weight * plan_objective(kwp, spts as f64, match_equity);
                        }
                        if sw > 1e-12 && (kobj / sw) > best_obj {
                            choose_knock = true;
                        }
                    }

                    if choose_knock {
                        let (kc, k_dw, k_melds) = opt_knock.unwrap();
                        tt_stock_disc_cache[sc_u] = kc as i8;
                        stock_opts[sc_u].push(StockCardOption {
                            knock_info: Some((k_dw, k_melds)),
                            encoded_plan: None,
                        });
                    } else {
                        stock_opts[sc_u].push(StockCardOption {
                            knock_info: None,
                            encoded_plan: Some(enc_stock[start_row + best_j].clone()),
                        });
                    }
                }
            }
            let shared_stt = Arc::new(stock_opts);
            for pp in &mut out_plans {
                if pp.plan.root_action == Action::Stock && pp.knock_info.is_none() {
                    pp.stock_tt = Some(shared_stt.clone());
                    pp.stock_best_disc = Some(tt_stock_disc_cache);
                }
            }
        }
    }

    out_plans
}

#[inline]
fn eval_plan_on_world(
    v: &PlayerView,
    info: &PublicInfo,
    cand: &PlanPrepared,
    world: &World,
    cfg: &SearchConfig,
    eq: &MatchEquity,
) -> (f64, f64, bool, bool) {
    // Audit #2: Exact wall-aware endgame solver whenever `stock_count <= 6`!
    if cfg.use_endgame && v.stock_count <= 6 {
        return eval_endgame_world_with_policy(
            v,
            cand.plan.root_action,
            cand.plan.followup,
            cand.knock_info.as_ref(),
            cand.plan.cont_policy,
            world,
            &cfg.weights,
            eq,
        );
    }

    // Exact deterministic showdown for ANY immediate knock or (Take -> Knock)!
    if let Some((k_dw, ref k_melds)) = cand.knock_info {
        let signed_pts = settle_knock_fast(k_dw, k_melds, world.opp_mask);
        let wp = eq.signed_points_equity_to_target(
            v.score[0],
            v.score[1],
            v.target_score,
            v.dealer,
            v.me,
            signed_pts,
        );
        let is_gin = k_dw == 0;
        let is_undercut = !is_gin && signed_pts < 0;
        return (wp, signed_pts as f64, is_undercut, is_gin);
    }

    let mut st = FastState::from_view_and_world(v, world.opp_mask, &world.stock[..world.stock_len as usize]);
    let drawn_stock_card = if cand.plan.root_action == Action::Stock && world.stock_len > 0 {
        Some(world.stock[0])
    } else {
        None
    };
    st.apply(cand.plan.root_action);
    if let Some(fu) = cand.plan.followup {
        st.apply(fu);
    }

    let me = v.me;
    let w = &cfg.weights;

    // Stock Expectimax 1st-ply neural discard override (Audit #7):
    // Immediately after drawing `drawn_stock_card`, use our neural-verified best discard
    // (checking instant Gin / policy-triggered knock first!) so Stock matches 2-ply Take!
    if let (Some(sc), Some(ref cache)) = (drawn_stock_card, cand.stock_best_disc) {
        if st.phase == Phase::Disc && st.turn == me {
            let dc = cache[sc as usize];
            if dc >= 0 {
                let dcu = dc as u8;
                let h = st.hands[me as usize];
                if (h & (1u64 << dcu)) != 0 && dcu as i8 != st.taken {
                    let h10 = h ^ (1u64 << dcu);
                    let dw = deadwood_mask(h10);
                    let knock = should_knock_rollout(
                        h10,
                        dw,
                        st.stage(),
                        st.stock_remaining(),
                        v.score[0],
                        v.score[1],
                        st.opp_taken_mask[(1 - me) as usize].count_ones(),
                        OppArchetype::BalancedExpert,
                        cand.plan.cont_policy,
                        w,
                        st.knock_limit,
                        st.target_score,
                    );
                    st.apply(Action::Disc { c: dcu, knock });
                }
            }
        }
    }

    let mut guard = 0u32;
    while st.phase != Phase::Over && guard < 200 {
        guard += 1;
        let a = if st.turn == me {
            let rd = if guard <= 6 { Some(&info.card_danger) } else { None };
            apex_rollout_action_with_policy(
                &st,
                v.score[0],
                v.score[1],
                OppArchetype::BalancedExpert,
                cand.plan.cont_policy,
                w,
                rd,
            )
        } else {
            apex_rollout_action(&st, v.score[1], v.score[0], world.archetype, w)
        };
        st.apply(a);
    }

    let res = st.result.unwrap_or(crate::game::HandResult {
        kind: ResultKind::Void,
        winner: 0,
        knocker: 0,
        points: 0,
        dw: [0, 0],
    });
    let signed_pts = if res.kind == ResultKind::Void {
        0
    } else if res.winner == me {
        res.points
    } else {
        -res.points
    };
    // Audit #3: express rollout-vs-search continuation edge strictly in POINTS (not flat WP!)
    // so it scales identically across single-hand, 100-pt, and 250-pt targets!
    let cont_pts_bonus = if cfg.continue_edge > 0.0 && v.stock_count >= 5 {
        let rem_frac = ((v.stock_count as f64) / 26.0).clamp(0.15, 1.0);
        cfg.continue_edge * rem_frac
    } else {
        0.0
    };
    let adj_pts = (signed_pts as f64) + cont_pts_bonus;
    let wp = if cont_pts_bonus > 0.0 {
        // Linear interpolation in exact MatchEquity table for fractional point shift
        let p_lo = adj_pts.floor() as i32;
        let frac = adj_pts - (p_lo as f64);
        let w_lo = eq.signed_points_equity_to_target(v.score[0], v.score[1], v.target_score, v.dealer, me, p_lo);
        let w_hi = eq.signed_points_equity_to_target(v.score[0], v.score[1], v.target_score, v.dealer, me, p_lo + 1);
        w_lo + frac * (w_hi - w_lo)
    } else {
        eq.outcome_equity_to_target(v.score[0], v.score[1], v.target_score, v.dealer, me, &res)
    };

    let is_gin = res.kind == ResultKind::Gin && res.winner == me;
    let is_undercut = res.kind == ResultKind::Undercut && res.knocker == me;
    (wp, adj_pts, is_undercut, is_gin)
}

#[derive(Clone)]
pub struct BatchAccum {
    n_worlds: usize,
    sum_w: f64,
    sum_opp_dw: f64,
    sum_opp_knock: f64,
    sum_wp: Vec<f64>,
    sum_pts: Vec<f64>,
    sum_uc: Vec<f64>,
    sum_gin: Vec<f64>,
    diff_s1: Vec<f64>,
    diff_s2: Vec<f64>,
    sum_wp2: Vec<f64>,
    regime_w: [f64; NUM_REGIMES],
    regime_wp: Vec<[f64; NUM_REGIMES]>,
    bin_w: [f64; DW_BINS],
    bin_opp_dw: [f64; DW_BINS],
    bin_opp_knock: [f64; DW_BINS],
    bin_wp: Vec<[f64; DW_BINS]>,
    bin_pts: Vec<[f64; DW_BINS]>,
    bin_uc: Vec<[f64; DW_BINS]>,
    bin_gin: Vec<[f64; DW_BINS]>,
    bin_tt_w: Vec<[f64; DW_BINS]>,
    bin_tt_wp: Vec<[f64; DW_BINS]>,
    bin_tt_pts: Vec<[f64; DW_BINS]>,
}

const BATCH_ACCUM_MAGIC: &[u8; 4] = b"GBA1";
const MAX_ACCUM_PLANS: usize = 64;

impl BatchAccum {
    /// Serializes this accumulator to exact little-endian IEEE-754 bytes for Web Worker transfer.
    pub fn to_bytes(&self) -> Vec<u8> {
        let m = self.sum_wp.len();
        let cap = 12 + (3 + NUM_REGIMES + 3 * DW_BINS + m * (7 + NUM_REGIMES + 7 * DW_BINS)) * 8;
        let mut out = Vec::with_capacity(cap);
        out.extend_from_slice(BATCH_ACCUM_MAGIC);
        out.extend_from_slice(&(m as u32).to_le_bytes());
        out.extend_from_slice(&(self.n_worlds as u32).to_le_bytes());
        let push_f64 = |buf: &mut Vec<u8>, v: f64| buf.extend_from_slice(&v.to_le_bytes());
        push_f64(&mut out, self.sum_w);
        push_f64(&mut out, self.sum_opp_dw);
        push_f64(&mut out, self.sum_opp_knock);
        for &v in &self.regime_w {
            push_f64(&mut out, v);
        }
        for &v in &self.bin_w {
            push_f64(&mut out, v);
        }
        for &v in &self.bin_opp_dw {
            push_f64(&mut out, v);
        }
        for &v in &self.bin_opp_knock {
            push_f64(&mut out, v);
        }
        for i in 0..m {
            push_f64(&mut out, self.sum_wp[i]);
            push_f64(&mut out, self.sum_pts[i]);
            push_f64(&mut out, self.sum_uc[i]);
            push_f64(&mut out, self.sum_gin[i]);
            push_f64(&mut out, self.diff_s1[i]);
            push_f64(&mut out, self.diff_s2[i]);
            push_f64(&mut out, self.sum_wp2[i]);
            for &v in &self.regime_wp[i] {
                push_f64(&mut out, v);
            }
            for &v in &self.bin_wp[i] {
                push_f64(&mut out, v);
            }
            for &v in &self.bin_pts[i] {
                push_f64(&mut out, v);
            }
            for &v in &self.bin_uc[i] {
                push_f64(&mut out, v);
            }
            for &v in &self.bin_gin[i] {
                push_f64(&mut out, v);
            }
            for &v in &self.bin_tt_w[i] {
                push_f64(&mut out, v);
            }
            for &v in &self.bin_tt_wp[i] {
                push_f64(&mut out, v);
            }
            for &v in &self.bin_tt_pts[i] {
                push_f64(&mut out, v);
            }
        }
        out
    }

    /// Decodes a binary `BatchAccum` payload with strict bounds validation.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 12 {
            return Err("BatchAccum too short".to_string());
        }
        if &bytes[0..4] != BATCH_ACCUM_MAGIC {
            return Err("bad BatchAccum magic".to_string());
        }
        let m = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        let n_worlds = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        if m == 0 || m > MAX_ACCUM_PLANS {
            return Err(format!("invalid BatchAccum plan count {}", m));
        }
        let expected = 12
            + (3 + NUM_REGIMES + 3 * DW_BINS + m * (7 + NUM_REGIMES + 7 * DW_BINS)) * 8;
        if bytes.len() != expected {
            return Err(format!(
                "BatchAccum byte length mismatch: got {}, expected {}",
                bytes.len(),
                expected
            ));
        }

        let mut pos = 12usize;
        let mut read_f64 = || -> f64 {
            let v = f64::from_le_bytes([
                bytes[pos],
                bytes[pos + 1],
                bytes[pos + 2],
                bytes[pos + 3],
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]);
            pos += 8;
            v
        };

        let mut acc = BatchAccum::new(m);
        acc.n_worlds = n_worlds;
        acc.sum_w = read_f64();
        acc.sum_opp_dw = read_f64();
        acc.sum_opp_knock = read_f64();
        for v in &mut acc.regime_w {
            *v = read_f64();
        }
        for v in &mut acc.bin_w {
            *v = read_f64();
        }
        for v in &mut acc.bin_opp_dw {
            *v = read_f64();
        }
        for v in &mut acc.bin_opp_knock {
            *v = read_f64();
        }
        for i in 0..m {
            acc.sum_wp[i] = read_f64();
            acc.sum_pts[i] = read_f64();
            acc.sum_uc[i] = read_f64();
            acc.sum_gin[i] = read_f64();
            acc.diff_s1[i] = read_f64();
            acc.diff_s2[i] = read_f64();
            acc.sum_wp2[i] = read_f64();
            for v in &mut acc.regime_wp[i] {
                *v = read_f64();
            }
            for v in &mut acc.bin_wp[i] {
                *v = read_f64();
            }
            for v in &mut acc.bin_pts[i] {
                *v = read_f64();
            }
            for v in &mut acc.bin_uc[i] {
                *v = read_f64();
            }
            for v in &mut acc.bin_gin[i] {
                *v = read_f64();
            }
            for v in &mut acc.bin_tt_w[i] {
                *v = read_f64();
            }
            for v in &mut acc.bin_tt_wp[i] {
                *v = read_f64();
            }
            for v in &mut acc.bin_tt_pts[i] {
                *v = read_f64();
            }
        }
        Ok(acc)
    }

    /// Decodes a length-prefixed sequence `[len: u32][chunk_bytes]...` and merges all chunks.
    pub fn merge_length_prefixed(blob: &[u8]) -> Result<Self, String> {
        let mut pos = 0usize;
        let mut merged: Option<BatchAccum> = None;
        while pos < blob.len() {
            if pos + 4 > blob.len() {
                return Err("truncated chunk length prefix".to_string());
            }
            let len = u32::from_le_bytes([
                blob[pos],
                blob[pos + 1],
                blob[pos + 2],
                blob[pos + 3],
            ]) as usize;
            pos += 4;
            if pos + len > blob.len() {
                return Err("truncated chunk payload".to_string());
            }
            let chunk = BatchAccum::from_bytes(&blob[pos..pos + len])?;
            pos += len;
            match merged {
                None => merged = Some(chunk),
                Some(ref mut acc) => {
                    if acc.sum_wp.len() != chunk.sum_wp.len() {
                        return Err("chunk plan count mismatch".to_string());
                    }
                    acc.merge(&chunk);
                }
            }
        }
        merged.ok_or_else(|| "empty BatchAccum blob".to_string())
    }
    fn new(m: usize) -> Self {
        Self {
            n_worlds: 0,
            sum_w: 0.0,
            sum_opp_dw: 0.0,
            sum_opp_knock: 0.0,
            sum_wp: vec![0.0; m],
            sum_pts: vec![0.0; m],
            sum_uc: vec![0.0; m],
            sum_gin: vec![0.0; m],
            diff_s1: vec![0.0; m],
            diff_s2: vec![0.0; m],
            sum_wp2: vec![0.0; m],
            regime_w: [0.0; NUM_REGIMES],
            regime_wp: vec![[0.0; NUM_REGIMES]; m],
            bin_w: [0.0; DW_BINS],
            bin_opp_dw: [0.0; DW_BINS],
            bin_opp_knock: [0.0; DW_BINS],
            bin_wp: vec![[0.0; DW_BINS]; m],
            bin_pts: vec![[0.0; DW_BINS]; m],
            bin_uc: vec![[0.0; DW_BINS]; m],
            bin_gin: vec![[0.0; DW_BINS]; m],
            bin_tt_w: vec![[0.0; DW_BINS]; m],
            bin_tt_wp: vec![[0.0; DW_BINS]; m],
            bin_tt_pts: vec![[0.0; DW_BINS]; m],
        }
    }

    fn merge(&mut self, other: &BatchAccum) {
        self.n_worlds += other.n_worlds;
        self.sum_w += other.sum_w;
        self.sum_opp_dw += other.sum_opp_dw;
        self.sum_opp_knock += other.sum_opp_knock;
        for r in 0..NUM_REGIMES {
            self.regime_w[r] += other.regime_w[r];
        }
        for b in 0..DW_BINS {
            self.bin_w[b] += other.bin_w[b];
            self.bin_opp_dw[b] += other.bin_opp_dw[b];
            self.bin_opp_knock[b] += other.bin_opp_knock[b];
        }
        for i in 0..self.sum_wp.len() {
            self.sum_wp[i] += other.sum_wp[i];
            self.sum_pts[i] += other.sum_pts[i];
            self.sum_uc[i] += other.sum_uc[i];
            self.sum_gin[i] += other.sum_gin[i];
            self.diff_s1[i] += other.diff_s1[i];
            self.diff_s2[i] += other.diff_s2[i];
            self.sum_wp2[i] += other.sum_wp2[i];
            for r in 0..NUM_REGIMES {
                self.regime_wp[i][r] += other.regime_wp[i][r];
            }
            for b in 0..DW_BINS {
                self.bin_wp[i][b] += other.bin_wp[i][b];
                self.bin_pts[i][b] += other.bin_pts[i][b];
                self.bin_uc[i][b] += other.bin_uc[i][b];
                self.bin_gin[i][b] += other.bin_gin[i][b];
                self.bin_tt_w[i][b] += other.bin_tt_w[i][b];
                self.bin_tt_wp[i][b] += other.bin_tt_wp[i][b];
                self.bin_tt_pts[i][b] += other.bin_tt_pts[i][b];
            }
        }
    }

    /// Computes exact post-merge global Radon-Nikodym weighted averages across all threads (Audit #6),
    /// plus zero-bias per-policy relative world-conditional `TwoTowerValueNet` fusion when active!
    fn resolve_global_means(
        &self,
        info: &PublicInfo,
        prepped: &[PlanPrepared],
        use_neural: bool,
        rn_exponent: f64,
        tt_blend: f64,
        legal_knock: u8,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64, f64) {
        let m = self.sum_wp.len();
        let mut ratios = [1.0f64; DW_BINS];
        let eff_rn = if use_neural {
            if info.seq_belief_active {
                rn_exponent
            } else {
                rn_exponent * (legal_knock.min(10) as f64 / 10.0)
            }
        } else {
            0.0
        };
        if eff_rn > 1e-6 && self.n_worlds >= 64 {
            if let Some(ref nb) = info.neural {
                let w_tot = self.sum_w.max(1e-12);
                for b in 0..DW_BINS {
                    let q = (self.bin_w[b] / w_tot).max(0.005);
                    let p = nb.dw_dist[b].clamp(0.005, 0.90);
                    ratios[b] = (p / q).powf(eff_rn).clamp(0.35, 2.8);
                }
            }
        }

        let mut adj_w = 0.0f64;
        let mut adj_opp_dw = 0.0f64;
        let mut adj_opp_knock = 0.0f64;
        for b in 0..DW_BINS {
            let r = ratios[b];
            adj_w += r * self.bin_w[b];
            adj_opp_dw += r * self.bin_opp_dw[b];
            adj_opp_knock += r * self.bin_opp_knock[b];
        }
        let inv = 1.0 / adj_w.max(1e-12);
        let mut wp = vec![0.0f64; m];
        let mut pts = vec![0.0f64; m];
        let mut uc = vec![0.0f64; m];
        let mut gin = vec![0.0f64; m];
        let mut tt_wp = vec![None; m];
        let mut tt_pts = vec![None; m];
        for i in 0..m {
            let mut swp = 0.0;
            let mut spts = 0.0;
            let mut suc = 0.0;
            let mut sgin = 0.0;
            let mut stw = 0.0;
            let mut stwp = 0.0;
            let mut stpts = 0.0;
            for b in 0..DW_BINS {
                let r = ratios[b];
                swp += r * self.bin_wp[i][b];
                spts += r * self.bin_pts[i][b];
                suc += r * self.bin_uc[i][b];
                sgin += r * self.bin_gin[i][b];
                stw += r * self.bin_tt_w[i][b];
                stwp += r * self.bin_tt_wp[i][b];
                stpts += r * self.bin_tt_pts[i][b];
            }
            wp[i] = swp * inv;
            pts[i] = spts * inv;
            uc[i] = suc * inv;
            gin[i] = sgin * inv;
            if stw > 1e-6 {
                tt_wp[i] = Some(stwp / stw);
                tt_pts[i] = Some(stpts / stw);
            }
        }

        // Zero-bias per-policy relative world-conditional TwoTowerValueNet fusion!
        // Ranks every non-knock Disc / Take->Disc / Stock plan using exact E_{w~belief}[TwoTower(p,w)]
        // while preserving exact Knock-vs-Continue & GinHunt/FastKnock continuation calibration!
        if use_neural && tt_blend > 0.0 && tt_blend < 0.999 {
            let a = tt_blend.clamp(0.0, 0.85);
            for pol in [
                ContKnockPolicy::Balanced,
                ContKnockPolicy::GinHunt,
                ContKnockPolicy::FastKnock,
            ] {
                let idxs: Vec<usize> = (0..m)
                    .filter(|&i| {
                        prepped[i].plan.cont_policy == pol
                            && prepped[i].knock_info.is_none()
                            && tt_wp[i].is_some()
                    })
                    .collect();
                if idxs.len() < 2 {
                    continue;
                }
                let k = idxs.len() as f64;
                let mean_r_wp: f64 = idxs.iter().map(|&i| wp[i]).sum::<f64>() / k;
                let mean_t_wp: f64 = idxs.iter().map(|&i| tt_wp[i].unwrap()).sum::<f64>() / k;
                let mean_r_pts: f64 = idxs.iter().map(|&i| pts[i]).sum::<f64>() / k;
                let mean_t_pts: f64 = idxs.iter().map(|&i| tt_pts[i].unwrap()).sum::<f64>() / k;
                for &i in &idxs {
                    let adj_wp = (tt_wp[i].unwrap() - mean_t_wp + mean_r_wp).clamp(0.001, 0.999);
                    let adj_pts = tt_pts[i].unwrap() - mean_t_pts + mean_r_pts;
                    wp[i] = (1.0 - a) * wp[i] + a * adj_wp;
                    pts[i] = (1.0 - a) * pts[i] + a * adj_pts;
                }
            }
        }

        (wp, pts, uc, gin, adj_opp_dw * inv, adj_opp_knock * inv)
    }
}

#[inline]
fn plan_objective(wp: f64, pts: f64, match_equity: bool) -> f64 {
    if match_equity {
        wp + 1e-4 * pts
    } else {
        pts
    }
}

/// Evaluates a plan on a single world, returning `(wp, pts, uc, gin, optional_tt_wp_pts)`.
/// - When `two_tower_blend >= 0.999`: Pure Two-Tower leaf (skips rollouts completely!).
/// - When `0.0 < two_tower_blend < 0.999`: Runs exact multi-policy rollout AND computes world-conditional
///   `TwoTowerValueNet::eval_pair` separately so `resolve_global_means` can apply zero-bias per-policy
///   relative world-conditional fusion without distorting `Knock` vs `Continue` or `GinHunt`!
#[inline]
fn eval_plan_on_world_tt(
    v: &PlayerView,
    info: &PublicInfo,
    cand: &PlanPrepared,
    world: &World,
    enc_world: Option<&EncodedWorld>,
    two_tower: Option<&TwoTowerValueNet>,
    eq_lut: Option<&[f64; PTS_BINS]>,
    cfg: &SearchConfig,
    eq: &MatchEquity,
) -> (f64, f64, f64, f64, Option<(f64, f64)>) {
    // 1. Exact wall endgame (`stock <= 6`) or exact knock showdown (`knock_info.is_some()`):
    if (cfg.use_endgame && v.stock_count <= 6) || cand.knock_info.is_some() {
        let (wp, pts, uc, gin) = eval_plan_on_world(v, info, cand, world, cfg, eq);
        return (wp, pts, if uc { 1.0 } else { 0.0 }, if gin { 1.0 } else { 0.0 }, None);
    }

    let alpha = cfg.two_tower_blend.clamp(0.0, 1.0);
    let mut tt_pair: Option<(f64, f64, f64)> = None;
    if alpha > 0.0 {
        if let (Some(tt), Some(ew), Some(lut)) = (two_tower, enc_world, eq_lut) {
            if let Some(ref ep) = cand.encoded_plan {
                tt_pair = Some(tt.eval_pair(ep, ew, v.knock_limit, lut));
            } else if let Some(ref stt) = cand.stock_tt {
                if world.stock_len > 0 {
                    let sc = world.stock[0] as usize;
                    if let Some(opt) = stt[sc].first() {
                        if let Some((k_dw, ref k_melds)) = opt.knock_info {
                            let signed_pts = settle_knock_fast(k_dw, k_melds, world.opp_mask);
                            let wp = eq.signed_points_equity_to_target(
                                v.score[0],
                                v.score[1],
                                v.target_score,
                                v.dealer,
                                v.me,
                                signed_pts,
                            );
                            tt_pair = Some((wp, signed_pts as f64, if k_dw == 0 { 1.0 } else { 0.0 }));
                        } else if let Some(ref ep) = opt.encoded_plan {
                            tt_pair = Some(tt.eval_pair(ep, ew, v.knock_limit, lut));
                        }
                    }
                }
            }
        }
    }

    if alpha >= 0.999 {
        if let Some((tt_wp, tt_pts, tt_gin)) = tt_pair {
            return (tt_wp, tt_pts, 0.0, tt_gin, None);
        }
    }

    let (wp, pts, uc, gin) = eval_plan_on_world(v, info, cand, world, cfg, eq);
    (
        wp,
        pts,
        if uc { 1.0 } else { 0.0 },
        if gin { 1.0 } else { 0.0 },
        tt_pair.map(|(w, p, _)| (w, p)),
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_batch_chunk_single_thread(
    v: &PlayerView,
    info: &PublicInfo,
    cands: &[PlanPrepared],
    count: usize,
    start_w_idx: usize,
    seed: u64,
    stratify_stock: bool,
    legal_knock: u8,
    pile_mask: u64,
    use_tt: bool,
    two_tower: Option<&TwoTowerValueNet>,
    eq_lut: Option<&[f64; PTS_BINS]>,
    cfg: &SearchConfig,
    eq: &MatchEquity,
) -> BatchAccum {
    let m = cands.len();
    let mut rng = Rng::from_seed(seed);
    let mut acc = BatchAccum::new(m);

    let worlds = sample_worlds_mcmc(info, count, start_w_idx, stratify_stock, &mut rng);

    let encoded_worlds: Vec<EncodedWorld> = if use_tt {
        let tt = two_tower.expect("use_tt implies two_tower is Some");
        let mut w_feats = vec![0.0f32; worlds.len() * WORLD_IN];
        let mut w_meta = Vec::with_capacity(worlds.len());
        let mut wbuf = [0.0f32; WORLD_IN];
        for (wi, w) in worlds.iter().enumerate() {
            let dw = extract_world_features(
                w.opp_mask,
                pile_mask,
                info.known_opp_mask,
                info.opp_disc_mask,
                info.opp_takes,
                info.stage,
                v.stock_count,
                v.knock_limit,
                &mut wbuf,
            );
            w_feats[wi * WORLD_IN..(wi + 1) * WORLD_IN].copy_from_slice(&wbuf);
            w_meta.push((w.opp_mask, dw));
        }
        tt.encode_worlds(&w_feats, &w_meta)
    } else {
        Vec::new()
    };

    for (wi, world) in worlds.iter().enumerate() {
        let ew_opt = if use_tt { Some(&encoded_worlds[wi]) } else { None };
        let ww = world.weight;
        let reg = world.archetype as usize;
        let dbin = dw_to_bin(world.opp_dw);
        acc.n_worlds += 1;
        acc.sum_w += ww;
        acc.regime_w[reg] += ww;
        acc.sum_opp_dw += ww * (world.opp_dw as f64);
        acc.bin_w[dbin] += ww;
        acc.bin_opp_dw[dbin] += ww * (world.opp_dw as f64);
        if world.opp_dw <= legal_knock {
            acc.sum_opp_knock += ww;
            acc.bin_opp_knock[dbin] += ww;
        }

        let (wp0, pts0, uc0, gin0, tt0) = eval_plan_on_world_tt(
            v,
            info,
            &cands[0],
            world,
            ew_opt,
            two_tower,
            eq_lut,
            cfg,
            eq,
        );
        let obj0 = plan_objective(wp0, pts0, cfg.match_equity);
        acc.sum_wp[0] += ww * wp0;
        acc.sum_pts[0] += ww * pts0;
        acc.sum_wp2[0] += (ww * wp0) * (ww * wp0);
        acc.regime_wp[0][reg] += ww * wp0;
        acc.bin_wp[0][dbin] += ww * wp0;
        acc.bin_pts[0][dbin] += ww * pts0;
        acc.sum_uc[0] += ww * uc0;
        acc.bin_uc[0][dbin] += ww * uc0;
        acc.sum_gin[0] += ww * gin0;
        acc.bin_gin[0][dbin] += ww * gin0;
        if let Some((twp, tpts)) = tt0 {
            acc.bin_tt_w[0][dbin] += ww;
            acc.bin_tt_wp[0][dbin] += ww * twp;
            acc.bin_tt_pts[0][dbin] += ww * tpts;
        }

        for i in 1..m {
            let (wp, pts, uc, gin, tti) = eval_plan_on_world_tt(
                v,
                info,
                &cands[i],
                world,
                ew_opt,
                two_tower,
                eq_lut,
                cfg,
                eq,
            );
            let obj = plan_objective(wp, pts, cfg.match_equity);
            let d = ww * (obj - obj0);
            acc.sum_wp[i] += ww * wp;
            acc.sum_pts[i] += ww * pts;
            acc.sum_wp2[i] += (ww * wp) * (ww * wp);
            acc.regime_wp[i][reg] += ww * wp;
            acc.bin_wp[i][dbin] += ww * wp;
            acc.bin_pts[i][dbin] += ww * pts;
            acc.sum_uc[i] += ww * uc;
            acc.bin_uc[i][dbin] += ww * uc;
            acc.sum_gin[i] += ww * gin;
            acc.bin_gin[i][dbin] += ww * gin;
            if let Some((twp, tpts)) = tti {
                acc.bin_tt_w[i][dbin] += ww;
                acc.bin_tt_wp[i][dbin] += ww * twp;
                acc.bin_tt_pts[i][dbin] += ww * tpts;
            }
            acc.diff_s1[i] += d;
            acc.diff_s2[i] += d * d;
        }
    }
    acc
}

fn eval_batch(
    v: &PlayerView,
    info: &PublicInfo,
    cands: &[PlanPrepared],
    n_worlds: usize,
    base_seed: u64,
    cfg: &SearchConfig,
    two_tower: Option<&TwoTowerValueNet>,
) -> BatchAccum {
    let eq = MatchEquity::global();
    let m = cands.len();
    #[cfg(not(target_arch = "wasm32"))]
    let num_threads = if cfg.threads == 0 {
        thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
    } else {
        cfg.threads
    }
    .min(n_worlds.max(1));

    #[cfg(target_arch = "wasm32")]
    let num_threads: usize = 1;

    let stratify_stock = matches!(v.phase, Phase::Draw | Phase::First) || v.stock_count <= 6;
    let legal_knock = v.knock_limit.min(10);
    let use_tt = two_tower.is_some() && cfg.two_tower_blend > 0.0 && v.stock_count > 6;
    let eq_lut = if use_tt {
        Some(build_match_equity_lut(
            v.score[0],
            v.score[1],
            v.target_score,
            v.dealer,
            v.me,
            eq,
        ))
    } else {
        None
    };
    let mut pile_mask = 0u64;
    for &c in &v.pile {
        pile_mask |= 1u64 << c;
    }

    // Phase 4B Late-Game Exact Opponent-Hand Enumeration (`stock <= 4`, `C(unseen, stock) <= 1001`)!
    // Evaluates EVERY legal opponent hand with exact Boltzmann weights (zero Monte Carlo noise!).
    if cfg.use_endgame && v.stock_count <= 4 {
        let mut ex_rng = Rng::from_seed(base_seed ^ 0xE7AC_7000);
        if let Some(exact_worlds) = enumerate_worlds_exact(info, stratify_stock, &mut ex_rng) {
            let mut acc = BatchAccum::new(m);
            for world in &exact_worlds {
                let ww = world.weight;
                let reg = world.archetype as usize;
                let dbin = dw_to_bin(world.opp_dw);
                acc.n_worlds += 1;
                acc.sum_w += ww;
                acc.regime_w[reg] += ww;
                acc.sum_opp_dw += ww * (world.opp_dw as f64);
                acc.bin_w[dbin] += ww;
                acc.bin_opp_dw[dbin] += ww * (world.opp_dw as f64);
                if world.opp_dw <= legal_knock {
                    acc.sum_opp_knock += ww;
                    acc.bin_opp_knock[dbin] += ww;
                }
                let (wp0, pts0, uc0, gin0) = eval_plan_on_world(v, info, &cands[0], world, cfg, eq);
                let obj0 = plan_objective(wp0, pts0, cfg.match_equity);
                acc.sum_wp[0] += ww * wp0;
                acc.sum_pts[0] += ww * pts0;
                acc.sum_wp2[0] += (ww * wp0) * (ww * wp0);
                acc.regime_wp[0][reg] += ww * wp0;
                acc.bin_wp[0][dbin] += ww * wp0;
                acc.bin_pts[0][dbin] += ww * pts0;
                if uc0 { acc.sum_uc[0] += ww; acc.bin_uc[0][dbin] += ww; }
                if gin0 { acc.sum_gin[0] += ww; acc.bin_gin[0][dbin] += ww; }
                for i in 1..m {
                    let (wp, pts, uc, gin) = eval_plan_on_world(v, info, &cands[i], world, cfg, eq);
                    let obj = plan_objective(wp, pts, cfg.match_equity);
                    let d = ww * (obj - obj0);
                    acc.sum_wp[i] += ww * wp;
                    acc.sum_pts[i] += ww * pts;
                    acc.sum_wp2[i] += (ww * wp) * (ww * wp);
                    acc.regime_wp[i][reg] += ww * wp;
                    acc.bin_wp[i][dbin] += ww * wp;
                    acc.bin_pts[i][dbin] += ww * pts;
                    if uc { acc.sum_uc[i] += ww; acc.bin_uc[i][dbin] += ww; }
                    if gin { acc.sum_gin[i] += ww; acc.bin_gin[i][dbin] += ww; }
                    acc.diff_s1[i] += d;
                    acc.diff_s2[i] += d * d;
                }
            }
            return acc;
        }
    }

    let run_chunk = |count: usize, start_w_idx: usize, seed: u64| -> BatchAccum {
        eval_batch_chunk_single_thread(
            v,
            info,
            cands,
            count,
            start_w_idx,
            seed,
            stratify_stock,
            legal_knock,
            pile_mask,
            use_tt,
            two_tower,
            eq_lut.as_ref(),
            cfg,
            eq,
        )
    };

    if num_threads <= 1 {
        return run_chunk(n_worlds, 0, base_seed);
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let base_per = n_worlds / num_threads;
        let rem = n_worlds % num_threads;

        let partials: Vec<BatchAccum> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(num_threads);
            let mut offset = 0usize;
            for t in 0..num_threads {
                let cnt = base_per + if t < rem { 1 } else { 0 };
                let my_off = offset;
                offset += cnt;
                let tseed = base_seed ^ ((t as u64).wrapping_mul(0x9e3779b97f4a7c15)).wrapping_add(1337);
                handles.push(s.spawn(move || run_chunk(cnt, my_off, tseed)));
            }
            handles.into_iter().map(|h| h.join().expect("worker panic")).collect()
        });

        let mut total = BatchAccum::new(m);
        for p in &partials {
            total.merge(p);
        }
        total
    }
    #[cfg(target_arch = "wasm32")]
    {
        run_chunk(n_worlds, 0, base_seed)
    }
}

fn resolve_seq_belief_net(cfg: &SearchConfig) -> Option<Arc<SeqBeliefNet>> {
    if !cfg.use_neural {
        return None;
    }
    if cfg.belief_ensemble_override.is_some() || cfg.belief_net_override.is_some() {
        return cfg.seq_belief_override.clone();
    }
    if let Some(ref ov) = cfg.seq_belief_override {
        return Some(ov.clone());
    }
    get_global_seq_belief_net()
}

fn resolve_belief_nets(cfg: &SearchConfig) -> Vec<Arc<Mlp>> {
    if !cfg.use_neural {
        return Vec::new();
    }
    if let Some(ref ens) = cfg.belief_ensemble_override {
        return ens.clone();
    }
    if let Some(ref single) = cfg.belief_net_override {
        return vec![single.clone()];
    }
    get_global_belief_ensemble()
}

fn resolve_two_tower_net(cfg: &SearchConfig) -> Option<Arc<TwoTowerValueNet>> {
    if !cfg.use_neural || cfg.two_tower_blend <= 0.0 {
        return None;
    }
    if cfg.value_ensemble_override.is_some() || cfg.value_net_override.is_some() {
        return cfg.two_tower_override.clone();
    }
    if let Some(ref ov) = cfg.two_tower_override {
        return Some(ov.clone());
    }
    get_global_two_tower_net()
}

fn resolve_value_nets(cfg: &SearchConfig) -> Vec<Arc<Mlp>> {
    if !cfg.use_neural {
        return Vec::new();
    }
    if let Some(ref ens) = cfg.value_ensemble_override {
        return ens.clone();
    }
    if let Some(ref single) = cfg.value_net_override {
        return vec![single.clone()];
    }
    get_global_value_ensemble()
}

/// Applies mean-centered, zero-bias relative neural fusion to non-knock plans!
fn apply_relative_neural_fusion(
    prepped: &[PlanPrepared],
    fused_wp: &mut [f64],
    fused_pts: &mut [f64],
    alpha: f64,
) {
    if alpha <= 0.0 {
        return;
    }
    let mut n_idx = Vec::with_capacity(prepped.len());
    for i in 0..prepped.len() {
        if prepped[i].neural_pbs_wp.is_some() {
            n_idx.push(i);
        }
    }
    if n_idx.len() < 2 {
        return;
    }
    let k = n_idx.len() as f64;
    let mean_r_wp: f64 = n_idx.iter().map(|&i| fused_wp[i]).sum::<f64>() / k;
    let mean_n_wp: f64 = n_idx.iter().map(|&i| prepped[i].neural_pbs_wp.unwrap()).sum::<f64>() / k;
    let mean_r_pts: f64 = n_idx.iter().map(|&i| fused_pts[i]).sum::<f64>() / k;
    let mean_n_pts: f64 = n_idx.iter().map(|&i| prepped[i].neural_pbs_pts.unwrap()).sum::<f64>() / k;
    let a = alpha.clamp(0.0, 0.50);
    for &i in &n_idx {
        let adj_n_wp = (prepped[i].neural_pbs_wp.unwrap() - mean_n_wp + mean_r_wp).clamp(0.001, 0.999);
        let adj_n_pts = prepped[i].neural_pbs_pts.unwrap() - mean_n_pts + mean_r_pts;
        fused_wp[i] = (1.0 - a) * fused_wp[i] + a * adj_n_wp;
        fused_pts[i] = (1.0 - a) * fused_pts[i] + a * adj_n_pts;
    }
}

/// Main entry point: runs the full Tier 3 Multi-Threaded Neural ReBeL + CFR+ + Endgame Solver!
pub fn search_best_move(
    v: &PlayerView,
    profile: &MatchOpponentProfile,
    cfg: &SearchConfig,
    seed: u64,
) -> SearchResult {
    let t0 = Timer::start();
    let all_plans = build_plans(v, cfg.eval_all_candidates);
    let endgame_active = cfg.use_endgame && v.stock_count <= 6;

    let seq_belief_net = resolve_seq_belief_net(cfg);
    let belief_nets = if seq_belief_net.is_some() {
        Vec::new()
    } else {
        resolve_belief_nets(cfg)
    };
    let two_tower_net = resolve_two_tower_net(cfg);
    let value_nets = if two_tower_net.is_some() {
        Vec::new()
    } else {
        resolve_value_nets(cfg)
    };
    let neural_active = seq_belief_net.is_some()
        || !belief_nets.is_empty()
        || two_tower_net.is_some()
        || !value_nets.is_empty();

    if all_plans.is_empty() {
        return SearchResult {
            best_action: Action::Pass,
            candidates: vec![],
            total_worlds: 0,
            elapsed_ms: 0,
            opp_est_dw: 0.0,
            opp_knock_threat: 0.0,
            cfr_value: 0.5,
            cfr_entropy: 0.0,
            neural_active,
            endgame_active,
        };
    }

    if all_plans.len() == 1 && !cfg.eval_all_candidates {
        let eq_v = MatchEquity::global().win_prob_to_target(
            v.score[0],
            v.score[1],
            v.target_score,
            v.dealer == v.me,
        );
        return SearchResult {
            best_action: all_plans[0].root_action,
            candidates: vec![CandidateEval {
                action: all_plans[0].root_action,
                win_prob: eq_v,
                expected_pts: 0.0,
                se_win_prob: 0.0,
                undercut_prob: None,
                gin_prob: 0.0,
                cfr_prob: 1.0,
                worlds: 0,
            }],
            total_worlds: 0,
            elapsed_ms: 0,
            opp_est_dw: 0.0,
            opp_knock_threat: 0.0,
            cfr_value: eq_v,
            cfr_entropy: 0.0,
            neural_active,
            endgame_active,
        };
    }

    // Instant Gin shortcut when playing (both direct Gin and Take -> Gin!)
    if !cfg.eval_all_candidates {
        for &p in &all_plans {
            let is_gin = match (p.root_action, p.followup) {
                (Action::Disc { c, knock: true }, None) => deadwood_mask(v.hand_mask ^ (1u64 << c)) == 0,
                (Action::Take, Some(Action::Disc { c, knock: true })) => {
                    deadwood_mask((v.hand_mask | (1u64 << v.top_pile())) ^ (1u64 << c)) == 0
                }
                _ => false,
            };
            if is_gin {
                return SearchResult {
                    best_action: p.root_action,
                    candidates: vec![CandidateEval {
                        action: p.root_action,
                        win_prob: 0.99,
                        expected_pts: 45.0,
                        se_win_prob: 0.0,
                        undercut_prob: Some(0.0),
                        gin_prob: 1.0,
                        cfr_prob: 1.0,
                        worlds: 0,
                    }],
                    total_worlds: 0,
                    elapsed_ms: t0.elapsed_ms(),
                    opp_est_dw: 0.0,
                    opp_knock_threat: 0.0,
                    cfr_value: 0.99,
                    cfr_entropy: 0.0,
                    neural_active,
                    endgame_active,
                };
            }
        }
    }

    let info = if let Some(ref sbn) = seq_belief_net {
        PublicInfo::derive_with_seq_net(v, profile, sbn)
    } else {
        PublicInfo::derive_with_nets(v, profile, &belief_nets)
    };
    if cfg.use_endgame && cfg.use_endgame_cfr && v.stock_count <= 6 {
        if let Some(mut res) = solve_endgame_cfr(
            v,
            &info,
            profile,
            seq_belief_net.as_deref(),
            cfg,
            seed,
        ) {
            res.elapsed_ms = t0.elapsed_ms();
            res.neural_active = neural_active;
            return res;
        }
    }
    let mut total_worlds = 0usize;

    // Prepare ALL candidate plans ONCE using batched AMX TwoTowerValueNet (or legacy ApexValueNet) inference!
    let all_prepped = prepare_plans(
        v,
        &info,
        profile,
        &all_plans,
        &value_nets,
        two_tower_net.as_deref(),
        cfg.two_tower_blend,
        &cfg.weights,
        cfg.match_equity,
    );

    // Disable legacy mean-centered ApexValueNet blend whenever Phase 4C TwoTowerValueNet is active!
    let eff_value_blend = if two_tower_net.is_some() && cfg.two_tower_blend > 0.0 && v.stock_count > 6 {
        0.0
    } else {
        cfg.neural_value_blend * (0.45 + 0.55 * (v.knock_limit.min(10) as f64 / 10.0))
    };

    let legal_knock = v.knock_limit.min(10);
    let is_draw_phase = matches!(v.phase, Phase::Draw | Phase::First);
    let exact_endgame_one_pass = cfg.use_endgame && v.stock_count <= 4;
    let prepped: Vec<PlanPrepared> = if exact_endgame_one_pass
        || (!is_draw_phase && cfg.eval_all_candidates)
        || all_prepped.len() <= cfg.keep_top
        || (cfg.stage1_worlds == 0 && !is_draw_phase)
    {
        all_prepped
    } else {
        let s1_worlds = if cfg.stage1_worlds == 0 { 360 } else { cfg.stage1_worlds };
        let b1 = eval_batch(v, &info, &all_prepped, s1_worlds, seed, cfg, two_tower_net.as_deref());
        total_worlds += b1.n_worlds;

        let (mut s1_wp, mut s1_pts, _, _, _, _) = b1.resolve_global_means(
            &info,
            &all_prepped,
            cfg.use_neural,
            cfg.rn_exponent,
            cfg.two_tower_blend,
            legal_knock,
        );
        if cfg.use_neural && eff_value_blend > 0.0 {
            apply_relative_neural_fusion(&all_prepped, &mut s1_wp, &mut s1_pts, eff_value_blend);
        }

        let mut scored: Vec<(usize, f64)> = (0..all_prepped.len())
            .map(|i| (i, plan_objective(s1_wp[i], s1_pts[i], cfg.match_equity)))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut keep_idx: Vec<usize> = Vec::new();
        if is_draw_phase {
            // Keep best Stock/Pass plan(s) + top 2 Take plans
            let mut alt_kept = 0;
            for &(i, _) in &scored {
                if all_prepped[i].plan.root_action != Action::Take && alt_kept < 2 {
                    keep_idx.push(i);
                    alt_kept += 1;
                }
            }
            if keep_idx.is_empty() {
                keep_idx.push(0);
            }
            let mut take_kept = 0;
            for &(i, _) in &scored {
                if all_prepped[i].plan.root_action == Action::Take && take_kept < 2 {
                    keep_idx.push(i);
                    take_kept += 1;
                }
            }
            let frontrunner = scored[0].0;
            if let Some(pos) = keep_idx.iter().position(|&x| x == frontrunner) {
                keep_idx.swap(0, pos);
            }
        } else {
            keep_idx.extend(scored.iter().take(cfg.keep_top).map(|&(i, _)| i));
            if let Some(&(best_k, _)) = scored
                .iter()
                .find(|&&(i, _)| matches!(all_prepped[i].plan.root_action, Action::Disc { knock: true, .. }))
            {
                if !keep_idx.contains(&best_k) {
                    keep_idx.push(best_k);
                }
            }
            if let Some(&(best_nk, _)) = scored
                .iter()
                .find(|&&(i, _)| matches!(all_prepped[i].plan.root_action, Action::Disc { knock: false, .. }))
            {
                if !keep_idx.contains(&best_nk) {
                    keep_idx.push(best_nk);
                }
            }
        }
        keep_idx.into_iter().map(|i| all_prepped[i].clone()).collect()
    };

    // Stage 2 + Adaptive Deepening on fresh independent worlds!
    let m = prepped.len();
    let mut accum = eval_batch(
        v,
        &info,
        &prepped,
        cfg.stage2_worlds,
        seed.wrapping_add(0x517cc1b727220a95),
        cfg,
        two_tower_net.as_deref(),
    );
    total_worlds += accum.n_worlds;

    for extra in 0..cfg.max_extra_batches {
        if m <= 1 || cfg.extra_batch_worlds == 0 || (cfg.use_endgame && v.stock_count <= 4) {
            break;
        }
        let sw = accum.sum_w.max(1e-12);
        let n = accum.n_worlds as f64;
        let mut best_i = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for i in 0..m {
            let val = plan_objective(accum.sum_wp[i] / sw, accum.sum_pts[i] / sw, cfg.match_equity);
            if val > best_val {
                best_val = val;
                best_i = i;
            }
        }
        let mut ambiguous = false;
        for i in 1..m {
            if prepped[i].plan.root_action == prepped[0].plan.root_action && best_i == 0 {
                continue;
            }
            let diff_mean = accum.diff_s1[i];
            let var = (accum.diff_s2[i] - diff_mean * diff_mean / n).max(0.0);
            let se = var.sqrt();
            if diff_mean.abs() < cfg.clear_z * se {
                ambiguous = true;
                break;
            }
        }
        if !ambiguous && best_i != 0 {
            let mut second_val = f64::NEG_INFINITY;
            for i in 0..m {
                if prepped[i].plan.root_action == prepped[best_i].plan.root_action {
                    continue;
                }
                let val = plan_objective(accum.sum_wp[i] / sw, accum.sum_pts[i] / sw, cfg.match_equity);
                if val > second_val {
                    second_val = val;
                }
            }
            if second_val > f64::NEG_INFINITY {
                let gap = (best_val - second_val).abs();
                let approx_se = (if cfg.match_equity { 0.25 } else { 20.0 }) / n.sqrt();
                if gap < cfg.clear_z * approx_se {
                    ambiguous = true;
                }
            }
        }
        if !ambiguous {
            break;
        }
        let more = eval_batch(
            v,
            &info,
            &prepped,
            cfg.extra_batch_worlds,
            seed.wrapping_add(((extra as u64) + 2).wrapping_mul(0x94d049bb133111eb)),
            cfg,
            two_tower_net.as_deref(),
        );
        total_worlds += more.n_worlds;
        accum.merge(&more);
    }

    let sw = accum.sum_w.max(1e-12);
    let n = accum.n_worlds.max(1) as f64;

    // Audit #6: Exact post-merge global Radon-Nikodym weighted averages across ALL threads!
    let (mut fused_wp, mut fused_pts, global_uc, global_gin, opp_est_dw, opp_knock_threat) =
        accum.resolve_global_means(
            &info,
            &prepped,
            cfg.use_neural,
            cfg.rn_exponent,
            cfg.two_tower_blend,
            legal_knock,
        );
    if cfg.use_neural && eff_value_blend > 0.0 {
        apply_relative_neural_fusion(&prepped, &mut fused_wp, &mut fused_pts, eff_value_blend);
    }

    // Build per-regime payoff matrix if CFR+ is explicitly enabled
    let mut payoff_mat = vec![[0.0f64; NUM_REGIMES]; m];
    for i in 0..m {
        let raw_overall = accum.sum_wp[i] / sw;
        let neural_delta = fused_wp[i] - raw_overall;
        for r in 0..NUM_REGIMES {
            if accum.regime_w[r] > 1e-6 {
                let rw = accum.regime_w[r];
                let reg_mean = accum.regime_wp[i][r] / rw;
                let shrink = (rw / (rw + 60.0)).clamp(0.0, 1.0);
                payoff_mat[i][r] = (shrink * reg_mean + (1.0 - shrink) * raw_overall + neural_delta).clamp(0.0, 1.0);
            } else {
                payoff_mat[i][r] = fused_wp[i];
            }
        }
    }

    let mut cfr_rng = Rng::from_seed(seed ^ 0xCFA0_1234_5678_9ABCu64);
    let cfr_sol = if cfg.use_cfr && m > 1 && accum.n_worlds >= 2400 {
        Some(solve_subgame_cfr(
            &payoff_mat,
            &info.archetype_weights,
            profile.exploit_trust(),
            48,
            cfg.eval_all_candidates,
            &mut cfr_rng,
        ))
    } else {
        None
    };

    let mut raw: Vec<(usize, CandidateEval)> = (0..m)
        .map(|i| {
            let wp = fused_wp[i];
            let pts = fused_pts[i];
            let var_wp = (accum.sum_wp2[i] - accum.sum_wp[i] * accum.sum_wp[i] / n).max(0.0);
            let se_wp = var_wp.sqrt() / sw;
            let is_knock = prepped[i].knock_info.is_some();
            let cfr_p = cfr_sol.as_ref().map(|s| s.strategy[i]).unwrap_or(0.0);
            (
                i,
                CandidateEval {
                    action: prepped[i].plan.root_action,
                    win_prob: wp,
                    expected_pts: pts,
                    se_win_prob: se_wp,
                    undercut_prob: if is_knock {
                        Some(global_uc[i])
                    } else {
                        None
                    },
                    gin_prob: global_gin[i],
                    cfr_prob: cfr_p,
                    worlds: accum.n_worlds,
                },
            )
        })
        .collect();

    raw.sort_by(|a, b| {
        let ka = plan_objective(a.1.win_prob, a.1.expected_pts, cfg.match_equity);
        let kb = plan_objective(b.1.win_prob, b.1.expected_pts, cfg.match_equity);
        kb.partial_cmp(&ka).unwrap_or(std::cmp::Ordering::Equal)
    });

    // Deduplicate by root_action (retaining the optimal Take follow-up & optimal ContKnockPolicy outer-max!)
    let mut results: Vec<CandidateEval> = Vec::with_capacity(raw.len());
    for (_, c) in raw {
        if let Some(existing) = results.iter_mut().find(|r| r.action == c.action) {
            existing.cfr_prob += c.cfr_prob;
        } else {
            results.push(c);
        }
    }

    let (best_action, cfr_value, cfr_entropy) = if let Some(ref sol) = cfr_sol {
        let cfr_act = prepped[sol.chosen_idx].plan.root_action;
        let top_wp = results[0].win_prob;
        let cfr_wp = results.iter().find(|r| r.action == cfr_act).map(|r| r.win_prob).unwrap_or(0.0);
        if !cfg.eval_all_candidates && (top_wp - cfr_wp) <= 0.0025 {
            (cfr_act, sol.subgame_value, sol.entropy)
        } else {
            (results[0].action, results[0].win_prob, sol.entropy)
        }
    } else {
        if let Some(r0) = results.first_mut() {
            r0.cfr_prob = 1.0;
        }
        (results[0].action, results[0].win_prob, 0.0)
    };

    SearchResult {
        best_action,
        candidates: results,
        total_worlds,
        elapsed_ms: t0.elapsed_ms(),
        opp_est_dw,
        opp_knock_threat,
        cfr_value,
        cfr_entropy,
        neural_active,
        endgame_active,
    }
}

/// Outcome of preparing a distributed multi-worker search (e.g. browser Web Worker pool).
pub enum DistributedPrepareOutcome {
    Immediate(SearchResult),
    Session(Box<PreparedSearchSession>),
}

/// Reusable prepared search context cached per worker across Stage 1, Stage 2, and adaptive batches.
pub struct PreparedSearchSession {
    v: PlayerView,
    profile: MatchOpponentProfile,
    cfg: SearchConfig,
    seed: u64,
    info: PublicInfo,
    all_prepped: Vec<PlanPrepared>,
    selected_indices: Vec<usize>,
    two_tower: Option<Arc<TwoTowerValueNet>>,
    eff_value_blend: f64,
    neural_active: bool,
    endgame_active: bool,
    needs_stage1: bool,
    pile_mask: u64,
    stage2_accum: Option<BatchAccum>,
    total_worlds: usize,
}

impl PreparedSearchSession {
    pub fn needs_stage1(&self) -> bool {
        self.needs_stage1
    }

    pub fn config(&self) -> &SearchConfig {
        &self.cfg
    }

    /// Evaluates one disjoint chunk of worlds (`count`, `start_w_idx`, `chunk_seed`) on a single worker.
    pub fn eval_chunk(
        &self,
        plan_indices: Option<&[usize]>,
        count: usize,
        start_w_idx: usize,
        chunk_seed: u64,
    ) -> Result<BatchAccum, String> {
        let subset: Vec<PlanPrepared>;
        let cands: &[PlanPrepared] = match plan_indices {
            None => &self.all_prepped,
            Some(idxs) => {
                if idxs.is_empty() {
                    return Err("empty plan_indices for chunk".to_string());
                }
                let mut v = Vec::with_capacity(idxs.len());
                for &i in idxs {
                    let p = self
                        .all_prepped
                        .get(i)
                        .ok_or_else(|| format!("plan index {} out of bounds", i))?;
                    v.push(p.clone());
                }
                subset = v;
                &subset
            }
        };
        let eq = MatchEquity::global();
        let stratify_stock =
            matches!(self.v.phase, Phase::Draw | Phase::First) || self.v.stock_count <= 6;
        let legal_knock = self.v.knock_limit.min(10);
        let use_tt =
            self.two_tower.is_some() && self.cfg.two_tower_blend > 0.0 && self.v.stock_count > 6;
        let eq_lut = if use_tt {
            Some(build_match_equity_lut(
                self.v.score[0],
                self.v.score[1],
                self.v.target_score,
                self.v.dealer,
                self.v.me,
                eq,
            ))
        } else {
            None
        };
        Ok(eval_batch_chunk_single_thread(
            &self.v,
            &self.info,
            cands,
            count,
            start_w_idx,
            chunk_seed,
            stratify_stock,
            legal_knock,
            self.pile_mask,
            use_tt,
            self.two_tower.as_deref(),
            eq_lut.as_ref(),
            &self.cfg,
            eq,
        ))
    }

    /// Selects Stage 2 candidate indices from the merged Stage 1 accumulator (exact RN parity).
    pub fn select_stage1(&mut self, merged_s1: &BatchAccum) -> Result<Vec<usize>, String> {
        if merged_s1.sum_wp.len() != self.all_prepped.len() {
            return Err("Stage 1 plan count mismatch".to_string());
        }
        self.total_worlds += merged_s1.n_worlds;
        let legal_knock = self.v.knock_limit.min(10);
        let is_draw_phase = matches!(self.v.phase, Phase::Draw | Phase::First);

        let (mut s1_wp, mut s1_pts, _, _, _, _) = merged_s1.resolve_global_means(
            &self.info,
            &self.all_prepped,
            self.cfg.use_neural,
            self.cfg.rn_exponent,
            self.cfg.two_tower_blend,
            legal_knock,
        );
        if self.cfg.use_neural && self.eff_value_blend > 0.0 {
            apply_relative_neural_fusion(
                &self.all_prepped,
                &mut s1_wp,
                &mut s1_pts,
                self.eff_value_blend,
            );
        }

        let mut scored: Vec<(usize, f64)> = (0..self.all_prepped.len())
            .map(|i| (i, plan_objective(s1_wp[i], s1_pts[i], self.cfg.match_equity)))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut keep_idx: Vec<usize> = Vec::new();
        if is_draw_phase {
            let mut alt_kept = 0;
            for &(i, _) in &scored {
                if self.all_prepped[i].plan.root_action != Action::Take && alt_kept < 2 {
                    keep_idx.push(i);
                    alt_kept += 1;
                }
            }
            if keep_idx.is_empty() {
                keep_idx.push(0);
            }
            let mut take_kept = 0;
            for &(i, _) in &scored {
                if self.all_prepped[i].plan.root_action == Action::Take && take_kept < 2 {
                    keep_idx.push(i);
                    take_kept += 1;
                }
            }
            let frontrunner = scored[0].0;
            if let Some(pos) = keep_idx.iter().position(|&x| x == frontrunner) {
                keep_idx.swap(0, pos);
            }
        } else {
            keep_idx.extend(scored.iter().take(self.cfg.keep_top).map(|&(i, _)| i));
            if let Some(&(best_k, _)) = scored.iter().find(|&&(i, _)| {
                matches!(
                    self.all_prepped[i].plan.root_action,
                    Action::Disc { knock: true, .. }
                )
            }) {
                if !keep_idx.contains(&best_k) {
                    keep_idx.push(best_k);
                }
            }
            if let Some(&(best_nk, _)) = scored.iter().find(|&&(i, _)| {
                matches!(
                    self.all_prepped[i].plan.root_action,
                    Action::Disc { knock: false, .. }
                )
            }) {
                if !keep_idx.contains(&best_nk) {
                    keep_idx.push(best_nk);
                }
            }
        }
        self.selected_indices = keep_idx.clone();
        Ok(keep_idx)
    }

    /// Merges a Stage 2 or adaptive extra batch and reports `(needs_more_batches, total_worlds)`.
    pub fn merge_stage2(
        &mut self,
        merged_batch: BatchAccum,
        is_initial: bool,
    ) -> Result<(bool, usize), String> {
        let expected_m = self.selected_indices.len();
        if merged_batch.sum_wp.len() != expected_m {
            return Err(format!(
                "Stage 2 plan count mismatch: got {}, expected {}",
                merged_batch.sum_wp.len(),
                expected_m
            ));
        }
        self.total_worlds += merged_batch.n_worlds;
        if is_initial || self.stage2_accum.is_none() {
            self.stage2_accum = Some(merged_batch);
        } else if let Some(ref mut acc) = self.stage2_accum {
            acc.merge(&merged_batch);
        }

        let accum = self.stage2_accum.as_ref().expect("stage2_accum just set");
        let m = expected_m;
        if m <= 1
            || self.cfg.extra_batch_worlds == 0
            || (self.cfg.use_endgame && self.v.stock_count <= 4)
        {
            return Ok((false, self.total_worlds));
        }

        let sw = accum.sum_w.max(1e-12);
        let n = accum.n_worlds as f64;
        let mut best_i = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for i in 0..m {
            let val = plan_objective(
                accum.sum_wp[i] / sw,
                accum.sum_pts[i] / sw,
                self.cfg.match_equity,
            );
            if val > best_val {
                best_val = val;
                best_i = i;
            }
        }
        let mut ambiguous = false;
        for i in 1..m {
            if self.all_prepped[self.selected_indices[i]].plan.root_action
                == self.all_prepped[self.selected_indices[0]].plan.root_action
                && best_i == 0
            {
                continue;
            }
            let diff_mean = accum.diff_s1[i];
            let var = (accum.diff_s2[i] - diff_mean * diff_mean / n).max(0.0);
            let se = var.sqrt();
            if diff_mean.abs() < self.cfg.clear_z * se {
                ambiguous = true;
                break;
            }
        }
        if !ambiguous && best_i != 0 {
            let mut second_val = f64::NEG_INFINITY;
            for i in 0..m {
                if self.all_prepped[self.selected_indices[i]].plan.root_action
                    == self.all_prepped[self.selected_indices[best_i]].plan.root_action
                {
                    continue;
                }
                let val = plan_objective(
                    accum.sum_wp[i] / sw,
                    accum.sum_pts[i] / sw,
                    self.cfg.match_equity,
                );
                if val > second_val {
                    second_val = val;
                }
            }
            if second_val > f64::NEG_INFINITY {
                let gap = (best_val - second_val).abs();
                let approx_se = (if self.cfg.match_equity { 0.25 } else { 20.0 }) / n.sqrt();
                if gap < self.cfg.clear_z * approx_se {
                    ambiguous = true;
                }
            }
        }
        Ok((ambiguous, self.total_worlds))
    }

    /// Finalizes the merged Stage 2 accumulator into the exact `SearchResult`.
    pub fn finalize(&self) -> Result<SearchResult, String> {
        let accum = self
            .stage2_accum
            .as_ref()
            .ok_or_else(|| "cannot finalize before Stage 2 merge".to_string())?;
        let prepped: Vec<PlanPrepared> = self
            .selected_indices
            .iter()
            .map(|&i| self.all_prepped[i].clone())
            .collect();
        let m = prepped.len();
        let sw = accum.sum_w.max(1e-12);
        let n = accum.n_worlds.max(1) as f64;
        let legal_knock = self.v.knock_limit.min(10);

        let (mut fused_wp, mut fused_pts, global_uc, global_gin, opp_est_dw, opp_knock_threat) =
            accum.resolve_global_means(
                &self.info,
                &prepped,
                self.cfg.use_neural,
                self.cfg.rn_exponent,
                self.cfg.two_tower_blend,
                legal_knock,
            );
        if self.cfg.use_neural && self.eff_value_blend > 0.0 {
            apply_relative_neural_fusion(
                &prepped,
                &mut fused_wp,
                &mut fused_pts,
                self.eff_value_blend,
            );
        }

        let mut payoff_mat = vec![[0.0f64; NUM_REGIMES]; m];
        for i in 0..m {
            let raw_overall = accum.sum_wp[i] / sw;
            let neural_delta = fused_wp[i] - raw_overall;
            for (r, slot) in payoff_mat[i].iter_mut().enumerate() {
                if accum.regime_w[r] > 1e-6 {
                    let rw = accum.regime_w[r];
                    let reg_mean = accum.regime_wp[i][r] / rw;
                    let shrink = (rw / (rw + 60.0)).clamp(0.0, 1.0);
                    *slot = (shrink * reg_mean + (1.0 - shrink) * raw_overall + neural_delta)
                        .clamp(0.0, 1.0);
                } else {
                    *slot = fused_wp[i];
                }
            }
        }

        let mut cfr_rng = Rng::from_seed(self.seed ^ 0xCFA0_1234_5678_9ABCu64);
        let cfr_sol = if self.cfg.use_cfr && m > 1 && accum.n_worlds >= 2400 {
            Some(solve_subgame_cfr(
                &payoff_mat,
                &self.info.archetype_weights,
                self.profile.exploit_trust(),
                48,
                self.cfg.eval_all_candidates,
                &mut cfr_rng,
            ))
        } else {
            None
        };

        let mut raw: Vec<(usize, CandidateEval)> = (0..m)
            .map(|i| {
                let wp = fused_wp[i];
                let pts = fused_pts[i];
                let var_wp = (accum.sum_wp2[i] - accum.sum_wp[i] * accum.sum_wp[i] / n).max(0.0);
                let se_wp = var_wp.sqrt() / sw;
                let is_knock = prepped[i].knock_info.is_some();
                let cfr_p = cfr_sol.as_ref().map(|s| s.strategy[i]).unwrap_or(0.0);
                (
                    i,
                    CandidateEval {
                        action: prepped[i].plan.root_action,
                        win_prob: wp,
                        expected_pts: pts,
                        se_win_prob: se_wp,
                        undercut_prob: if is_knock { Some(global_uc[i]) } else { None },
                        gin_prob: global_gin[i],
                        cfr_prob: cfr_p,
                        worlds: accum.n_worlds,
                    },
                )
            })
            .collect();

        raw.sort_by(|a, b| {
            let ka = plan_objective(a.1.win_prob, a.1.expected_pts, self.cfg.match_equity);
            let kb = plan_objective(b.1.win_prob, b.1.expected_pts, self.cfg.match_equity);
            kb.partial_cmp(&ka).unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut results: Vec<CandidateEval> = Vec::with_capacity(raw.len());
        for (_, c) in raw {
            if let Some(existing) = results.iter_mut().find(|r| r.action == c.action) {
                existing.cfr_prob += c.cfr_prob;
            } else {
                results.push(c);
            }
        }

        let (best_action, cfr_value, cfr_entropy) = if let Some(ref sol) = cfr_sol {
            let cfr_act = prepped[sol.chosen_idx].plan.root_action;
            let top_wp = results[0].win_prob;
            let cfr_wp = results
                .iter()
                .find(|r| r.action == cfr_act)
                .map(|r| r.win_prob)
                .unwrap_or(0.0);
            if !self.cfg.eval_all_candidates && (top_wp - cfr_wp) <= 0.0025 {
                (cfr_act, sol.subgame_value, sol.entropy)
            } else {
                (results[0].action, results[0].win_prob, sol.entropy)
            }
        } else {
            if let Some(r0) = results.first_mut() {
                r0.cfr_prob = 1.0;
            }
            (results[0].action, results[0].win_prob, 0.0)
        };

        Ok(SearchResult {
            best_action,
            candidates: results,
            total_worlds: self.total_worlds,
            elapsed_ms: 0,
            opp_est_dw,
            opp_knock_threat,
            cfr_value,
            cfr_entropy,
            neural_active: self.neural_active,
            endgame_active: self.endgame_active,
        })
    }
}

/// Prepares a move for parallel Web Worker execution (or immediately resolves instant shortcuts / Endgame CFR+).
pub fn prepare_distributed_search(
    v: PlayerView,
    profile: MatchOpponentProfile,
    cfg: SearchConfig,
    seed: u64,
) -> DistributedPrepareOutcome {
    let all_plans = build_plans(&v, cfg.eval_all_candidates);
    let endgame_active = cfg.use_endgame && v.stock_count <= 6;

    let seq_belief_net = resolve_seq_belief_net(&cfg);
    let belief_nets = if seq_belief_net.is_some() {
        Vec::new()
    } else {
        resolve_belief_nets(&cfg)
    };
    let two_tower_net = resolve_two_tower_net(&cfg);
    let value_nets = if two_tower_net.is_some() {
        Vec::new()
    } else {
        resolve_value_nets(&cfg)
    };
    let neural_active = seq_belief_net.is_some()
        || !belief_nets.is_empty()
        || two_tower_net.is_some()
        || !value_nets.is_empty();

    if all_plans.is_empty() {
        return DistributedPrepareOutcome::Immediate(SearchResult {
            best_action: Action::Pass,
            candidates: vec![],
            total_worlds: 0,
            elapsed_ms: 0,
            opp_est_dw: 0.0,
            opp_knock_threat: 0.0,
            cfr_value: 0.5,
            cfr_entropy: 0.0,
            neural_active,
            endgame_active,
        });
    }

    if all_plans.len() == 1 && !cfg.eval_all_candidates {
        let eq_v = MatchEquity::global().win_prob_to_target(
            v.score[0],
            v.score[1],
            v.target_score,
            v.dealer == v.me,
        );
        return DistributedPrepareOutcome::Immediate(SearchResult {
            best_action: all_plans[0].root_action,
            candidates: vec![CandidateEval {
                action: all_plans[0].root_action,
                win_prob: eq_v,
                expected_pts: 0.0,
                se_win_prob: 0.0,
                undercut_prob: None,
                gin_prob: 0.0,
                cfr_prob: 1.0,
                worlds: 0,
            }],
            total_worlds: 0,
            elapsed_ms: 0,
            opp_est_dw: 0.0,
            opp_knock_threat: 0.0,
            cfr_value: eq_v,
            cfr_entropy: 0.0,
            neural_active,
            endgame_active,
        });
    }

    if !cfg.eval_all_candidates {
        for &p in &all_plans {
            let is_gin = match (p.root_action, p.followup) {
                (Action::Disc { c, knock: true }, None) => {
                    deadwood_mask(v.hand_mask ^ (1u64 << c)) == 0
                }
                (Action::Take, Some(Action::Disc { c, knock: true })) => {
                    deadwood_mask((v.hand_mask | (1u64 << v.top_pile())) ^ (1u64 << c)) == 0
                }
                _ => false,
            };
            if is_gin {
                return DistributedPrepareOutcome::Immediate(SearchResult {
                    best_action: p.root_action,
                    candidates: vec![CandidateEval {
                        action: p.root_action,
                        win_prob: 0.99,
                        expected_pts: 45.0,
                        se_win_prob: 0.0,
                        undercut_prob: Some(0.0),
                        gin_prob: 1.0,
                        cfr_prob: 1.0,
                        worlds: 0,
                    }],
                    total_worlds: 0,
                    elapsed_ms: 0,
                    opp_est_dw: 0.0,
                    opp_knock_threat: 0.0,
                    cfr_value: 0.99,
                    cfr_entropy: 0.0,
                    neural_active,
                    endgame_active,
                });
            }
        }
    }

    let info = if let Some(ref sbn) = seq_belief_net {
        PublicInfo::derive_with_seq_net(&v, &profile, sbn)
    } else {
        PublicInfo::derive_with_nets(&v, &profile, &belief_nets)
    };
    if cfg.use_endgame && cfg.use_endgame_cfr && v.stock_count <= 6 {
        if let Some(mut res) =
            solve_endgame_cfr(&v, &info, &profile, seq_belief_net.as_deref(), &cfg, seed)
        {
            res.neural_active = neural_active;
            return DistributedPrepareOutcome::Immediate(res);
        }
    }

    let all_prepped = prepare_plans(
        &v,
        &info,
        &profile,
        &all_plans,
        &value_nets,
        two_tower_net.as_deref(),
        cfg.two_tower_blend,
        &cfg.weights,
        cfg.match_equity,
    );

    let eff_value_blend = if two_tower_net.is_some() && cfg.two_tower_blend > 0.0 && v.stock_count > 6 {
        0.0
    } else {
        cfg.neural_value_blend * (0.45 + 0.55 * (v.knock_limit.min(10) as f64 / 10.0))
    };

    let is_draw_phase = matches!(v.phase, Phase::Draw | Phase::First);
    let exact_endgame_one_pass = cfg.use_endgame && v.stock_count <= 4;
    let skip_s1 = exact_endgame_one_pass
        || (!is_draw_phase && cfg.eval_all_candidates)
        || all_prepped.len() <= cfg.keep_top
        || (cfg.stage1_worlds == 0 && !is_draw_phase);

    let selected_indices = (0..all_prepped.len()).collect();
    let mut pile_mask = 0u64;
    for &c in &v.pile {
        pile_mask |= 1u64 << c;
    }

    DistributedPrepareOutcome::Session(Box::new(PreparedSearchSession {
        v,
        profile,
        cfg,
        seed,
        info,
        all_prepped,
        selected_indices,
        two_tower: two_tower_net,
        eff_value_blend,
        neural_active,
        endgame_active,
        needs_stage1: !skip_s1,
        pile_mask,
        stage2_accum: None,
        total_worlds: 0,
    }))
}

#[cfg(test)]
mod distributed_tests {
    use super::*;
    use crate::game::GameState;

    #[test]
    fn batch_accum_binary_roundtrip_and_corrupt_rejection() {
        let mut a = BatchAccum::new(3);
        a.n_worlds = 42;
        a.sum_w = 41.5;
        a.sum_opp_dw = 780.25;
        a.sum_opp_knock = 6.125;
        a.regime_w = [12.0, 8.5, 11.0, 10.0];
        a.bin_w[4] = 5.25;
        a.sum_wp[1] = 22.75;
        a.bin_tt_pts[2][7] = -14.5;
        let bytes = a.to_bytes();
        let b = BatchAccum::from_bytes(&bytes).expect("valid roundtrip");
        assert_eq!(b.n_worlds, a.n_worlds);
        assert_eq!(b.sum_w.to_bits(), a.sum_w.to_bits());
        assert_eq!(b.sum_wp[1].to_bits(), a.sum_wp[1].to_bits());
        assert_eq!(b.bin_tt_pts[2][7].to_bits(), a.bin_tt_pts[2][7].to_bits());

        assert!(BatchAccum::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(BatchAccum::from_bytes(&bad_magic).is_err());
        assert!(BatchAccum::merge_length_prefixed(&[]).is_err());
    }

    #[test]
    fn distributed_multi_worker_search_matches_native_multithreaded_bit_exact() {
        let mut rng = Rng::from_seed(0x5A1E_0042);
        let mut g = GameState::deal_random(&mut rng, 1);
        g.act(Action::Pass).unwrap();
        g.act(Action::Pass).unwrap();
        g.act(Action::Stock).unwrap();
        let v = g.view(g.turn, [35, 42]);
        let prof = MatchOpponentProfile::default();
        let mut cfg = SearchConfig::wasm_live_pool(4);
        cfg.stage1_worlds = 160;
        cfg.stage2_worlds = 320;
        cfg.extra_batch_worlds = 160;
        cfg.max_extra_batches = 2;
        cfg.threads = 4;

        let seed = 0xCAFE_BABE_1234_5678u64;
        let native = search_best_move(&v, &prof, &cfg, seed);

        let pack_chunks = |chunks: Vec<Vec<u8>>| -> Vec<u8> {
            let mut blob = Vec::new();
            for c in chunks {
                blob.extend_from_slice(&(c.len() as u32).to_le_bytes());
                blob.extend_from_slice(&c);
            }
            blob
        };

        let run_parallel_stage = |sess: &PreparedSearchSession,
                                  plan_idxs: Option<&[usize]>,
                                  total_n: usize,
                                  base_seed: u64,
                                  workers: usize|
         -> BatchAccum {
            let base_per = total_n / workers;
            let rem = total_n % workers;
            let mut off = 0usize;
            let mut blobs = Vec::with_capacity(workers);
            for t in 0..workers {
                let cnt = base_per + if t < rem { 1 } else { 0 };
                let tseed = base_seed
                    ^ ((t as u64).wrapping_mul(0x9e3779b97f4a7c15)).wrapping_add(1337);
                let acc = sess.eval_chunk(plan_idxs, cnt, off, tseed).unwrap();
                blobs.push(acc.to_bytes());
                off += cnt;
            }
            BatchAccum::merge_length_prefixed(&pack_chunks(blobs)).unwrap()
        };

        let dist = match prepare_distributed_search(v.clone(), prof, cfg.clone(), seed) {
            DistributedPrepareOutcome::Immediate(r) => r,
            DistributedPrepareOutcome::Session(mut sess) => {
                let keep = if sess.needs_stage1() {
                    let s1 = run_parallel_stage(&sess, None, cfg.stage1_worlds, seed, 4);
                    Some(sess.select_stage1(&s1).unwrap())
                } else {
                    None
                };
                let s2 = run_parallel_stage(
                    &sess,
                    keep.as_deref(),
                    cfg.stage2_worlds,
                    seed.wrapping_add(0x517cc1b727220a95),
                    4,
                );
                let (mut amb, _) = sess.merge_stage2(s2, true).unwrap();
                for extra in 0..cfg.max_extra_batches {
                    if !amb {
                        break;
                    }
                    let more = run_parallel_stage(
                        &sess,
                        keep.as_deref(),
                        cfg.extra_batch_worlds,
                        seed.wrapping_add(((extra as u64) + 2).wrapping_mul(0x94d049bb133111eb)),
                        4,
                    );
                    amb = sess.merge_stage2(more, false).unwrap().0;
                }
                sess.finalize().unwrap()
            }
        };

        assert_eq!(dist.best_action, native.best_action);
        assert_eq!(dist.total_worlds, native.total_worlds);
        assert_eq!(dist.candidates.len(), native.candidates.len());
        assert_eq!(
            dist.candidates[0].win_prob.to_bits(),
            native.candidates[0].win_prob.to_bits()
        );
        assert_eq!(
            dist.candidates[0].expected_pts.to_bits(),
            native.candidates[0].expected_pts.to_bits()
        );
        assert_eq!(dist.opp_est_dw.to_bits(), native.opp_est_dw.to_bits());
    }
}
