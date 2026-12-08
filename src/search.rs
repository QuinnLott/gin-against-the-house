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
    align_worlds_to_neural_belief, sample_world, MatchOpponentProfile, OppArchetype, PublicInfo,
    World,
};
use crate::belief_net::get_global_belief_ensemble;
use crate::cards::{analyze_mask, deadwood_mask, Rng};
use crate::cfr::{solve_subgame_cfr, NUM_REGIMES};
use crate::endgame::eval_endgame_world;
use crate::eval::{
    apex_rollout_action, apex_rollout_action_with_belief, best_discard_11, ApexWeights, MatchEquity,
};
use crate::game::{settle_knock_fast, Action, FastState, LogKind, Phase, PlayerView, ResultKind};
use crate::nn::{sigmoid, Mlp};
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
    pub weights: ApexWeights,
}

impl SearchConfig {
    /// Full-strength localhost Tier 3 Grandmaster config (~120–320ms on 18 cores, up to 54,000 worlds!).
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
            continue_edge: 0.012,
            use_neural: true,
            use_cfr: true,
            use_endgame: true,
            neural_value_blend: 0.45,
            rn_exponent: 0.55,
            belief_net_override: None,
            value_net_override: None,
            belief_ensemble_override: None,
            value_ensemble_override: None,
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
            continue_edge: 0.010,
            use_neural: true,
            use_cfr: false, // Coach uses deterministic exact expected values!
            use_endgame: true,
            neural_value_blend: 0.45,
            rn_exponent: 0.55,
            belief_net_override: None,
            value_net_override: None,
            belief_ensemble_override: None,
            value_ensemble_override: None,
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
            continue_edge: 0.012,
            use_neural: true,
            use_cfr: true,
            use_endgame: true,
            neural_value_blend: 0.45,
            rn_exponent: 0.55,
            belief_net_override: None,
            value_net_override: None,
            belief_ensemble_override: None,
            value_ensemble_override: None,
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
            continue_edge: 0.012,
            use_neural: true,
            use_cfr: true,
            use_endgame: true,
            neural_value_blend: 0.45,
            rn_exponent: 0.55,
            belief_net_override: None,
            value_net_override: None,
            belief_ensemble_override: None,
            value_ensemble_override: None,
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
            continue_edge: 0.012,
            use_neural: true,
            use_cfr: true,
            use_endgame: true,
            neural_value_blend: 0.45,
            rn_exponent: 0.55,
            belief_net_override: None,
            value_net_override: None,
            belief_ensemble_override: None,
            value_ensemble_override: None,
            weights: ApexWeights::default(),
        }
    }

    /// Browser WASM live config: full Tier 3 2x Ensemble (tournament strength, ~150-300ms/move in-browser).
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
            continue_edge: 0.012,
            use_neural: true,
            use_cfr: true,
            use_endgame: true,
            neural_value_blend: 0.45,
            rn_exponent: 0.55,
            belief_net_override: None,
            value_net_override: None,
            belief_ensemble_override: None,
            value_ensemble_override: None,
            weights: ApexWeights::default(),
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
            continue_edge: 0.010,
            use_neural: true,
            use_cfr: false,
            use_endgame: true,
            neural_value_blend: 0.45,
            rn_exponent: 0.55,
            belief_net_override: None,
            value_net_override: None,
            belief_ensemble_override: None,
            value_ensemble_override: None,
            weights: ApexWeights::default(),
        }
    }

    /// Pure v1 Apex (non-neural, non-CFR) baseline for apples-to-apples Tier 3 vs Tier 1 A/B comparison!
    pub fn v1_baseline() -> Self {
        Self {
            use_neural: false,
            use_cfr: false,
            use_endgame: false,
            neural_value_blend: 0.0,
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
}

#[derive(Clone)]
struct PlanPrepared {
    plan: Plan,
    knock_info: Option<(u8, Vec<crate::cards::Meld>)>,
    /// Optional neural Public-Belief evaluation of the resulting 10-card state (for non-knock plans!)
    neural_pbs_wp: Option<f64>,
    neural_pbs_pts: Option<f64>,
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
        }],
        Phase::First | Phase::Draw => {
            let alt = if v.phase == Phase::First {
                Action::Pass
            } else {
                Action::Stock
            };
            let mut plans = Vec::with_capacity(22);
            plans.push(Plan {
                root_action: alt,
                followup: None,
            });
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
            let legal_knock = v.knock_limit.min(10);
            for (c, dw) in opts {
                if dw == 0 {
                    plans.push(Plan {
                        root_action: Action::Take,
                        followup: Some(Action::Disc { c, knock: true }),
                    });
                } else {
                    if dw <= legal_knock {
                        plans.push(Plan {
                            root_action: Action::Take,
                            followup: Some(Action::Disc { c, knock: true }),
                        });
                    }
                    if dw <= min_dw + 14 {
                        plans.push(Plan {
                            root_action: Action::Take,
                            followup: Some(Action::Disc { c, knock: false }),
                        });
                    }
                }
            }
            plans
        }
        Phase::Disc => {
            let legal_knock = v.knock_limit.min(10);
            let mut plans = Vec::with_capacity(22);
            for &c in &v.hand {
                if c as i8 == v.taken {
                    continue;
                }
                let dw = deadwood_mask(v.hand_mask ^ (1u64 << c));
                if dw == 0 {
                    plans.push(Plan {
                        root_action: Action::Disc { c, knock: true },
                        followup: None,
                    });
                    if include_non_knock_gin {
                        plans.push(Plan {
                            root_action: Action::Disc { c, knock: false },
                            followup: None,
                        });
                    }
                } else {
                    if dw <= legal_knock {
                        plans.push(Plan {
                            root_action: Action::Disc { c, knock: true },
                            followup: None,
                        });
                    }
                    plans.push(Plan {
                        root_action: Action::Disc { c, knock: false },
                        followup: None,
                    });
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
    w: &ApexWeights,
) -> Vec<PlanPrepared> {
    let base_s2 = extract_my_second_order(v);
    let mut pile_mask = 0u64;
    for &c in &v.pile {
        pile_mask |= 1u64 << c;
    }

    let has_vnet = !value_nets.is_empty() && v.stock_count > 6;

    // 1. If evaluating `Stock` in Phase::Draw, compute exact 1-ply expected ApexValueNet value
    // across ALL unseen possible top-of-stock cards in a SINGLE batched AMX GEMM!
    let stock_neural_ev: Option<(f64, f64)> = if has_vnet && v.phase == Phase::Draw {
        let unseen = &info.unseen;
        if !unseen.is_empty() {
            let mut batch_x = vec![0.0f32; unseen.len() * VALUE_IN];
            let mut weights_s = Vec::with_capacity(unseen.len());
            let def_mult = w.def_base + w.def_stage_slope * info.stage as f64;
            let mut feat_buf = [0.0f32; VALUE_IN];
            for (idx, &sc) in unseen.iter().enumerate() {
                let p_stock = (1.0 - info.hold_prob[sc as usize]).clamp(0.05, 1.0);
                weights_s.push(p_stock);
                let h11 = v.hand_mask | (1u64 << sc);
                let seen_after = info.seen_mask | (1u64 << sc);
                let (dc, _dw, _) = best_discard_11(
                    h11,
                    -1,
                    seen_after,
                    info.known_opp_mask,
                    info.opp_disc_mask,
                    info.opp_decl_mask,
                    info.stage + 1,
                    def_mult,
                    w,
                );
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
                batch_x[idx * VALUE_IN..(idx + 1) * VALUE_IN].copy_from_slice(&feat_buf);
            }
            let out = forward_batch_value_ensemble(value_nets, &batch_x, unseen.len());
            let mut wsum = 0.0;
            let mut wp_sum = 0.0;
            let mut pts_sum = 0.0;
            for (idx, &pw) in weights_s.iter().enumerate() {
                let row = &out[idx * VALUE_OUT..(idx + 1) * VALUE_OUT];
                let wp = (sigmoid(row[0]) as f64).clamp(0.001, 0.999);
                let pts = (row[1] as f64 * 40.0).clamp(-90.0, 90.0);
                wsum += pw;
                wp_sum += pw * wp;
                pts_sum += pw * pts;
            }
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

        if knock_info.is_none() && has_vnet {
            match (plan.root_action, plan.followup) {
                (Action::Stock, None) => {
                    if let Some((wp, pts)) = stock_neural_ev {
                        neural_pbs_wp = Some(wp);
                        neural_pbs_pts = Some(pts);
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
    // Exact wall-void shortcut at `stock <= 2` (guarantees 0-pt void vs exact knock showdown!)
    if cfg.use_endgame && v.stock_count <= 2 {
        return eval_endgame_world(
            v,
            cand.plan.root_action,
            cand.plan.followup,
            cand.knock_info.as_ref(),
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
    st.apply(cand.plan.root_action);
    if let Some(fu) = cand.plan.followup {
        st.apply(fu);
    }

    let me = v.me;
    let w = &cfg.weights;
    let mut guard = 0u32;
    while st.phase != Phase::Over && guard < 200 {
        guard += 1;
        let a = if st.turn == me {
            let rd = if guard <= 6 { Some(&info.card_danger) } else { None };
            apex_rollout_action_with_belief(&st, v.score[0], v.score[1], OppArchetype::BalancedExpert, w, rd)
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
    let mut wp = eq.outcome_equity_to_target(v.score[0], v.score[1], v.target_score, v.dealer, me, &res);

    // Terminal-vs-Rollout continuation skill-edge adjustment
    if cfg.continue_edge > 0.0 && v.stock_count >= 5 {
        let rem_frac = ((v.stock_count as f64) / 26.0).clamp(0.15, 1.0);
        wp = (wp + cfg.continue_edge * rem_frac).min(1.0);
    }

    let is_gin = res.kind == ResultKind::Gin && res.winner == me;
    let is_undercut = res.kind == ResultKind::Undercut && res.knocker == me;
    (wp, signed_pts as f64, is_undercut, is_gin)
}

#[derive(Clone)]
struct BatchAccum {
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
    /// Per-archetype payoff matrix sums for Tier 3 Regularized CFR+!
    regime_w: [f64; NUM_REGIMES],
    regime_wp: Vec<[f64; NUM_REGIMES]>,
}

impl BatchAccum {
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
        }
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

fn eval_batch(
    v: &PlayerView,
    info: &PublicInfo,
    cands: &[PlanPrepared],
    n_worlds: usize,
    base_seed: u64,
    cfg: &SearchConfig,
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

    let run_chunk = |count: usize, seed: u64| -> BatchAccum {
        let mut rng = Rng::from_seed(seed);
        let mut acc = BatchAccum::new(m);
        let unseen_n = info.unseen.len();

        // Sample the chunk's worlds first, then apply exact Radon-Nikodym neural belief alignment!
        let mut worlds = Vec::with_capacity(count);
        for w_idx in 0..count {
            let mut world = sample_world(info, &mut rng);
            if (matches!(v.phase, Phase::Draw | Phase::First) || v.stock_count <= 6)
                && world.stock_len > 1
                && unseen_n > 0
            {
                let target_idx = w_idx % (world.stock_len as usize);
                world.stock.swap(0, target_idx);
            }
            worlds.push(world);
        }
        let legal_knock = v.knock_limit.min(10);
        if cfg.use_neural {
            // Scale neural deadwood-bin tilt smoothly when Oklahoma knock_limit < 10 so exact
            // Oklahoma survival conditioning governs legal non-knock hands (3..10 dw under low flips).
            let eff_rn = cfg.rn_exponent * (legal_knock as f64 / 10.0);
            align_worlds_to_neural_belief(info, &mut worlds, eff_rn);
        }

        for world in &worlds {
            let ww = world.weight;
            let reg = world.archetype as usize;
            acc.n_worlds += 1;
            acc.sum_w += ww;
            acc.regime_w[reg] += ww;
            acc.sum_opp_dw += ww * (world.opp_dw as f64);
            if world.opp_dw <= legal_knock {
                acc.sum_opp_knock += ww;
            }

            let (wp0, pts0, uc0, gin0) = eval_plan_on_world(v, info, &cands[0], world, cfg, eq);
            let obj0 = plan_objective(wp0, pts0, cfg.match_equity);
            acc.sum_wp[0] += ww * wp0;
            acc.sum_pts[0] += ww * pts0;
            acc.sum_wp2[0] += (ww * wp0) * (ww * wp0);
            acc.regime_wp[0][reg] += ww * wp0;
            if uc0 { acc.sum_uc[0] += ww; }
            if gin0 { acc.sum_gin[0] += ww; }

            for i in 1..m {
                let (wp, pts, uc, gin) = eval_plan_on_world(v, info, &cands[i], world, cfg, eq);
                let obj = plan_objective(wp, pts, cfg.match_equity);
                let d = ww * (obj - obj0);
                acc.sum_wp[i] += ww * wp;
                acc.sum_pts[i] += ww * pts;
                acc.sum_wp2[i] += (ww * wp) * (ww * wp);
                acc.regime_wp[i][reg] += ww * wp;
                if uc { acc.sum_uc[i] += ww; }
                if gin { acc.sum_gin[i] += ww; }
                acc.diff_s1[i] += d;
                acc.diff_s2[i] += d * d;
            }
        }
        acc
    };

    if num_threads <= 1 {
        return run_chunk(n_worlds, base_seed);
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let base_per = n_worlds / num_threads;
        let rem = n_worlds % num_threads;

        let partials: Vec<BatchAccum> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(num_threads);
            for t in 0..num_threads {
                let cnt = base_per + if t < rem { 1 } else { 0 };
                let tseed = base_seed ^ ((t as u64).wrapping_mul(0x9e3779b97f4a7c15)).wrapping_add(1337);
                handles.push(s.spawn(move || run_chunk(cnt, tseed)));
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
        run_chunk(n_worlds, base_seed)
    }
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

    let belief_nets = resolve_belief_nets(cfg);
    let value_nets = resolve_value_nets(cfg);
    let neural_active = !belief_nets.is_empty() || !value_nets.is_empty();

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

    let info = PublicInfo::derive_with_nets(v, profile, &belief_nets);
    let mut total_worlds = 0usize;

    // Prepare ALL candidate plans ONCE using batched AMX ApexValueNet inference!
    // Reused directly in both Stage 1 neural-assisted pruning and Stage 2 deep evaluation (zero duplicate GEMMs!).
    let all_prepped = prepare_plans(v, &info, profile, &all_plans, &value_nets, &cfg.weights);

    // Under Oklahoma low-knock hands, let exact Oklahoma rollouts carry proportionally more weight
    // while retaining ApexValueNet's hand-shape & second-order ranking.
    let eff_value_blend =
        cfg.neural_value_blend * (0.45 + 0.55 * (v.knock_limit.min(10) as f64 / 10.0));

    let is_draw_phase = matches!(v.phase, Phase::Draw | Phase::First);
    let prepped: Vec<PlanPrepared> = if (!is_draw_phase && cfg.eval_all_candidates)
        || all_prepped.len() <= cfg.keep_top
        || (cfg.stage1_worlds == 0 && !is_draw_phase)
    {
        all_prepped
    } else {
        let s1_worlds = if cfg.stage1_worlds == 0 { 360 } else { cfg.stage1_worlds };
        let b1 = eval_batch(v, &info, &all_prepped, s1_worlds, seed, cfg);
        total_worlds += b1.n_worlds;

        let sw = b1.sum_w.max(1e-12);
        let mut s1_wp: Vec<f64> = (0..all_prepped.len()).map(|i| b1.sum_wp[i] / sw).collect();
        let mut s1_pts: Vec<f64> = (0..all_prepped.len()).map(|i| b1.sum_pts[i] / sw).collect();
        if cfg.use_neural && eff_value_blend > 0.0 {
            apply_relative_neural_fusion(&all_prepped, &mut s1_wp, &mut s1_pts, eff_value_blend);
        }

        let mut scored: Vec<(usize, f64)> = (0..all_prepped.len())
            .map(|i| (i, plan_objective(s1_wp[i], s1_pts[i], cfg.match_equity)))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut keep_idx: Vec<usize> = Vec::new();
        if is_draw_phase {
            keep_idx.push(0);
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
    );
    total_worlds += accum.n_worlds;

    for extra in 0..cfg.max_extra_batches {
        if m <= 1 || cfg.extra_batch_worlds == 0 {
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
        );
        total_worlds += more.n_worlds;
        accum.merge(&more);
    }

    let sw = accum.sum_w.max(1e-12);
    let n = accum.n_worlds.max(1) as f64;

    // Mean-centered, zero-bias ReBeL Neural Value Fusion across comparable non-knock candidates!
    // Because we anchor the neural mean to the exact rollout mean of the SAME non-knock candidates,
    // `ApexValueNet` contributes 100% of its relative hand-shape & second-order-belief ranking
    // with ZERO calibration offset against exact knock showdowns!
    let mut fused_wp: Vec<f64> = (0..m).map(|i| accum.sum_wp[i] / sw).collect();
    let mut fused_pts: Vec<f64> = (0..m).map(|i| accum.sum_pts[i] / sw).collect();
    if cfg.use_neural && eff_value_blend > 0.0 {
        apply_relative_neural_fusion(&prepped, &mut fused_wp, &mut fused_pts, eff_value_blend);
    }

    // Build per-regime payoff matrix for Regularized CFR+ (incorporating relative neural shift!)
    let mut payoff_mat = vec![[0.0f64; NUM_REGIMES]; m];
    for i in 0..m {
        let raw_overall = accum.sum_wp[i] / sw;
        let neural_delta = fused_wp[i] - raw_overall;
        for r in 0..NUM_REGIMES {
            if accum.regime_w[r] > 1e-6 {
                let rw = accum.regime_w[r];
                let reg_mean = accum.regime_wp[i][r] / rw;
                // Strong empirical-Bayes shrinkage prevents noisy small regimes from hijacking CFR+!
                let shrink = (rw / (rw + 60.0)).clamp(0.0, 1.0);
                payoff_mat[i][r] = (shrink * reg_mean + (1.0 - shrink) * raw_overall + neural_delta).clamp(0.0, 1.0);
            } else {
                payoff_mat[i][r] = fused_wp[i];
            }
        }
    }

    let mut cfr_rng = Rng::from_seed(seed ^ 0xCFA0_1234_5678_9ABCu64);
    // Only invoke CFR+ equilibrium mixing when sample size is large enough that regime estimates
    // are low-variance, AND only let it mix/override among moves within 0.25% win equity!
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
                        Some(accum.sum_uc[i] / sw)
                    } else {
                        None
                    },
                    gin_prob: accum.sum_gin[i] / sw,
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

    // Deduplicate by root_action (retaining the optimal Take follow-up & summing CFR prob!)
    let mut results: Vec<CandidateEval> = Vec::with_capacity(raw.len());
    for (_, c) in raw {
        if let Some(existing) = results.iter_mut().find(|r| r.action == c.action) {
            existing.cfr_prob += c.cfr_prob;
        } else {
            results.push(c);
        }
    }

    let (best_action, cfr_value, cfr_entropy) = if let Some(ref sol) = cfr_sol {
        // Safety guard: never let CFR+ pick an action more than 0.25% below the CRN-paired top move!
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
        opp_est_dw: accum.sum_opp_dw / sw,
        opp_knock_threat: accum.sum_opp_knock / sw,
        cfr_value,
        cfr_entropy,
        neural_active,
        endgame_active,
    }
}
