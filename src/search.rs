//! Multi-threaded 18-core Bayesian PIMC + Joint 2-Ply (Take -> Optimal Disc/Knock)
//! + Exact Knock Showdown + Sequential Halving Apex Gin Rummy Solver.

use std::thread;
use std::time::Instant;

use crate::belief::{sample_world, MatchOpponentProfile, OppArchetype, PublicInfo, World};
use crate::cards::{analyze_mask, deadwood_mask, Rng};
use crate::eval::{apex_rollout_action, apex_rollout_action_with_belief, ApexWeights, MatchEquity};
use crate::game::{settle_knock_fast, Action, FastState, Phase, PlayerView, ResultKind};

#[derive(Clone, Copy, Debug)]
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
    /// Continuation skill-edge correction (in match-win-prob units) when continuing vs a non-Gin knock,
    /// compensating for Terminal-vs-Rollout asymmetry (our actual future Search turns outperform fast rollouts!).
    pub continue_edge: f64,
    pub weights: ApexWeights,
}

impl SearchConfig {
    /// Full-strength localhost Grandmaster config (~120–320ms on 18 cores, up to 54,000 posterior worlds!).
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
            weights: ApexWeights::default(),
        }
    }

    /// Coach analysis config: evaluates every legal move accurately on 1 thread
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
            weights: ApexWeights::default(),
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
}

/// Internal candidate: either a 1-ply action or a joint 2-ply (Take -> Disc/Knock) branch!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Plan {
    root_action: Action,
    followup: Option<Action>,
}

struct PlanPrepared {
    plan: Plan,
    /// Pre-analyzed knocker hand for exact deterministic showdown when root or followup knocks!
    knock_info: Option<(u8, Vec<crate::cards::Meld>)>,
}

fn build_plans(v: &PlayerView) -> Vec<Plan> {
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
            // Joint 2-ply expansion of `Take`: we already know `top` deterministically!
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
                    });
                } else {
                    if dw <= 10 {
                        plans.push(Plan {
                            root_action: Action::Take,
                            followup: Some(Action::Disc { c, knock: true }),
                        });
                    }
                    // Keep all reasonable discards after Take (within +14 dw of minimum)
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
                } else {
                    if dw <= 10 {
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

fn prepare_plans(v: &PlayerView, plans: &[Plan]) -> Vec<PlanPrepared> {
    plans
        .iter()
        .map(|&plan| {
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
            PlanPrepared { plan, knock_info }
        })
        .collect()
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
    // Exact deterministic showdown for ANY immediate knock or (Take -> Knock)!
    if let Some((k_dw, ref k_melds)) = cand.knock_info {
        let signed_pts = settle_knock_fast(k_dw, k_melds, world.opp_mask);
        let wp = eq.signed_points_equity(v.score[0], v.score[1], v.dealer, v.me, signed_pts);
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
            // Inject exact Bayesian root card-danger into our first 4 rollout plies!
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
    let mut wp = eq.outcome_equity(v.score[0], v.score[1], v.dealer, me, &res);
    // Terminal-vs-Rollout continuation skill-edge adjustment:
    // Because our real future Search turns outperform the fast rollout policy on remaining turns,
    // continuing a hand carries a small real equity edge proportional to remaining stock!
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
        }
    }

    fn merge(&mut self, other: &BatchAccum) {
        self.n_worlds += other.n_worlds;
        self.sum_w += other.sum_w;
        self.sum_opp_dw += other.sum_opp_dw;
        self.sum_opp_knock += other.sum_opp_knock;
        for i in 0..self.sum_wp.len() {
            self.sum_wp[i] += other.sum_wp[i];
            self.sum_pts[i] += other.sum_pts[i];
            self.sum_uc[i] += other.sum_uc[i];
            self.sum_gin[i] += other.sum_gin[i];
            self.diff_s1[i] += other.diff_s1[i];
            self.diff_s2[i] += other.diff_s2[i];
            self.sum_wp2[i] += other.sum_wp2[i];
        }
    }
}

#[inline]
fn plan_objective(wp: f64, pts: f64, match_equity: bool) -> f64 {
    if match_equity {
        // Primary: exact Match Win Probability; tiny tie-breaker on expected points when saturated!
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
    let num_threads = if cfg.threads == 0 {
        thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
    } else {
        cfg.threads
    }
    .min(n_worlds.max(1));

    let run_chunk = |count: usize, seed: u64| -> BatchAccum {
        let mut rng = Rng::from_seed(seed);
        let mut acc = BatchAccum::new(m);
        let unseen_n = info.unseen.len();
        for w_idx in 0..count {
            let mut world = sample_world(info, &mut rng);

            // Top-of-stock cyclic stratification in Draw/First phases slashes stock variance!
            if matches!(v.phase, Phase::Draw | Phase::First) && world.stock_len > 1 && unseen_n > 0 {
                let target_idx = w_idx % (world.stock_len as usize);
                world.stock.swap(0, target_idx);
            }

            let ww = world.weight;
            acc.n_worlds += 1;
            acc.sum_w += ww;
            acc.sum_opp_dw += ww * (world.opp_dw as f64);
            if world.opp_dw <= 10 {
                acc.sum_opp_knock += ww;
            }

            let (wp0, pts0, uc0, gin0) = eval_plan_on_world(v, info, &cands[0], &world, cfg, eq);
            let obj0 = plan_objective(wp0, pts0, cfg.match_equity);
            acc.sum_wp[0] += ww * wp0;
            acc.sum_pts[0] += ww * pts0;
            acc.sum_wp2[0] += (ww * wp0) * (ww * wp0);
            if uc0 {
                acc.sum_uc[0] += ww;
            }
            if gin0 {
                acc.sum_gin[0] += ww;
            }

            for i in 1..m {
                let (wp, pts, uc, gin) = eval_plan_on_world(v, info, &cands[i], &world, cfg, eq);
                let obj = plan_objective(wp, pts, cfg.match_equity);
                let d = ww * (obj - obj0);
                acc.sum_wp[i] += ww * wp;
                acc.sum_pts[i] += ww * pts;
                acc.sum_wp2[i] += (ww * wp) * (ww * wp);
                if uc {
                    acc.sum_uc[i] += ww;
                }
                if gin {
                    acc.sum_gin[i] += ww;
                }
                acc.diff_s1[i] += d;
                acc.diff_s2[i] += d * d;
            }
        }
        acc
    };

    if num_threads <= 1 {
        return run_chunk(n_worlds, base_seed);
    }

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

/// Main entry point: runs the full multi-threaded Joint 2-Ply Bayesian Apex Solver on `v`.
pub fn search_best_move(
    v: &PlayerView,
    profile: &MatchOpponentProfile,
    cfg: &SearchConfig,
    seed: u64,
) -> SearchResult {
    let t0 = Instant::now();
    let all_plans = build_plans(v);
    if all_plans.is_empty() {
        return SearchResult {
            best_action: Action::Pass,
            candidates: vec![],
            total_worlds: 0,
            elapsed_ms: 0,
            opp_est_dw: 0.0,
            opp_knock_threat: 0.0,
        };
    }

    // Immediate trivial forced move (unless Coach wants full EV)
    if all_plans.len() == 1 && !cfg.eval_all_candidates {
        return SearchResult {
            best_action: all_plans[0].root_action,
            candidates: vec![CandidateEval {
                action: all_plans[0].root_action,
                win_prob: MatchEquity::global().win_prob(v.score[0], v.score[1], v.dealer == v.me),
                expected_pts: 0.0,
                se_win_prob: 0.0,
                undercut_prob: None,
                gin_prob: 0.0,
                worlds: 0,
            }],
            total_worlds: 0,
            elapsed_ms: 0,
            opp_est_dw: 0.0,
            opp_knock_threat: 0.0,
        };
    }

    // Instant Gin shortcut when playing (BOTH direct Gin in Disc AND instant (Take -> Gin) in Draw/First!)
    if !cfg.eval_all_candidates {
        for &p in &all_plans {
            match (p.root_action, p.followup) {
                (Action::Disc { c, knock: true }, None)
                    if deadwood_mask(v.hand_mask ^ (1u64 << c)) == 0 =>
                {
                    return SearchResult {
                        best_action: p.root_action,
                        candidates: vec![CandidateEval {
                            action: p.root_action,
                            win_prob: 0.99,
                            expected_pts: 45.0,
                            se_win_prob: 0.0,
                            undercut_prob: Some(0.0),
                            gin_prob: 1.0,
                            worlds: 0,
                        }],
                        total_worlds: 0,
                        elapsed_ms: t0.elapsed().as_millis() as u64,
                        opp_est_dw: 0.0,
                        opp_knock_threat: 0.0,
                    };
                }
                (Action::Take, Some(Action::Disc { c, knock: true }))
                    if deadwood_mask((v.hand_mask | (1u64 << v.top_pile())) ^ (1u64 << c)) == 0 =>
                {
                    return SearchResult {
                        best_action: Action::Take,
                        candidates: vec![CandidateEval {
                            action: Action::Take,
                            win_prob: 0.99,
                            expected_pts: 45.0,
                            se_win_prob: 0.0,
                            undercut_prob: Some(0.0),
                            gin_prob: 1.0,
                            worlds: 0,
                        }],
                        total_worlds: 0,
                        elapsed_ms: t0.elapsed().as_millis() as u64,
                        opp_est_dw: 0.0,
                        opp_knock_threat: 0.0,
                    };
                }
                _ => {}
            }
        }
    }

    let info = PublicInfo::derive(v, profile);
    let mut total_worlds = 0usize;

    // Stage 1: Screen all plans (for Draw/First, ALSO screen even in coach mode to select best Take follow-up cleanly!)
    let is_draw_phase = matches!(v.phase, Phase::Draw | Phase::First);
    let surviving_plans: Vec<Plan> = if (!is_draw_phase && cfg.eval_all_candidates)
        || all_plans.len() <= cfg.keep_top
        || (cfg.stage1_worlds == 0 && !is_draw_phase)
    {
        all_plans.clone()
    } else {
        let s1_worlds = if cfg.stage1_worlds == 0 { 360 } else { cfg.stage1_worlds };
        let prepped = prepare_plans(v, &all_plans);
        let b1 = eval_batch(v, &info, &prepped, s1_worlds, seed, cfg);
        total_worlds += b1.n_worlds;

        let mut scored: Vec<(usize, f64)> = (0..all_plans.len())
            .map(|i| {
                let sw = b1.sum_w.max(1e-12);
                let obj = plan_objective(b1.sum_wp[i] / sw, b1.sum_pts[i] / sw, cfg.match_equity);
                (i, obj)
            })
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut keep_idx: Vec<usize> = Vec::new();
        if is_draw_phase {
            // Always keep Stock/Pass (index 0 in all_plans!) AND top 2 Take follow-up plans!
            keep_idx.push(0);
            let mut take_kept = 0;
            for &(i, _) in &scored {
                if all_plans[i].root_action == Action::Take && take_kept < 2 {
                    keep_idx.push(i);
                    take_kept += 1;
                }
            }
            // Put the Stage-1 overall frontrunner first as CRN anchor!
            let frontrunner = scored[0].0;
            if let Some(pos) = keep_idx.iter().position(|&x| x == frontrunner) {
                keep_idx.swap(0, pos);
            }
        } else {
            keep_idx.extend(scored.iter().take(cfg.keep_top).map(|&(i, _)| i));
            // Always retain best knock & best non-knock so knock-vs-hold is rigorously verified in Stage 2!
            if let Some(&(best_k, _)) = scored
                .iter()
                .find(|&&(i, _)| matches!(all_plans[i].root_action, Action::Disc { knock: true, .. }))
            {
                if !keep_idx.contains(&best_k) {
                    keep_idx.push(best_k);
                }
            }
            if let Some(&(best_nk, _)) = scored
                .iter()
                .find(|&&(i, _)| matches!(all_plans[i].root_action, Action::Disc { knock: false, .. }))
            {
                if !keep_idx.contains(&best_nk) {
                    keep_idx.push(best_nk);
                }
            }
        }
        keep_idx.into_iter().map(|i| all_plans[i]).collect()
    };

    // Stage 2 + Adaptive Deepening on fresh independent worlds (ZERO winner's curse bias!)
    let prepped = prepare_plans(v, &surviving_plans);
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
            // Only care if two candidates with DIFFERENT root_action are close!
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

    // Collapse plans by `root_action`, keeping the highest-EV follow-up per root action!
    let mut raw: Vec<CandidateEval> = (0..m)
        .map(|i| {
            let wp = accum.sum_wp[i] / sw;
            let pts = accum.sum_pts[i] / sw;
            let var_wp = (accum.sum_wp2[i] - accum.sum_wp[i] * accum.sum_wp[i] / n).max(0.0);
            let se_wp = var_wp.sqrt() / sw;
            let is_knock = prepped[i].knock_info.is_some();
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
                worlds: accum.n_worlds,
            }
        })
        .collect();

    raw.sort_by(|a, b| {
        let ka = plan_objective(a.win_prob, a.expected_pts, cfg.match_equity);
        let kb = plan_objective(b.win_prob, b.expected_pts, cfg.match_equity);
        kb.partial_cmp(&ka).unwrap_or(std::cmp::Ordering::Equal)
    });

    // Deduplicate by root_action (retaining the optimal Take follow-up!)
    let mut results: Vec<CandidateEval> = Vec::with_capacity(raw.len());
    for c in raw {
        if !results.iter().any(|r| r.action == c.action) {
            results.push(c);
        }
    }

    let best_action = results[0].action;
    SearchResult {
        best_action,
        candidates: results,
        total_worlds,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        opp_est_dw: accum.sum_opp_dw / sw,
        opp_knock_threat: accum.sum_opp_knock / sw,
    }
}
