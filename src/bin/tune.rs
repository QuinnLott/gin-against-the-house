//! 18-Core Ablation & Evolutionary Policy Optimizer + Calibrator vs PLUS & Original House.

use std::thread;
use std::time::Instant;

use gin_house::belief::{sample_world, MatchOpponentProfile, OppArchetype, PublicInfo};
use gin_house::cards::{deadwood_mask, Rng};
use gin_house::eval::{apex_rollout_action, ApexWeights};
use gin_house::game::{FastState, GameState, Phase, ResultKind};
use gin_house::legacy_bot::{original_house_move, plus_policy_action};

fn play_hand_fast(
    deck: &[u8; 52],
    dealer: u8,
    w0: &ApexWeights,
    opp_w: Option<&ApexWeights>,
    opp_arch: OppArchetype,
    score: [i32; 2],
) -> (i32, u8, ResultKind) {
    let mut h0 = 0u64;
    let mut h1 = 0u64;
    for i in 0..10 {
        h0 |= 1u64 << deck[i];
        h1 |= 1u64 << deck[10 + i];
    }
    let up = deck[20];
    let mut st = FastState {
        hands: [h0, h1],
        pile_mask: 1u64 << up,
        pile_top: up,
        pile_len: 1,
        pile_prev: 0,
        pile: [0; 52],
        stock: [0; 32],
        stock_idx: 0,
        stock_len: 31,
        dealer,
        turn: 1 - dealer,
        phase: Phase::First,
        passes: 0,
        taken: -1,
        knock_limit: 10,
        target_score: 100,
        opp_taken_mask: [0, 0],
        opp_disc_mask: [0, 0],
        opp_decl_mask: [0, 0],
        turns_played: [0, 0],
        result: None,
    };
    st.pile[0] = up;
    st.stock[..31].copy_from_slice(&deck[21..52]);

    let mut guard = 0;
    while st.phase != Phase::Over && guard < 200 {
        guard += 1;
        let a = if st.turn == 0 {
            apex_rollout_action(&st, score[0], score[1], OppArchetype::BalancedExpert, w0)
        } else if let Some(w1) = opp_w {
            apex_rollout_action(&st, score[1], score[0], opp_arch, w1)
        } else {
            plus_policy_action(&st)
        };
        st.apply(a);
    }
    let r = st.result.unwrap();
    if r.kind == ResultKind::Void {
        (0, 0, ResultKind::Void)
    } else if r.winner == 0 {
        (r.points, 0, r.kind)
    } else {
        (-r.points, 1, r.kind)
    }
}

fn eval_vs_plus_matches(w: &ApexWeights, matches: usize, seed: u64) -> (f64, f64, usize, usize, usize, usize) {
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let partials: Vec<(usize, usize, i64, usize, usize, usize, usize, usize)> = thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..n_threads {
            let start = t * matches / n_threads;
            let end = (t + 1) * matches / n_threads;
            let w = *w;
            handles.push(s.spawn(move || {
                let mut rng = Rng::from_seed(seed ^ ((t as u64).wrapping_mul(0x9e3779b97f4a7c15)));
                let mut deck = [0u8; 52];
                for i in 0..52 {
                    deck[i] = i as u8;
                }
                let (mut mw, mut ml, mut pts, mut hands, mut g0, mut g1, mut u0, mut u1) =
                    (0, 0, 0i64, 0, 0, 0, 0, 0);
                for m in start..end {
                    let mut sc = [0i32; 2];
                    let mut dealer = (m % 2) as u8;
                    while sc[0] < 100 && sc[1] < 100 {
                        rng.shuffle(&mut deck);
                        let (p, win, kind) = play_hand_fast(&deck, dealer, &w, None, OppArchetype::BalancedExpert, sc);
                        hands += 1;
                        if kind != ResultKind::Void {
                            pts += p as i64;
                            sc[win as usize] += p.abs();
                            dealer = win;
                            if win == 0 {
                                if kind == ResultKind::Gin { g0 += 1; }
                                if kind == ResultKind::Undercut { u0 += 1; }
                            } else {
                                if kind == ResultKind::Gin { g1 += 1; }
                                if kind == ResultKind::Undercut { u1 += 1; }
                            }
                        }
                    }
                    if sc[0] >= 100 { mw += 1; } else { ml += 1; }
                }
                (mw, ml, pts, hands, g0, g1, u0, u1)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let (mut mw, mut ml, mut pts, mut hands, mut g0, mut g1, mut u0, mut u1) = (0, 0, 0i64, 0, 0, 0, 0, 0);
    for p in partials {
        mw += p.0; ml += p.1; pts += p.2; hands += p.3; g0 += p.4; g1 += p.5; u0 += p.6; u1 += p.7;
    }
    (100.0 * mw as f64 / (mw + ml) as f64, pts as f64 / hands as f64, g0, g1, u0, u1)
}

fn eval_dup_score(cand: &ApexWeights, champ: &ApexWeights, pairs: usize, seed: u64) -> f64 {
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let total: i64 = thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..n_threads {
            let start = t * pairs / n_threads;
            let end = (t + 1) * pairs / n_threads;
            let cand = *cand;
            let champ = *champ;
            handles.push(s.spawn(move || {
                let mut rng = Rng::from_seed(seed ^ ((t as u64).wrapping_mul(0x9e3779b97f4a7c15)));
                let mut deck = [0u8; 52];
                for i in 0..52 {
                    deck[i] = i as u8;
                }
                let mut sum = 0i64;
                for idx in start..end {
                    rng.shuffle(&mut deck);
                    let mut sw = deck;
                    for k in 0..10 { sw.swap(k, 10 + k); }
                    let s0 = ((idx * 19) % 92) as i32;
                    let s1 = ((idx * 37) % 92) as i32;
                    // 50% PLUS, 50% champ + archetypes
                    let (p1, _, _) = play_hand_fast(&deck, 1, &cand, None, OppArchetype::BalancedExpert, [s0, s1]);
                    let (p2, _, _) = play_hand_fast(&sw, 0, &cand, None, OppArchetype::BalancedExpert, [s1, s0]);
                    let (p3, _, _) = play_hand_fast(&deck, 1, &cand, Some(&champ), OppArchetype::BalancedExpert, [s0, s1]);
                    let (p4, _, _) = play_hand_fast(&sw, 0, &cand, Some(&champ), OppArchetype::BalancedExpert, [s1, s0]);
                    let (p5, _, _) = play_hand_fast(&deck, 1, &cand, Some(&champ), OppArchetype::AggressiveKnocker, [s0, s1]);
                    let (p6, _, _) = play_hand_fast(&sw, 0, &cand, Some(&champ), OppArchetype::AggressiveKnocker, [s1, s0]);
                    sum += (p1 + p2 + p3 + p4 + p5 + p6) as i64;
                }
                sum
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    });
    total as f64 / (pairs * 6) as f64
}

fn check_calibration_vs_original_house() {
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let hands_total = 180usize;
    let partials: Vec<([f64; 24], [f64; 24], [f64; 24], [f64; 24], [usize; 24])> = thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..n_threads {
            let cnt = hands_total / n_threads;
            handles.push(s.spawn(move || {
                let mut rng = Rng::from_seed(999111 ^ (t as u64 * 65537));
                let profile = MatchOpponentProfile::default();
                let w = ApexWeights::default();
                let (mut tdw, mut edw, mut t10, mut e10, mut c) = ([0.0; 24], [0.0; 24], [0.0; 24], [0.0; 24], [0usize; 24]);
                for _ in 0..cnt {
                    let mut g = GameState::deal_random(&mut rng, 0);
                    let mut guard = 0;
                    while g.phase != Phase::Over && guard < 150 {
                        guard += 1;
                        let p = g.turn;
                        let v = g.view(p, [0, 0]);
                        if g.phase == Phase::Disc && p == 0 {
                            let stg = 31usize.saturating_sub(v.stock_count).min(23);
                            let actual_opp_dw = deadwood_mask(g.hands[1]);
                            let info = PublicInfo::derive(&v, &profile);
                            let (mut ws, mut ds, mut l10) = (0.0, 0.0, 0.0);
                            for _ in 0..60 {
                                let world = sample_world(&info, &mut rng);
                                ws += world.weight;
                                ds += world.weight * world.opp_dw as f64;
                                if world.opp_dw <= 10 { l10 += world.weight; }
                            }
                            tdw[stg] += actual_opp_dw as f64;
                            edw[stg] += ds / ws;
                            if actual_opp_dw <= 10 { t10[stg] += 1.0; }
                            e10[stg] += l10 / ws;
                            c[stg] += 1;
                        }
                        let act = if p == 0 {
                            let st = FastState::from_view_and_world(&v, 0, &[]);
                            apex_rollout_action(&st, 0, 0, OppArchetype::BalancedExpert, &w)
                        } else {
                            original_house_move(&v, &mut rng)
                        };
                        g.act(act).unwrap();
                    }
                }
                (tdw, edw, t10, e10, c)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let (mut tdw, mut edw, mut t10, mut e10, mut c) = ([0.0; 24], [0.0; 24], [0.0; 24], [0.0; 24], [0usize; 24]);
    for p in partials {
        for i in 0..24 {
            tdw[i] += p.0[i]; edw[i] += p.1[i]; t10[i] += p.2[i]; e10[i] += p.3[i]; c[i] += p.4[i];
        }
    }
    println!("\n=== Posterior Belief Calibration vs ORIGINAL HOUSE (makeBot) ===");
    println!("Stage | Samples | True DW |  Est DW | True P(<=10) | Est P(<=10)");
    for stg in [2, 4, 6, 8, 10, 12, 14, 16, 18] {
        if c[stg] >= 5 {
            let n = c[stg] as f64;
            println!(
                "  {:2}  |   {:4}  |  {:5.1}  |  {:5.1}  |    {:5.1}%    |   {:5.1}%",
                stg, c[stg], tdw[stg] / n, edw[stg] / n, 100.0 * t10[stg] / n, 100.0 * e10[stg] / n
            );
        }
    }
}

fn main() {
    let t0 = Instant::now();
    let mut best = ApexWeights::default();

    let (wr, pts, g0, g1, u0, u1) = eval_vs_plus_matches(&best, 4000, 1);
    println!("Start ApexPolicy vs PLUS (4000 matches): {:.2}% WR | {:+.3} pts/h | Gins {}:{} | UC {}:{}", wr, pts, g0, g1, u0, u1);

    // Coordinate sweep over each parameter one-by-one with HUGE sample size (12,000 duplicate hands per test!)
    let mut rng = Rng::from_seed(777);
    for pass in 0..3 {
        let scale = if pass == 0 { 0.35 } else if pass == 1 { 0.18 } else { 0.09 };
        println!("\n--- Coordinate Optimization Pass {} (step {:.0}%) ---", pass + 1, scale * 100.0);
        for dim in 0..24 {
            let seed = 50000 + pass * 1000 + dim as u64 * 37;
            let base_s = eval_dup_score(&best, &best, 2400, seed);
            for dir in [-1.0f64, 1.0f64] {
                let mut cand = best;
                let adj = |v: f64, lo: f64, hi: f64| (v + dir * scale * v.abs().max(0.5)).clamp(lo, hi);
                match dim {
                    0 => cand.meld_card_bonus = adj(cand.meld_card_bonus, 1.0, 12.0),
                    1 => cand.pair_out = adj(cand.pair_out, 0.5, 6.0),
                    2 => cand.adj_out = adj(cand.adj_out, 0.5, 6.0),
                    3 => cand.gap_out = adj(cand.gap_out, 0.2, 5.0),
                    4 => cand.triangle_bonus = adj(cand.triangle_bonus, 0.0, 3.5),
                    5 => cand.meld_gap_out = adj(cand.meld_gap_out, 0.0, 5.0),
                    6 => cand.extend_out = adj(cand.extend_out, 0.0, 3.0),
                    7 => cand.out_fade = adj(cand.out_fade, 0.005, 0.08),
                    8 => cand.dw_late_boost = adj(cand.dw_late_boost, 0.0, 0.08),
                    9 => cand.knock_ballast = adj(cand.knock_ballast, 0.0, 3.5),
                    10 => cand.high_isolated_pen = adj(cand.high_isolated_pen, 0.0, 3.0),
                    11 => cand.center_bonus = adj(cand.center_bonus, 0.0, 2.0),
                    12 => cand.def_start_stage = adj(cand.def_start_stage, 0.0, 18.0),
                    13 => cand.def_base = adj(cand.def_base, 0.0, 3.0),
                    14 => cand.def_stage_slope = adj(cand.def_stage_slope, 0.0, 0.6),
                    15 => cand.def_known_adj = adj(cand.def_known_adj, 0.5, 10.0),
                    16 => cand.def_dead_bonus = adj(cand.def_dead_bonus, 0.0, 4.0),
                    17 => cand.def_opp_disc_safe = adj(cand.def_opp_disc_safe, 0.05, 0.95),
                    18 => cand.def_low_late = adj(cand.def_low_late, 0.0, 4.0),
                    19 => cand.take_reveal_cost = adj(cand.take_reveal_cost, 0.0, 5.0),
                    20 => cand.take_nonmeld_bar = adj(cand.take_nonmeld_bar, 1.5, 16.0),
                    21 => cand.knock_hold_stage = adj(cand.knock_hold_stage, 4.0, 14.0),
                    22 => cand.knock_slope = adj(cand.knock_slope, 0.5, 12.0),
                    23 => cand.knock_opp_take_tighten = adj(cand.knock_opp_take_tighten, 0.0, 4.0),
                    _ => {}
                }
                let s = eval_dup_score(&cand, &best, 2400, seed);
                if s > base_s + 0.08 {
                    let s2 = eval_dup_score(&cand, &best, 5000, seed + 888888);
                    let b2 = eval_dup_score(&best, &best, 5000, seed + 888888);
                    if s2 > b2 + 0.05 {
                        best = cand;
                        println!("  dim {:2} dir {:+.0}: gain {:+.3} pts/h (confirmed on 30k hands)", dim, dir, s2 - b2);
                        break;
                    }
                }
            }
        }
        let _ = rng.next_u64();
    }

    let (wr, pts, g0, g1, u0, u1) = eval_vs_plus_matches(&best, 6000, 999);
    println!(
        "\nFinal ApexPolicy vs PLUS (6000 matches, {:.1}s): {:.2}% WR | {:+.3} pts/h | Gins {}:{} | UC {}:{}",
        t0.elapsed().as_secs_f64(), wr, pts, g0, g1, u0, u1
    );
    println!("{:#?}", best);

    check_calibration_vs_original_house();
}
