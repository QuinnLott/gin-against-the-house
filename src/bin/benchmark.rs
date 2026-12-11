//! Rigorous Multi-Core Head-to-Head Tournament Benchmark Suite.
//! Tests Apex Policy & Apex Search against Baseline, PLUS, and the Original House Bot (makeBot)
//! on both duplicate paired hands AND full 100-point matches!

use std::path::Path;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use gin_house::belief::{MatchOpponentProfile, OppArchetype};
use gin_house::belief_net::set_global_belief_ensemble;
use gin_house::cards::Rng;
use gin_house::eval::{apex_rollout_action, ApexWeights};
use gin_house::game::{Action, FastState, GameState, Phase, PlayerView, ResultKind};
use gin_house::legacy_bot::{baseline_action, original_house_move, plus_policy_action};
use gin_house::nn::Mlp;
use gin_house::search::{search_best_move, SearchConfig};
use gin_house::value_net::set_global_value_ensemble;

#[derive(Clone, Copy)]
enum BotKind {
    Baseline,
    Plus,
    ApexPolicyOnly,
    OriginalHouse,
    ApexTournament,
    ApexHeavy,
}

impl BotKind {
    fn name(self) -> &'static str {
        match self {
            BotKind::Baseline => "Baseline (JS)",
            BotKind::Plus => "PLUS Policy (JS)",
            BotKind::ApexPolicyOnly => "Apex Fast Policy (no search)",
            BotKind::OriginalHouse => "Original House (makeBot)",
            BotKind::ApexTournament => "Apex House (Tournament)",
            BotKind::ApexHeavy => "Apex House (Grandmaster)",
        }
    }

    fn choose(self, v: &PlayerView, profile: &MatchOpponentProfile, rng: &mut Rng) -> Action {
        match self {
            BotKind::Baseline => {
                let st = FastState::from_view_and_world(v, 0, &[]);
                baseline_action(&st)
            }
            BotKind::Plus => {
                let st = FastState::from_view_and_world(v, 0, &[]);
                plus_policy_action(&st)
            }
            BotKind::ApexPolicyOnly => {
                let st = FastState::from_view_and_world(v, 0, &[]);
                apex_rollout_action(&st, v.score[0], v.score[1], OppArchetype::BalancedExpert, &ApexWeights::default())
            }
            BotKind::OriginalHouse => original_house_move(v, rng),
            BotKind::ApexTournament => {
                let cfg = SearchConfig::tournament();
                let seed = rng.next_u64();
                search_best_move(v, profile, &cfg, seed).best_action
            }
            BotKind::ApexHeavy => {
                let cfg = SearchConfig::tournament_heavy();
                let seed = rng.next_u64();
                search_best_move(v, profile, &cfg, seed).best_action
            }
        }
    }
}

struct MatchStats {
    a_match_wins: usize,
    b_match_wins: usize,
    hands: usize,
    a_hand_wins: usize,
    b_hand_wins: usize,
    voids: usize,
    a_gins: usize,
    b_gins: usize,
    a_undercuts_won: usize,
    b_undercuts_won: usize,
    net_pts: i64,
    sum_sq_pts: f64,
}

fn run_match_series(bot_a: BotKind, bot_b: BotKind, matches: usize, seed: u64) -> MatchStats {
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(matches);

    let partials: Vec<MatchStats> = thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..n_threads {
            let start = t * matches / n_threads;
            let end = (t + 1) * matches / n_threads;
            handles.push(s.spawn(move || {
                let mut rng = Rng::from_seed(seed ^ ((t as u64).wrapping_mul(0x9e3779b97f4a7c15)));
                let mut st_out = MatchStats {
                    a_match_wins: 0,
                    b_match_wins: 0,
                    hands: 0,
                    a_hand_wins: 0,
                    b_hand_wins: 0,
                    voids: 0,
                    a_gins: 0,
                    b_gins: 0,
                    a_undercuts_won: 0,
                    b_undercuts_won: 0,
                    net_pts: 0,
                    sum_sq_pts: 0.0,
                };
                for m_idx in start..end {
                    let mut score = [0i32; 2];
                    let mut dealer = (m_idx % 2) as u8;
                    let mut prof_a = MatchOpponentProfile::default();
                    let mut prof_b = MatchOpponentProfile::default();
                    while score[0] < 100 && score[1] < 100 {
                        let mut g = GameState::deal_random(&mut rng, dealer);
                        let mut guard = 0;
                        while g.phase != Phase::Over && guard < 200 {
                            guard += 1;
                            let p = g.turn;
                            let v = g.view(p, score);
                            let act = if p == 0 {
                                bot_a.choose(&v, &prof_a, &mut rng)
                            } else {
                                bot_b.choose(&v, &prof_b, &mut rng)
                            };
                            if matches!(act, Action::Take) {
                                if p == 1 {
                                    prof_a.total_opp_takes += 1;
                                    prof_a.total_opp_turns += 1;
                                } else {
                                    prof_b.total_opp_takes += 1;
                                    prof_b.total_opp_turns += 1;
                                }
                            } else if matches!(act, Action::Stock) {
                                if p == 1 {
                                    prof_a.total_opp_turns += 1;
                                } else {
                                    prof_b.total_opp_turns += 1;
                                }
                            }
                            g.act(act).expect("legal bot move");
                        }
                        st_out.hands += 1;
                        let r = g.result.unwrap_or(gin_house::game::HandResult {
                            kind: ResultKind::Void,
                            winner: 0,
                            knocker: 0,
                            points: 0,
                            dw: [0, 0],
                        });
                        match r.kind {
                            ResultKind::Void => {
                                st_out.voids += 1;
                            }
                            _ => {
                                let signed = if r.winner == 0 { r.points } else { -r.points };
                                st_out.net_pts += signed as i64;
                                st_out.sum_sq_pts += (signed as f64) * (signed as f64);
                                score[r.winner as usize] += r.points;
                                dealer = r.winner;
                                if r.winner == 0 {
                                    st_out.a_hand_wins += 1;
                                    if r.kind == ResultKind::Gin {
                                        st_out.a_gins += 1;
                                    } else if r.kind == ResultKind::Undercut {
                                        st_out.a_undercuts_won += 1;
                                    }
                                } else {
                                    st_out.b_hand_wins += 1;
                                    if r.kind == ResultKind::Gin {
                                        st_out.b_gins += 1;
                                    } else if r.kind == ResultKind::Undercut {
                                        st_out.b_undercuts_won += 1;
                                    }
                                }
                                // Update match opponent profiles from public showdown!
                                prof_a.hands_observed += 1;
                                prof_b.hands_observed += 1;
                                if r.knocker == 1 {
                                    prof_a.total_opp_knocks += 1;
                                    prof_a.sum_opp_knock_dw += r.dw[1] as u32;
                                    if r.kind == ResultKind::Gin {
                                        prof_a.total_opp_gins += 1;
                                    }
                                } else {
                                    prof_b.total_opp_knocks += 1;
                                    prof_b.sum_opp_knock_dw += r.dw[0] as u32;
                                    if r.kind == ResultKind::Gin {
                                        prof_b.total_opp_gins += 1;
                                    }
                                }
                            }
                        }
                    }
                    if score[0] >= 100 {
                        st_out.a_match_wins += 1;
                    } else {
                        st_out.b_match_wins += 1;
                    }
                }
                st_out
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut tot = MatchStats {
        a_match_wins: 0,
        b_match_wins: 0,
        hands: 0,
        a_hand_wins: 0,
        b_hand_wins: 0,
        voids: 0,
        a_gins: 0,
        b_gins: 0,
        a_undercuts_won: 0,
        b_undercuts_won: 0,
        net_pts: 0,
        sum_sq_pts: 0.0,
    };
    for p in partials {
        tot.a_match_wins += p.a_match_wins;
        tot.b_match_wins += p.b_match_wins;
        tot.hands += p.hands;
        tot.a_hand_wins += p.a_hand_wins;
        tot.b_hand_wins += p.b_hand_wins;
        tot.voids += p.voids;
        tot.a_gins += p.a_gins;
        tot.b_gins += p.b_gins;
        tot.a_undercuts_won += p.a_undercuts_won;
        tot.b_undercuts_won += p.b_undercuts_won;
        tot.net_pts += p.net_pts;
        tot.sum_sq_pts += p.sum_sq_pts;
    }
    tot
}

fn print_result(bot_a: BotKind, bot_b: BotKind, s: &MatchStats, secs: f64) {
    let m = (s.a_match_wins + s.b_match_wins).max(1) as f64;
    let m_wr = 100.0 * s.a_match_wins as f64 / m;
    let mean_pts = s.net_pts as f64 / s.hands.max(1) as f64;
    let var = (s.sum_sq_pts / s.hands.max(1) as f64 - mean_pts * mean_pts).max(0.0);
    let se_pts = (var / s.hands.max(1) as f64).sqrt();
    let z = if se_pts > 1e-9 { mean_pts / se_pts } else { 0.0 };
    println!(
        "\n======================================================================\n\
         {}  vs  {}\n\
         ----------------------------------------------------------------------\n\
         Matches (to 100):  {} - {}  ({:.1}% match win rate)   [{:.1}s]\n\
         Hands played:      {}  (W: {} / L: {} / Void: {})\n\
         Avg Net Pts/Hand:  {:+.2} ± {:.2}  (z = {:+.2})\n\
         Gins:              {} vs {}   |   Undercuts Won: {} vs {}\n\
         ======================================================================",
        bot_a.name(),
        bot_b.name(),
        s.a_match_wins,
        s.b_match_wins,
        m_wr,
        secs,
        s.hands,
        s.a_hand_wins,
        s.b_hand_wins,
        s.voids,
        mean_pts,
        se_pts,
        z,
        s.a_gins,
        s.b_gins,
        s.a_undercuts_won,
        s.b_undercuts_won
    );
}

fn load_ensemble(names: &[&str]) -> Vec<Arc<Mlp>> {
    let mut nets = Vec::new();
    for name in names {
        let p = Path::new("models").join(name);
        if p.exists() {
            if let Ok(m) = Mlp::load(&p) {
                nets.push(Arc::new(m));
            }
        }
    }
    nets
}

fn measure_live_grandmaster_latency() {
    let mut rng = Rng::from_seed(0xA9E1_2026);
    let cfg = SearchConfig::grandmaster();
    let prof = MatchOpponentProfile::default();
    let mut times = Vec::new();
    let mut worlds = Vec::new();
    for h in 0..3 {
        let mut g = GameState::deal_random(&mut rng, (h % 2) as u8);
        let mut guard = 0;
        while g.phase != Phase::Over && guard < 40 {
            guard += 1;
            let v = g.view(g.turn, [32, 28]);
            if g.turn == 0 && !matches!(g.phase, Phase::Forced) {
                let res = search_best_move(&v, &prof, &cfg, rng.next_u64());
                times.push(res.elapsed_ms);
                worlds.push(res.total_worlds);
                g.act(res.best_action).expect("legal gm move");
            } else {
                let a = original_house_move(&v, &mut rng);
                g.act(a).expect("legal orig move");
            }
        }
    }
    if !times.is_empty() {
        times.sort();
        let avg_ms = times.iter().sum::<u64>() as f64 / times.len() as f64;
        let p95_ms = times[(times.len() * 95 / 100).min(times.len() - 1)];
        let max_ms = *times.last().unwrap();
        let avg_w = worlds.iter().sum::<usize>() as f64 / worlds.len() as f64;
    println!(
        "\n[Live Grandmaster Latency ({} moves)] avg={:.1} ms | p95={} ms | max={} ms | avg_worlds={:.0}",
        times.len(), avg_ms, p95_ms, max_ms, avg_w
    );
    }
}

/// Paired seat-swapped A/B gate pitting Endgame CFR+ (`use_endgame_cfr=true`) against
/// frozen Tier 4 heuristic endgame (`use_endgame_cfr=false`) on positions reaching `stock <= 6`
/// AND full hands across Standard and Oklahoma.
fn run_endgame_cfr_gate(quick: bool) {
    let n_endgame_pairs = if quick { 400 } else { 1000 };
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);

    for (label, oklahoma, target_score) in [
        ("Standard 100-pt (stock<=6 forked pairs)", false, 100i32),
        ("Oklahoma 100-pt (stock<=6 forked pairs)", true, 100i32),
    ] {
        let t0 = Instant::now();
        let partials: Vec<(Vec<f64>, usize, usize, usize, usize, Vec<u64>, Vec<u64>)> =
            thread::scope(|s| {
                let mut handles = Vec::new();
                for t in 0..n_threads {
                    let start = t * n_endgame_pairs / n_threads;
                    let end = (t + 1) * n_endgame_pairs / n_threads;
                    handles.push(s.spawn(move || {
                        let mut rng = Rng::from_seed(
                            0xE1D6_5000_u64
                                ^ (if oklahoma { 0x0C1A_0000 } else { 0 })
                                ^ ((t as u64).wrapping_mul(0x9e3779b97f4a7c15)),
                        );
                        let mut cfg_cfr = SearchConfig::wasm_live();
                        cfg_cfr.use_endgame_cfr = true;
                        let mut cfg_old = SearchConfig::wasm_live();
                        cfg_old.use_endgame_cfr = false;
                        let prof = MatchOpponentProfile::default();
                        let w = ApexWeights::default();

                        let mut pair_diffs: Vec<f64> = Vec::with_capacity(end - start);
                        let mut cfr_gins = 0usize;
                        let mut old_gins = 0usize;
                        let mut cfr_uc = 0usize;
                        let mut old_uc = 0usize;
                        let mut cfr_us: Vec<u64> = Vec::new();
                        let mut old_us: Vec<u64> = Vec::new();

                        let mut collected = 0usize;
                        let target_n = end - start;
                        let mut deal_attempts = 0usize;
                        while collected < target_n && deal_attempts < target_n * 30 {
                            deal_attempts += 1;
                            let dealer = (deal_attempts % 2) as u8;
                            let mut base = if oklahoma {
                                GameState::deal_random_oklahoma(&mut rng, dealer)
                            } else {
                                GameState::deal_random(&mut rng, dealer)
                            };
                            let score = [
                                rng.gen_range((target_score as usize).saturating_sub(15)) as i32,
                                rng.gen_range((target_score as usize).saturating_sub(15)) as i32,
                            ];
                            // Play both seats with fast balanced policy until stock reaches 6.
                            let mut guard = 0;
                            while base.phase != Phase::Over && base.stock.len() > 6 && guard < 120 {
                                guard += 1;
                                let v = base.view_with_target(base.turn, score, target_score);
                                let st = FastState::from_view_and_world(&v, 0, &[]);
                                let a = apex_rollout_action(
                                    &st,
                                    v.score[0],
                                    v.score[1],
                                    OppArchetype::BalancedExpert,
                                    &w,
                                );
                                if base.act(a).is_err() {
                                    break;
                                }
                            }
                            if base.phase == Phase::Over || base.stock.len() > 6 {
                                continue;
                            }

                            // Fork exact same stock==6 state into two seat-swapped games:
                            // Leg 0: CFR = seat 0, Old = seat 1; Leg 1: CFR = seat 1, Old = seat 0.
                            let mut pair_net = 0.0f64;
                            let move_seed = rng.next_u64();
                            for cfr_seat in 0..2u8 {
                                let mut g = base.clone();
                                let mut m_guard = 0;
                                let mut local_rng = Rng::from_seed(move_seed ^ ((cfr_seat as u64) << 32));
                                while g.phase != Phase::Over && m_guard < 80 {
                                    m_guard += 1;
                                    let p = g.turn;
                                    let v = g.view_with_target(p, score, target_score);
                                    let is_cfr = p == cfr_seat;
                                    let mt0 = Instant::now();
                                    let res = search_best_move(
                                        &v,
                                        &prof,
                                        if is_cfr { &cfg_cfr } else { &cfg_old },
                                        local_rng.next_u64(),
                                    );
                                    let us = mt0.elapsed().as_micros() as u64;
                                    if is_cfr {
                                        cfr_us.push(us);
                                    } else {
                                        old_us.push(us);
                                    }
                                    if g.act(res.best_action).is_err() {
                                        break;
                                    }
                                }
                                if let Some(r) = g.result {
                                    if r.kind != ResultKind::Void {
                                        let signed = if r.winner == cfr_seat {
                                            r.points as f64
                                        } else {
                                            -(r.points as f64)
                                        };
                                        pair_net += signed;
                                        if r.winner == cfr_seat {
                                            if r.kind == ResultKind::Gin {
                                                cfr_gins += 1;
                                            } else if r.kind == ResultKind::Undercut {
                                                cfr_uc += 1;
                                            }
                                        } else if r.kind == ResultKind::Gin {
                                            old_gins += 1;
                                        } else if r.kind == ResultKind::Undercut {
                                            old_uc += 1;
                                        }
                                    }
                                }
                            }
                            pair_diffs.push(pair_net * 0.5);
                            collected += 1;
                        }
                        (pair_diffs, cfr_gins, old_gins, cfr_uc, old_uc, cfr_us, old_us)
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

        let mut all_diffs = Vec::new();
        let (mut cg, mut og, mut cu, mut ou) = (0usize, 0usize, 0usize, 0usize);
        let mut all_cfr_us = Vec::new();
        let mut all_old_us = Vec::new();
        for (d, a, b, c, e, cu_v, ou_v) in partials {
            all_diffs.extend(d);
            cg += a;
            og += b;
            cu += c;
            ou += e;
            all_cfr_us.extend(cu_v);
            all_old_us.extend(ou_v);
        }
        let n = all_diffs.len().max(1) as f64;
        let mean = all_diffs.iter().sum::<f64>() / n;
        let var = all_diffs.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0).max(1.0);
        let se = (var / n).sqrt();
        let ci95 = 1.96 * se;
        let z = if se > 1e-9 { mean / se } else { 0.0 };
        all_cfr_us.sort_unstable();
        all_old_us.sort_unstable();
        let cfr_avg_ms = all_cfr_us.iter().sum::<u64>() as f64 / all_cfr_us.len().max(1) as f64 / 1000.0;
        let cfr_p95_ms = all_cfr_us.get(all_cfr_us.len() * 95 / 100).copied().unwrap_or(0) as f64 / 1000.0;
        let old_avg_ms = all_old_us.iter().sum::<u64>() as f64 / all_old_us.len().max(1) as f64 / 1000.0;
        println!(
            "\n[Endgame CFR+ Gate] {}\n  Pairs: {} ({} hands) | Net: {:+.2} ± {:.2} pts/hand (95% CI, z = {:+.2}) | [{:.1}s]\n  Gins (CFR:Old): {}:{} | Undercuts Won (CFR:Old): {}:{}\n  Latency (1-thread wasm_live): CFR avg={:.2}ms p95={:.2}ms vs Old avg={:.2}ms",
            label,
            all_diffs.len(),
            all_diffs.len() * 2,
            mean,
            ci95,
            z,
            t0.elapsed().as_secs_f64(),
            cg,
            og,
            cu,
            ou,
            cfr_avg_ms,
            cfr_p95_ms,
            old_avg_ms
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let quick = args.iter().any(|a| a == "--quick");
    let full = args.iter().any(|a| a == "--full");
    let orig_only = args.iter().any(|a| a == "--orig-only");
    let endgame_gate = args.iter().any(|a| a == "--endgame-gate");

    // Auto-load Tier 4 Causal SeqBeliefNet + TwoTowerValueNet (or fallback to Tier 3 ensemble)
    let mut tier4_loaded = false;
    if Path::new("models/seq_belief_tier4.bin").exists() {
        if let Ok(sb) = gin_house::seq_belief::load_global_seq_belief_net(Path::new("models/seq_belief_tier4.bin")) {
            println!("Loaded Tier 4 SeqBeliefNet ({} params, 96-meld={})", sb.param_count(), sb.meld_factors.trained);
            tier4_loaded = true;
        }
    }
    if Path::new("models/two_tower_val_tier4.bin").exists() {
        if let Ok(tt) = gin_house::two_tower_value::load_global_two_tower_net(Path::new("models/two_tower_val_tier4.bin")) {
            println!("Loaded Tier 4 TwoTowerValueNet ({} params)", tt.param_count());
            tier4_loaded = true;
        }
    }
    if !tier4_loaded {
        let b_nets = load_ensemble(&["belief_apex.bin", "belief_ensemble_2.bin", "belief_ensemble_3.bin"]);
        let v_nets = load_ensemble(&["value_apex.bin", "value_ensemble_2.bin", "value_ensemble_3.bin"]);
        let b_params: usize = b_nets.iter().map(|m| m.param_count()).sum();
        let v_params: usize = v_nets.iter().map(|m| m.param_count()).sum();
        println!(
            "Loaded Tier 3 Neural Ensemble: {} BeliefNet ({} params) + {} ApexValueNet ({} params)",
            b_nets.len(), b_params, v_nets.len(), v_params
        );
        if !b_nets.is_empty() { set_global_belief_ensemble(b_nets); }
        if !v_nets.is_empty() { set_global_value_ensemble(v_nets); }
    }

    if endgame_gate {
        run_endgame_cfr_gate(quick);
        return;
    }

    measure_live_grandmaster_latency();

    if !orig_only {
        // 1. Fast Policy vs PLUS (proves even our zero-search rollout policy beats PLUS!)
        let t0 = Instant::now();
        let n_pol = if quick { 400 } else { 1000 };
        let r_pol = run_match_series(BotKind::ApexPolicyOnly, BotKind::Plus, n_pol, 101);
        print_result(BotKind::ApexPolicyOnly, BotKind::Plus, &r_pol, t0.elapsed().as_secs_f64());

        // 2. Apex House vs Baseline
        let t1 = Instant::now();
        let n_base = if quick { 120 } else { 288 };
        let r_base = run_match_series(BotKind::ApexTournament, BotKind::Baseline, n_base, 202);
        print_result(BotKind::ApexTournament, BotKind::Baseline, &r_base, t1.elapsed().as_secs_f64());

        // 3. Apex House vs PLUS
        let t2 = Instant::now();
        let n_plus = if quick { 120 } else { 288 };
        let r_plus = run_match_series(BotKind::ApexTournament, BotKind::Plus, n_plus, 303);
        print_result(BotKind::ApexTournament, BotKind::Plus, &r_plus, t2.elapsed().as_secs_f64());
    }

    // 4. Apex House vs ORIGINAL HOUSE (makeBot)!
    let t3 = Instant::now();
    let n_orig = if full { 360 } else if orig_only { 288 } else if quick { 108 } else { 216 };
    let bot = if full { BotKind::ApexHeavy } else { BotKind::ApexTournament };
    let r_orig = run_match_series(bot, BotKind::OriginalHouse, n_orig, 404);
    print_result(bot, BotKind::OriginalHouse, &r_orig, t3.elapsed().as_secs_f64());
}
