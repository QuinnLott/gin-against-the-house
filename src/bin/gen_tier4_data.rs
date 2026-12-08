//! Phase 4B / 4C High-Speed Multi-Core Training Data Exporter (`gin-gen-tier4`).
//! Runs across all CPU cores (18 on M5 Max, 24 on DarkSoul) to generate mixed
//! Standard + Oklahoma (including Ace=0 Gin-only) + 100/250-pt trajectories.

use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use gin_house::belief::{MatchOpponentProfile, OppArchetype, PublicInfo};
use gin_house::belief_net::{
    dw_to_bin, get_global_belief_ensemble, set_global_belief_ensemble, BELIEF_IN,
};
use gin_house::cards::{card_pts, deadwood_mask, melds3_mask, Rng};
use gin_house::endgame::endgame_policy_action;
use gin_house::eval::{apex_rollout_action, best_discard_11_top_k, ApexWeights};
use gin_house::game::{Action, FastState, GameState, Phase, ResultKind};
use gin_house::legacy_bot::{original_house_move, plus_policy_action};
use gin_house::nn::Mlp;
use gin_house::search::{extract_my_second_order, search_best_move, SearchConfig};
use gin_house::seq_belief::{
    extract_seq_belief_static, extract_seq_tokens, ground_truth_danger_mask,
    load_global_seq_belief_net, MAX_SEQ_LEN,
};
use gin_house::two_tower_value::{
    extract_plan_features, extract_world_features, load_global_two_tower_net, signed_pts_to_bin,
    DIRECT_DIM, PLAN_IN, PTS_BINS, WORLD_IN,
};
use gin_house::value_net::set_global_value_ensemble;

struct SeqBeliefRecord {
    static_x: [f32; BELIEF_IN],
    seq_cards: [u8; MAX_SEQ_LEN],
    seq_flags: [u8; MAX_SEQ_LEN],
    seq_len: u8,
    knock_limit: u8,
    stage: u8,
    dw_bin: u8,
    dw: u8,
    unseen_mask: u64,
    opp_mask: u64,
    danger_mask: u64,
    known_opp_mask: u64,
    disc_recent_mask: u64,
    disc_mid_mask: u64,
    decl_recent_mask: u64,
}

fn write_belief_records(path: &str, records: &[SeqBeliefRecord]) -> std::io::Result<()> {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, File::create(path)?);
    w.write_all(b"T4BEL001")?;
    w.write_all(&(records.len() as u32).to_le_bytes())?;
    for r in records {
        for &v in &r.static_x {
            w.write_all(&v.to_le_bytes())?;
        }
        w.write_all(&r.seq_cards)?;
        w.write_all(&r.seq_flags)?;
        w.write_all(&[r.seq_len, r.knock_limit, r.stage, r.dw_bin, r.dw, 0, 0, 0])?;
        w.write_all(&r.unseen_mask.to_le_bytes())?;
        w.write_all(&r.opp_mask.to_le_bytes())?;
        w.write_all(&r.danger_mask.to_le_bytes())?;
        w.write_all(&r.known_opp_mask.to_le_bytes())?;
        w.write_all(&r.disc_recent_mask.to_le_bytes())?;
        w.write_all(&r.disc_mid_mask.to_le_bytes())?;
        w.write_all(&r.decl_recent_mask.to_le_bytes())?;
    }
    w.flush()
}

fn record_belief_state(
    g: &GameState,
    p: u8,
    score: [i32; 2],
    target: i32,
    prof: &MatchOpponentProfile,
) -> SeqBeliefRecord {
    let opp = 1 - p;
    let v = g.view_with_target(p, score, target);
    let info = PublicInfo::derive_analytical_only(&v, prof);
    let mut static_x = [0.0f32; BELIEF_IN];
    extract_seq_belief_static(&v, &info, &mut static_x);
    let (seq_cards, seq_flags, seq_len) = extract_seq_tokens(&v);

    let opp_mask = g.hands[opp as usize];
    let dw = deadwood_mask(opp_mask);
    let mut disc_recent_mask = 0u64;
    let mut disc_mid_mask = 0u64;
    for td in &info.opp_discs {
        let age = info.log_len.saturating_sub(td.log_idx);
        if age <= 4 {
            disc_recent_mask |= 1u64 << td.c;
        } else if age <= 10 {
            disc_mid_mask |= 1u64 << td.c;
        }
    }
    let mut decl_recent_mask = 0u64;
    for td in &info.opp_declined {
        let age = info.log_len.saturating_sub(td.log_idx);
        if age <= 4 {
            decl_recent_mask |= 1u64 << td.c;
        }
    }

    SeqBeliefRecord {
        static_x,
        seq_cards,
        seq_flags,
        seq_len: seq_len.min(MAX_SEQ_LEN) as u8,
        knock_limit: v.knock_limit,
        stage: info.stage.min(255) as u8,
        dw_bin: dw_to_bin(dw) as u8,
        dw,
        unseen_mask: info.free_mask,
        opp_mask,
        danger_mask: ground_truth_danger_mask(opp_mask),
        known_opp_mask: info.known_opp_mask,
        disc_recent_mask,
        disc_mid_mask,
        decl_recent_mask,
    }
}

/// Generates diverse fast policy hands (50% Standard, 50% Oklahoma, 100/250-pt scores)
/// across all opponent styles (Balanced, Aggressive, GinHunter, Defensive, PLUS, OriginalHouse).
fn generate_fast_belief_hands(n_hands: usize, seed: u64) -> Vec<SeqBeliefRecord> {
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let w = ApexWeights::default();
    let partials: Vec<Vec<SeqBeliefRecord>> = thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..n_threads {
            let start = t * n_hands / n_threads;
            let end = (t + 1) * n_hands / n_threads;
            handles.push(s.spawn(move || {
                let mut rng = Rng::from_seed(seed ^ ((t as u64).wrapping_mul(0x9e3779b97f4a7c15)));
                let mut out = Vec::with_capacity((end - start) * 5);
                let prof = MatchOpponentProfile::default();
                for h_idx in start..end {
                    let ok = (h_idx & 1) == 1;
                    let target = if (h_idx % 3) == 0 { 250 } else { 100 };
                    let score = [rng.gen_range(target as usize - 4) as i32, rng.gen_range(target as usize - 4) as i32];
                    let dealer = (h_idx % 2) as u8;
                    let mut g = if ok {
                        GameState::deal_random_oklahoma(&mut rng, dealer)
                    } else {
                        GameState::deal_random(&mut rng, dealer)
                    };
                    let opp_style = h_idx % 8;
                    let mut guard = 0;
                    while g.phase != Phase::Over && guard < 160 {
                        guard += 1;
                        let p = g.turn;
                        let stage = 31usize.saturating_sub(g.stock.len());
                        // Record ~38% of Draw/Disc states (weighted slightly more to mid/late stage >= 4)
                        if matches!(g.phase, Phase::Draw | Phase::Disc) && g.log.len() >= 2 {
                            let keep_p = if stage >= 6 { 0.45 } else { 0.25 };
                            if rng.next_f64() < keep_p {
                                out.push(record_belief_state(&g, p, score, target, &prof));
                            }
                        }
                        let v = g.view_with_target(p, score, target);
                        let st = FastState::from_view_and_world(&v, 0, &[]);
                        let act = if p == 0 {
                            apex_rollout_action(&st, v.score[0], v.score[1], OppArchetype::BalancedExpert, &w)
                        } else {
                            match opp_style {
                                0 | 1 | 2 => apex_rollout_action(&st, v.score[0], v.score[1], OppArchetype::BalancedExpert, &w),
                                3 => apex_rollout_action(&st, v.score[0], v.score[1], OppArchetype::AggressiveKnocker, &w),
                                4 => apex_rollout_action(&st, v.score[0], v.score[1], OppArchetype::GinHunter, &w),
                                5 => apex_rollout_action(&st, v.score[0], v.score[1], OppArchetype::DefensiveMaster, &w),
                                6 => plus_policy_action(&st),
                                _ => original_house_move(&v, &mut rng),
                            }
                        };
                        if g.act(act).is_err() {
                            break;
                        }
                    }
                }
                out
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let total: usize = partials.iter().map(|v| v.len()).sum();
    let mut all = Vec::with_capacity(total);
    for mut p in partials {
        all.append(&mut p);
    }
    all
}

/// Generates high-quality Phase 4A search self-play belief trajectories (50% Standard, 50% Oklahoma, 100/250-pt).
fn generate_search_belief_hands(n_hands: usize, seed: u64) -> Vec<SeqBeliefRecord> {
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let partials: Vec<Vec<SeqBeliefRecord>> = thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..n_threads {
            let start = t * n_hands / n_threads;
            let end = (t + 1) * n_hands / n_threads;
            handles.push(s.spawn(move || {
                let mut rng = Rng::from_seed(seed ^ ((t as u64).wrapping_mul(0x517cc1b727220a95)));
                let mut out = Vec::with_capacity((end - start) * 16);
                let prof = MatchOpponentProfile::default();
                let mut cfg = SearchConfig::self_play_gen();
                cfg.stage1_worlds = 96;
                cfg.stage2_worlds = 256;
                let w = ApexWeights::default();

                for h_idx in start..end {
                    let ok = (h_idx & 1) == 1;
                    let target = if (h_idx % 3) == 0 { 250 } else { 100 };
                    let score = [rng.gen_range(target as usize - 4) as i32, rng.gen_range(target as usize - 4) as i32];
                    let dealer = (h_idx % 2) as u8;
                    let mut g = if ok {
                        GameState::deal_random_oklahoma(&mut rng, dealer)
                    } else {
                        GameState::deal_random(&mut rng, dealer)
                    };
                    // 75% pure Phase 4A search vs Phase 4A search, 15% vs OriginalHouse, 10% vs Aggressive/GinHunter
                    let mode = h_idx % 20;
                    let mut guard = 0;
                    while g.phase != Phase::Over && guard < 160 {
                        guard += 1;
                        let p = g.turn;
                        if matches!(g.phase, Phase::Draw | Phase::Disc) && g.log.len() >= 2 {
                            out.push(record_belief_state(&g, p, score, target, &prof));
                        }
                        let v = g.view_with_target(p, score, target);
                        let act = if p == 0 || mode < 15 {
                            search_best_move(&v, &prof, &cfg, rng.next_u64()).best_action
                        } else if mode < 18 {
                            original_house_move(&v, &mut rng)
                        } else {
                            let st = FastState::from_view_and_world(&v, 0, &[]);
                            let arch = if mode == 18 {
                                OppArchetype::AggressiveKnocker
                            } else {
                                OppArchetype::GinHunter
                            };
                            apex_rollout_action(&st, v.score[0], v.score[1], arch, &w)
                        };
                        if g.act(act).is_err() {
                            break;
                        }
                    }
                }
                out
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let total: usize = partials.iter().map(|v| v.len()).sum();
    let mut all = Vec::with_capacity(total);
    for mut p in partials {
        all.append(&mut p);
    }
    all
}

struct TwoTowerValueRecord {
    plan_x: [f32; PLAN_IN],
    world_x: [f32; WORLD_IN],
    direct: [f32; DIRECT_DIM],
    target_dist: [f32; PTS_BINS],
    target_pts: f32,
    group_id: u32,
}

fn write_value_records(path: &str, records: &[TwoTowerValueRecord]) -> std::io::Result<()> {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, File::create(path)?);
    w.write_all(b"T4VAL001")?;
    w.write_all(&(records.len() as u32).to_le_bytes())?;
    for r in records {
        for &v in &r.plan_x { w.write_all(&v.to_le_bytes())?; }
        for &v in &r.world_x { w.write_all(&v.to_le_bytes())?; }
        for &v in &r.direct { w.write_all(&v.to_le_bytes())?; }
        for &v in &r.target_dist { w.write_all(&v.to_le_bytes())?; }
        w.write_all(&r.target_pts.to_le_bytes())?;
        w.write_all(&r.group_id.to_le_bytes())?;
    }
    w.flush()
}

/// Evaluates a candidate post-discard state (`Action::Disc { c, knock: false }`) across `K` CRN stock shuffles
/// against `opp_mask` using calibrated Phase 4B rollout playouts, returning `(bin_dist[25], mean_pts)`.
fn eval_candidate_crn_rollouts(
    v: &gin_house::game::PlayerView,
    opp_mask: u64,
    stock_perms: &[Vec<u8>],
    disc_c: u8,
    w: &ApexWeights,
) -> ([f32; PTS_BINS], f32) {
    let mut dist = [0.0f32; PTS_BINS];
    let mut pts_sum = 0.0f64;
    let k = stock_perms.len().max(1);
    let me = v.me;
    for sp in stock_perms {
        let mut st = FastState::from_view_and_world(v, opp_mask, sp);
        st.apply(Action::Disc { c: disc_c, knock: false });
        let mut guard = 0;
        while st.phase != Phase::Over && guard < 180 {
            guard += 1;
            let a = if st.stock_remaining() <= 6 {
                endgame_policy_action(&st, 0, 0, OppArchetype::BalancedExpert, w)
            } else {
                apex_rollout_action(&st, 0, 0, OppArchetype::BalancedExpert, w)
            };
            st.apply(a);
        }
        let signed = if let Some(res) = st.result {
            if res.kind == ResultKind::Void {
                0
            } else if res.winner == me {
                res.points
            } else {
                -res.points
            }
        } else {
            0
        };
        dist[signed_pts_to_bin(signed)] += 1.0 / (k as f32);
        pts_sum += signed as f64;
    }
    (dist, (pts_sum / k as f64) as f32)
}

/// Generates Phase 4C Off-Policy Multi-Candidate World-Conditional Two-Tower Value targets!
/// Mixes 50% Standard + 50% Oklahoma (incl. Ace=0), evaluates 4 candidate discards (top-3 + 1 exploratory
/// suboptimal discard) per decision under K=6 CRN stock shuffles against exact opponent hand!
fn generate_two_tower_value_data(
    n_hands: usize,
    use_search_play: bool,
    seed: u64,
) -> Vec<TwoTowerValueRecord> {
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let w = ApexWeights::default();
    let partials: Vec<Vec<TwoTowerValueRecord>> = thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..n_threads {
            let start = t * n_hands / n_threads;
            let end = (t + 1) * n_hands / n_threads;
            handles.push(s.spawn(move || {
                let mut rng = Rng::from_seed(seed ^ ((t as u64).wrapping_mul(0x9e3779b97f4a7c15)));
                let mut out = Vec::with_capacity((end - start) * 16);
                let prof = MatchOpponentProfile::default();
                let mut cfg = SearchConfig::self_play_gen();
                cfg.stage1_worlds = 80;
                cfg.stage2_worlds = 220;
                let mut local_gid = ((t as u32) << 24) + 1;

                for h_idx in start..end {
                    let ok = (h_idx & 1) == 1;
                    let target = if (h_idx % 3) == 0 { 250 } else { 100 };
                    let score = [
                        rng.gen_range(target as usize - 10) as i32,
                        rng.gen_range(target as usize - 10) as i32,
                    ];
                    let dealer = (h_idx % 2) as u8;
                    let mut g = if ok {
                        GameState::deal_random_oklahoma(&mut rng, dealer)
                    } else {
                        GameState::deal_random(&mut rng, dealer)
                    };
                    let mut guard = 0;
                    while g.phase != Phase::Over && guard < 160 {
                        guard += 1;
                        let p = g.turn;
                        let opp = 1 - p;
                        let v = g.view_with_target(p, score, target);

                        // Sample ~35% of non-terminal Phase::Disc decisions (`stock > 4`)
                        if g.phase == Phase::Disc && g.stock.len() > 4 && rng.next_f64() < (if use_search_play { 0.65 } else { 0.35 }) {
                            let info = PublicInfo::derive_analytical_only(&v, &prof);
                            let opp_mask = g.hands[opp as usize];
                            let mut pile_mask = 0u64;
                            for &pc in &v.pile {
                                pile_mask |= 1u64 << pc;
                            }

                            let def_mult = w.def_base + w.def_stage_slope * info.stage as f64;
                            let (top_c, top_dw, k_top) = best_discard_11_top_k(
                                v.hand_mask,
                                v.taken,
                                info.seen_mask,
                                info.known_opp_mask,
                                info.opp_disc_mask,
                                info.opp_decl_mask,
                                info.stage,
                                def_mult,
                                &w,
                                None,
                                v.knock_limit,
                            );

                            // Collect up to 4 distinct legal non-Gin discards (top-3 + 1 exploratory random discard!)
                            let mut cands: Vec<u8> = Vec::with_capacity(4);
                            for j in 0..k_top {
                                if top_dw[j] > 0 && !cands.contains(&top_c[j]) {
                                    cands.push(top_c[j]);
                                }
                            }
                            // Always add 1 exploratory/suboptimal legal discard so the net sees bad discards!
                            let mut legal_other: Vec<u8> = Vec::with_capacity(11);
                            for &hc in &v.hand {
                                if hc as i8 != v.taken && !cands.contains(&hc) {
                                    if deadwood_mask(v.hand_mask ^ (1u64 << hc)) > 0 {
                                        legal_other.push(hc);
                                    }
                                }
                            }
                            if !legal_other.is_empty() {
                                let exp_c = legal_other[rng.gen_range(legal_other.len())];
                                cands.push(exp_c);
                            }

                            if cands.len() >= 2 {
                                // Build K = 8 shared CRN stock permutations!
                                let mut stock_perms: Vec<Vec<u8>> = Vec::with_capacity(8);
                                for _ in 0..8 {
                                    let mut sp = g.stock.clone();
                                    rng.shuffle(&mut sp);
                                    stock_perms.push(sp);
                                }

                                let base_s2 = extract_my_second_order(&v);
                                let gid = local_gid;
                                local_gid = local_gid.wrapping_add(1);

                                for &dc in &cands {
                                    let h10 = v.hand_mask ^ (1u64 << dc);
                                    let pm_after = pile_mask | (1u64 << dc);
                                    let mut s2 = base_s2;
                                    s2.my_known_taken_mask &= !(1u64 << dc);
                                    s2.just_discarded = Some(dc);

                                    let mut plan_x = [0.0f32; PLAN_IN];
                                    let mut world_x = [0.0f32; WORLD_IN];
                                    let my_dw = extract_plan_features(
                                        h10,
                                        pm_after,
                                        info.stage,
                                        v.stock_count,
                                        v.knock_limit,
                                        &s2,
                                        &mut plan_x,
                                    );
                                    let opp_dw = extract_world_features(
                                        opp_mask,
                                        pile_mask,
                                        info.known_opp_mask,
                                        info.opp_disc_mask,
                                        info.opp_takes,
                                        info.stage,
                                        v.stock_count,
                                        v.knock_limit,
                                        &mut world_x,
                                    );
                                    let fm = if melds3_mask(opp_mask, dc) { 1.0f32 } else { 0.0f32 };
                                    let fl = if card_pts(dc) <= 3 && v.knock_limit >= 1 && opp_dw <= v.knock_limit + 7 {
                                        1.0f32
                                    } else {
                                        0.0f32
                                    };
                                    let dw_diff = ((opp_dw as f32) - (my_dw as f32)) / 40.0;
                                    let fg = if fm > 0.5 && opp_dw <= 12 { 1.0f32 } else { 0.0f32 };
                                    let direct = [fm, fl, dw_diff, fg];

                                    let (target_dist, target_pts) =
                                        eval_candidate_crn_rollouts(&v, opp_mask, &stock_perms, dc, &w);
                                    out.push(TwoTowerValueRecord {
                                        plan_x,
                                        world_x,
                                        direct,
                                        target_dist,
                                        target_pts,
                                        group_id: gid,
                                    });
                                }
                            }
                        }

                        // Advance actual game (with 10% exploratory non-greedy discard in fast mode for state diversity!)
                        let act = if use_search_play {
                            search_best_move(&v, &prof, &cfg, rng.next_u64()).best_action
                        } else if g.phase == Phase::Disc && rng.next_f64() < 0.10 {
                            // Exploratory move among top-3 discards
                            let st = FastState::from_view_and_world(&v, 0, &[]);
                            let (tc, tdw, kt) = best_discard_11_top_k(
                                v.hand_mask,
                                v.taken,
                                v.hand_mask | st.pile_mask,
                                st.opp_taken_mask[opp as usize],
                                st.opp_disc_mask[opp as usize],
                                st.opp_decl_mask[opp as usize],
                                st.stage(),
                                w.def_base + w.def_stage_slope * st.stage() as f64,
                                &w,
                                None,
                                v.knock_limit,
                            );
                            let pick = if kt > 1 { rng.gen_range(kt) } else { 0 };
                            Action::Disc { c: tc[pick], knock: tdw[pick] == 0 }
                        } else {
                            let st = FastState::from_view_and_world(&v, 0, &[]);
                            apex_rollout_action(&st, v.score[0], v.score[1], OppArchetype::BalancedExpert, &w)
                        };
                        if g.act(act).is_err() {
                            break;
                        }
                    }
                }
                out
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let total: usize = partials.iter().map(|v| v.len()).sum();
    let mut all = Vec::with_capacity(total);
    for mut p in partials {
        all.append(&mut p);
    }
    all
}

struct PendingCandEntry {
    plan_x: [f32; PLAN_IN],
    world_x: [f32; WORLD_IN],
    direct: [f32; DIRECT_DIM],
    crn_dist: [f32; PTS_BINS],
    crn_pts: f32,
}

struct PendingValueGroup {
    seat: u8,
    group_id: u32,
    entries: Vec<PendingCandEntry>,
}

/// Phase 4C Gen 4.2: 100% Pure-Search Outcome-Anchored Multi-Candidate CRN Value Generator (`value-search-v2`).
///
/// Plays pure-search self-play hands (using the calibrated Phase 4B search teacher at match-neutral
/// `score = [0, 0], target = 250` so targets reflect unbiased single-hand signed-points EV including
/// optimal Gin-hunting, defensive discarding, and knock timing).
/// At sampled non-knock `Phase::Disc` states (`stock > 4`):
///   - `cands[0]` is ALWAYS the actual pure-search discard played on-policy.
///   - `cands[1..3]` are up to 2 top alternatives + 1 exploratory suboptimal legal discard.
///   - All candidates are evaluated under `K = 8` shared CRN stock permutations against the exact `opp_mask`.
/// Once the hand terminates with true pure-search outcome `real_signed`, each candidate `k` is anchored:
///   `delta_k = crn_pts[k] - crn_pts[0]`
///   `target_pts[k]  = (0.60 * (real_signed + delta_k) + 0.40 * crn_pts[k]).clamp(-65.0, 65.0)`
///   `target_dist[k] = 0.60 * one_hot(bin(round(real_signed + delta_k))) + 0.40 * crn_dist[k]`
/// This centers absolute values on true search-equilibrium play while preserving 100% exact low-variance
/// CRN within-group discard advantages (`target_pts[k] - target_pts[0] == delta_k`)!
fn generate_two_tower_value_search_v2(
    n_hands: usize,
    seed: u64,
) -> Vec<TwoTowerValueRecord> {
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let w = ApexWeights::default();
    let partials: Vec<Vec<TwoTowerValueRecord>> = thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..n_threads {
            let start = t * n_hands / n_threads;
            let end = (t + 1) * n_hands / n_threads;
            handles.push(s.spawn(move || {
                let mut rng = Rng::from_seed(seed ^ ((t as u64).wrapping_mul(0x9e3779b97f4a7c15)));
                let mut out = Vec::with_capacity((end - start) * 48);
                let prof = MatchOpponentProfile::default();
                let mut cfg = SearchConfig::self_play_gen();
                cfg.stage1_worlds = 64;
                cfg.stage2_worlds = 160;
                // Use verified Phase 4B teacher (SeqBeliefNet + ApexValueNet ensemble) for unbiased search targets!
                cfg.two_tower_blend = 0.0;
                let mut local_gid = ((t as u32) << 24) + 1;

                for h_idx in start..end {
                    let ok = (h_idx & 1) == 1;
                    // Match-neutral 250-pt context ensures pure single-hand expected-points search equilibrium
                    let target = 250;
                    let score = [0i32, 0i32];
                    let dealer = (h_idx % 2) as u8;
                    let mut g = if ok {
                        GameState::deal_random_oklahoma(&mut rng, dealer)
                    } else {
                        GameState::deal_random(&mut rng, dealer)
                    };
                    let mut pending: Vec<PendingValueGroup> = Vec::with_capacity(24);
                    let mut guard = 0;

                    while g.phase != Phase::Over && guard < 160 {
                        guard += 1;
                        let p = g.turn;
                        let opp = 1 - p;
                        let v = g.view_with_target(p, score, target);

                        let act = search_best_move(&v, &prof, &cfg, rng.next_u64()).best_action;

                        // Sample ~80% of non-knock pure-search Phase::Disc decisions (`stock > 4`)
                        if g.phase == Phase::Disc && g.stock.len() > 4 {
                            if let Action::Disc { c: chosen_c, knock: false } = act {
                                if rng.next_f64() < 0.80 {
                                    let info = PublicInfo::derive_analytical_only(&v, &prof);
                                    let opp_mask = g.hands[opp as usize];
                                    let mut pile_mask = 0u64;
                                    for &pc in &v.pile {
                                        pile_mask |= 1u64 << pc;
                                    }

                                    let def_mult = w.def_base + w.def_stage_slope * info.stage as f64;
                                    let (top_c, top_dw, k_top) = best_discard_11_top_k(
                                        v.hand_mask,
                                        v.taken,
                                        info.seen_mask,
                                        info.known_opp_mask,
                                        info.opp_disc_mask,
                                        info.opp_decl_mask,
                                        info.stage,
                                        def_mult,
                                        &w,
                                        None,
                                        v.knock_limit,
                                    );

                                    // cands[0] is ALWAYS the actual on-policy pure-search discard!
                                    let mut cands: Vec<u8> = Vec::with_capacity(4);
                                    cands.push(chosen_c);
                                    for j in 0..k_top {
                                        if cands.len() >= 3 {
                                            break;
                                        }
                                        if top_dw[j] > 0 && !cands.contains(&top_c[j]) {
                                            cands.push(top_c[j]);
                                        }
                                    }
                                    // Always include 1 exploratory suboptimal legal discard
                                    let mut legal_other: Vec<u8> = Vec::with_capacity(11);
                                    for &hc in &v.hand {
                                        if hc as i8 != v.taken && !cands.contains(&hc) {
                                            if deadwood_mask(v.hand_mask ^ (1u64 << hc)) > 0 {
                                                legal_other.push(hc);
                                            }
                                        }
                                    }
                                    if !legal_other.is_empty() {
                                        let exp_c = legal_other[rng.gen_range(legal_other.len())];
                                        cands.push(exp_c);
                                    }

                                    if cands.len() >= 2 {
                                        let mut stock_perms: Vec<Vec<u8>> = Vec::with_capacity(8);
                                        for _ in 0..8 {
                                            let mut sp = g.stock.clone();
                                            rng.shuffle(&mut sp);
                                            stock_perms.push(sp);
                                        }

                                        let base_s2 = extract_my_second_order(&v);
                                        let gid = local_gid;
                                        local_gid = local_gid.wrapping_add(1);
                                        let mut entries = Vec::with_capacity(cands.len());

                                        for &dc in &cands {
                                            let h10 = v.hand_mask ^ (1u64 << dc);
                                            let pm_after = pile_mask | (1u64 << dc);
                                            let mut s2 = base_s2;
                                            s2.my_known_taken_mask &= !(1u64 << dc);
                                            s2.just_discarded = Some(dc);

                                            let mut plan_x = [0.0f32; PLAN_IN];
                                            let mut world_x = [0.0f32; WORLD_IN];
                                            let my_dw = extract_plan_features(
                                                h10,
                                                pm_after,
                                                info.stage,
                                                v.stock_count,
                                                v.knock_limit,
                                                &s2,
                                                &mut plan_x,
                                            );
                                            let opp_dw = extract_world_features(
                                                opp_mask,
                                                pile_mask,
                                                info.known_opp_mask,
                                                info.opp_disc_mask,
                                                info.opp_takes,
                                                info.stage,
                                                v.stock_count,
                                                v.knock_limit,
                                                &mut world_x,
                                            );
                                            let fm = if melds3_mask(opp_mask, dc) { 1.0f32 } else { 0.0f32 };
                                            let fl = if card_pts(dc) <= 3 && v.knock_limit >= 1 && opp_dw <= v.knock_limit + 7 {
                                                1.0f32
                                            } else {
                                                0.0f32
                                            };
                                            let dw_diff = ((opp_dw as f32) - (my_dw as f32)) / 40.0;
                                            let fg = if fm > 0.5 && opp_dw <= 12 { 1.0f32 } else { 0.0f32 };
                                            let direct = [fm, fl, dw_diff, fg];

                                            let (crn_dist, crn_pts) =
                                                eval_candidate_crn_rollouts(&v, opp_mask, &stock_perms, dc, &w);
                                            entries.push(PendingCandEntry {
                                                plan_x,
                                                world_x,
                                                direct,
                                                crn_dist,
                                                crn_pts,
                                            });
                                        }
                                        pending.push(PendingValueGroup {
                                            seat: p,
                                            group_id: gid,
                                            entries,
                                        });
                                    }
                                }
                            }
                        }

                        if g.act(act).is_err() {
                            break;
                        }
                    }

                    // Anchor every pending group to the hand's true pure-search outcome while preserving exact CRN deltas!
                    if let Some(res) = g.result {
                        const REAL_W: f32 = 0.60;
                        const CRN_W: f32 = 1.0 - REAL_W;
                        for grp in pending {
                            let real_signed: f32 = if res.kind == ResultKind::Void {
                                0.0
                            } else if res.winner == grp.seat {
                                res.points as f32
                            } else {
                                -(res.points as f32)
                            };
                            let base_crn = grp.entries[0].crn_pts;
                            for e in grp.entries {
                                let delta = e.crn_pts - base_crn;
                                let shifted_real = (real_signed + delta).clamp(-65.0, 65.0);
                                let target_pts = (REAL_W * shifted_real + CRN_W * e.crn_pts).clamp(-65.0, 65.0);
                                let mut target_dist = [0.0f32; PTS_BINS];
                                for b in 0..PTS_BINS {
                                    target_dist[b] = CRN_W * e.crn_dist[b];
                                }
                                target_dist[signed_pts_to_bin(shifted_real.round() as i32)] += REAL_W;
                                out.push(TwoTowerValueRecord {
                                    plan_x: e.plan_x,
                                    world_x: e.world_x,
                                    direct: e.direct,
                                    target_dist,
                                    target_pts,
                                    group_id: grp.group_id,
                                });
                            }
                        }
                    }
                }
                out
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let total: usize = partials.iter().map(|v| v.len()).sum();
    let mut all = Vec::with_capacity(total);
    for mut p in partials {
        all.append(&mut p);
    }
    all
}

fn load_models() {
    let dir = Path::new("models");
    let seq_p = dir.join("seq_belief_tier4.bin");
    if seq_p.exists() {
        let _ = load_global_seq_belief_net(&seq_p);
    }
    let tt_p = dir.join("two_tower_val_tier4.bin");
    if tt_p.exists() {
        let _ = load_global_two_tower_net(&tt_p);
    }
    let mut b = Vec::new();
    for name in ["belief_apex.bin", "belief_ensemble_2.bin"] {
        let p = dir.join(name);
        if p.exists() {
            if let Ok(m) = Mlp::load(&p) {
                b.push(Arc::new(m));
            }
        }
    }
    let mut v = Vec::new();
    for name in ["value_apex.bin", "value_ensemble_2.bin"] {
        let p = dir.join(name);
        if p.exists() {
            if let Ok(m) = Mlp::load(&p) {
                v.push(Arc::new(m));
            }
        }
    }
    if !b.is_empty() { set_global_belief_ensemble(b); }
    if !v.is_empty() { set_global_value_ensemble(v); }
}

fn main() {
    load_models();
    let args: Vec<String> = env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("belief-fast");
    let n_hands: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(50_000);
    let out_path = args.get(3).map(|s| s.as_str()).unwrap_or("data_export/belief_seq.bin");
    let seed: u64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(2026_0402);

    let t0 = Instant::now();
    println!(
        "[gin-gen-tier4] mode={} hands={} out={} seed={} (loaded {} belief nets)",
        mode,
        n_hands,
        out_path,
        seed,
        get_global_belief_ensemble().len()
    );
    match mode {
        "belief-fast" => {
            let recs = generate_fast_belief_hands(n_hands, seed);
            let t1 = t0.elapsed().as_secs_f64();
            write_belief_records(out_path, &recs).expect("write belief fast");
            println!(
                "[gin-gen-tier4] Wrote {} belief-fast records to {} in {:.1}s ({:.1}s gen)",
                recs.len(),
                out_path,
                t0.elapsed().as_secs_f64(),
                t1
            );
        }
        "belief-search" => {
            let recs = generate_search_belief_hands(n_hands, seed);
            let t1 = t0.elapsed().as_secs_f64();
            write_belief_records(out_path, &recs).expect("write belief search");
            println!(
                "[gin-gen-tier4] Wrote {} belief-search records to {} in {:.1}s ({:.1}s gen)",
                recs.len(),
                out_path,
                t0.elapsed().as_secs_f64(),
                t1
            );
        }
        "value-fast" => {
            let recs = generate_two_tower_value_data(n_hands, false, seed);
            let t1 = t0.elapsed().as_secs_f64();
            write_value_records(out_path, &recs).expect("write value fast");
            println!(
                "[gin-gen-tier4] Wrote {} value-fast records to {} in {:.1}s ({:.1}s gen)",
                recs.len(),
                out_path,
                t0.elapsed().as_secs_f64(),
                t1
            );
        }
        "value-search" => {
            let recs = generate_two_tower_value_data(n_hands, true, seed);
            let t1 = t0.elapsed().as_secs_f64();
            write_value_records(out_path, &recs).expect("write value search");
            println!(
                "[gin-gen-tier4] Wrote {} value-search records to {} in {:.1}s ({:.1}s gen)",
                recs.len(),
                out_path,
                t0.elapsed().as_secs_f64(),
                t1
            );
        }
        "value-search-v2" => {
            let recs = generate_two_tower_value_search_v2(n_hands, seed);
            let t1 = t0.elapsed().as_secs_f64();
            write_value_records(out_path, &recs).expect("write value search v2");
            println!(
                "[gin-gen-tier4] Wrote {} value-search-v2 records to {} in {:.1}s ({:.1}s gen)",
                recs.len(),
                out_path,
                t0.elapsed().as_secs_f64(),
                t1
            );
        }
        "quantize" => {
            let in_p = args.get(2).expect("missing <in_path>");
            let out_p = args.get(3).expect("missing <out_path>");
            let bytes = fs::read(in_p).expect("read input model");
            if bytes.starts_with(b"GINSB") {
                let net = gin_house::seq_belief::SeqBeliefNet::from_bytes(&bytes).expect("parse GINSB");
                net.save_quantized_i8(out_p).expect("save GINSB002");
                let out_sz = fs::metadata(out_p).unwrap().len();
                println!(
                    "[gin-gen-tier4] Quantized SeqBeliefNet: {} ({:.2} MB) -> {} ({:.2} MB, {:.2}x smaller)",
                    in_p, bytes.len() as f64 / 1e6, out_p, out_sz as f64 / 1e6,
                    bytes.len() as f64 / out_sz as f64
                );
            } else if bytes.starts_with(b"GINTW") {
                let net = gin_house::two_tower_value::TwoTowerValueNet::from_bytes(&bytes).expect("parse GINTW");
                net.save_quantized_i8(out_p).expect("save GINTW002");
                let out_sz = fs::metadata(out_p).unwrap().len();
                println!(
                    "[gin-gen-tier4] Quantized TwoTowerValueNet: {} ({:.2} MB) -> {} ({:.2} MB, {:.2}x smaller)",
                    in_p, bytes.len() as f64 / 1e6, out_p, out_sz as f64 / 1e6,
                    bytes.len() as f64 / out_sz as f64
                );
            } else {
                panic!("Unknown model magic in {}", in_p);
            }
        }
        _ => {
            eprintln!("Usage: gin-gen-tier4 <belief-fast|belief-search|value-fast|value-search|value-search-v2|quantize> ...");
            std::process::exit(1);
        }
    }
}
