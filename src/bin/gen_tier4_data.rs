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
use gin_house::cards::{deadwood_mask, Rng};
use gin_house::eval::{apex_rollout_action, ApexWeights};
use gin_house::game::{Action, FastState, GameState, Phase};
use gin_house::legacy_bot::{original_house_move, plus_policy_action};
use gin_house::nn::Mlp;
use gin_house::search::{search_best_move, SearchConfig};
use gin_house::seq_belief::{
    extract_seq_belief_static, extract_seq_tokens, ground_truth_danger_mask, MAX_SEQ_LEN,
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

fn load_models() {
    let dir = Path::new("models");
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
        _ => {
            eprintln!("Usage: gin-gen-tier4 <belief-fast|belief-search> <n_hands> <out_path> [seed]");
            std::process::exit(1);
        }
    }
}
