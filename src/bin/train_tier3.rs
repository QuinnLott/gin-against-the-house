//! Tier 3 Autonomous Multi-Generation ReBeL / Deep CFR Self-Play Trainer & Gatekeeper.
//! Uses Apple AMX BLAS (`Accelerate.framework` on macOS) + all CPU cores to:
//!   1. Bootstrap BeliefNet & ApexValueNet on millions of diverse strong-play states
//!   2. Run iterative ReBeL / CFR+ self-play generations with sliding replay buffer
//!   3. Gatekeep every candidate generation head-to-head against the current champion & Original House
//!   4. Export binary training datasets for optional CUDA GPU co-training on DarkSoul PC!

use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use gin_house::belief::{MatchOpponentProfile, OppArchetype, PublicInfo};
use gin_house::belief_net::{
    dw_to_bin, extract_belief_features, new_belief_net, new_belief_net_wide, predict_belief,
    BELIEF_IN, BELIEF_OUT, DW_BINS,
};
use gin_house::cards::{deadwood_mask, melds3_mask, Rng};
use gin_house::eval::{apex_rollout_action, ApexWeights, MatchEquity};
use gin_house::game::{Action, FastState, GameState, Phase, ResultKind};
use gin_house::legacy_bot::{original_house_move, plus_policy_action};
use gin_house::nn::{sigmoid, AdamW, Mlp};
use gin_house::search::{extract_my_second_order, search_best_move, SearchConfig};
use gin_house::value_net::{
    extract_value_features, new_value_net, new_value_net_wide, VALUE_IN, VALUE_OUT,
};

#[derive(Clone)]
struct BeliefSample {
    x: [f32; BELIEF_IN],
    unseen_mask: u64,
    opp_mask: u64,
    danger_mask: u64,
    opp_dw_bin: u8,
    opp_dw: u8,
}

#[derive(Clone)]
struct ValueSample {
    x: [f32; VALUE_IN],
    target_wp: f32,
    target_pts: f32, // signed pts / 40.0
    target_gin: f32,
    target_knock_adv: f32,
    has_knock_adv: bool,
    /// Optional CFR policy target (52-card discard probabilities!)
    has_policy: bool,
    policy_mask: u64,
    policy_probs: [f32; 52],
}

fn log_line(msg: &str) {
    println!("{}", msg);
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open("training_log.txt") {
        let _ = writeln!(f, "{}", msg);
    }
}

/// Computes ground-truth 52-card meld-danger mask for opponent's actual hidden hand `opp_mask`.
#[inline]
fn ground_truth_danger_mask(opp_mask: u64) -> u64 {
    let mut dm = 0u64;
    for c in 0..52u8 {
        if (opp_mask & (1u64 << c)) == 0 && melds3_mask(opp_mask, c) {
            dm |= 1u64 << c;
        }
    }
    dm
}

/// Generates high-diversity bootstrap training samples using fast strong policies + partial search.
fn generate_bootstrap_data(
    total_hands: usize,
    seed: u64,
    belief_net: Option<&Arc<Mlp>>,
) -> (Vec<BeliefSample>, Vec<ValueSample>) {
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let weights = ApexWeights::default();
    let eq = MatchEquity::global();

    let partials: Vec<(Vec<BeliefSample>, Vec<ValueSample>)> = thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..n_threads {
            let start = t * total_hands / n_threads;
            let end = (t + 1) * total_hands / n_threads;
            let bn = belief_net.cloned();
            handles.push(s.spawn(move || {
                let mut rng = Rng::from_seed(seed ^ ((t as u64).wrapping_mul(0x9e3779b97f4a7c15)));
                let mut b_samples = Vec::with_capacity((end - start) * 6);
                let mut v_samples = Vec::with_capacity((end - start) * 6);

                for h_idx in start..end {
                    let score = [((rng.gen_range(96)) as i32), ((rng.gen_range(96)) as i32)];
                    let dealer = (h_idx % 2) as u8;
                    let mut g = GameState::deal_random(&mut rng, dealer);

                    // Diverse opponent matchups so BeliefNet learns ALL strong human/bot styles!
                    let opp_style = h_idx % 6;
                    let prof = MatchOpponentProfile::default();

                    struct PendingVal {
                        p: u8,
                        x: [f32; VALUE_IN],
                        discarded_c: u8,
                        legal_mask: u64,
                        knock_adv: f32,
                        has_knock_adv: bool,
                    }
                    let mut pending_vals: Vec<PendingVal> = Vec::with_capacity(24);

                    let mut guard = 0;
                    while g.phase != Phase::Over && guard < 180 {
                        guard += 1;
                        let p = g.turn;
                        let opp = 1 - p;
                        let v = g.view(p, score);

                        // Subsample ~45% of non-trivial Disc & Draw states for compact, decorrelated training
                        let record_state = g.phase == Phase::Disc && (rng.next_u64() & 1) == 0;
                        let mut pre_info = None;
                        let mut pre_nb = None;
                        if record_state {
                            let info = PublicInfo::derive_analytical_only(&v, &prof);
                            let mut bx = [0.0f32; BELIEF_IN];
                            extract_belief_features(&v, &info, &prof, &mut bx);
                            let opp_mask = g.hands[opp as usize];
                            let opp_dw = deadwood_mask(opp_mask);
                            b_samples.push(BeliefSample {
                                x: bx,
                                unseen_mask: info.free_mask,
                                opp_mask,
                                danger_mask: ground_truth_danger_mask(opp_mask),
                                opp_dw_bin: dw_to_bin(opp_dw) as u8,
                                opp_dw,
                            });
                            if let Some(ref net) = bn {
                                pre_nb = Some(predict_belief(net, &v, &info, &prof));
                            }
                            pre_info = Some(info);
                        }

                        // Choose action
                        let act = {
                            let st = FastState::from_view_and_world(&v, 0, &[]);
                            if p == 0 {
                                apex_rollout_action(&st, v.score[0], v.score[1], OppArchetype::BalancedExpert, &weights)
                            } else {
                                match opp_style {
                                    0 | 1 => apex_rollout_action(&st, v.score[0], v.score[1], OppArchetype::BalancedExpert, &weights),
                                    2 => plus_policy_action(&st),
                                    3 => apex_rollout_action(&st, v.score[0], v.score[1], OppArchetype::AggressiveKnocker, &weights),
                                    4 => apex_rollout_action(&st, v.score[0], v.score[1], OppArchetype::GinHunter, &weights),
                                    _ => apex_rollout_action(&st, v.score[0], v.score[1], OppArchetype::DefensiveMaster, &weights),
                                }
                            }
                        };

                        // Record post-discard 10-card PBS for ApexValueNet!
                        if let (Some(info), Action::Disc { c, knock: false }) = (pre_info, act) {
                            let h10 = v.hand_mask ^ (1u64 << c);
                            let mut pm = 0u64;
                            for &pc in &v.pile {
                                pm |= 1u64 << pc;
                            }
                            pm |= 1u64 << c;
                            let mut s2 = extract_my_second_order(&v);
                            s2.my_known_taken_mask &= !(1u64 << c);
                            s2.just_discarded = Some(c);
                            let mut vx = [0.0f32; VALUE_IN];
                            extract_value_features(
                                h10,
                                pm,
                                info.stage,
                                v.stock_count,
                                v.score[0],
                                v.score[1],
                                v.dealer == v.me,
                                &info,
                                pre_nb.as_ref(),
                                &s2,
                                &prof,
                                &mut vx,
                            );
                            let legal_mask = if v.taken >= 0 {
                                v.hand_mask & !(1u64 << (v.taken as u8))
                            } else {
                                v.hand_mask
                            };
                            pending_vals.push(PendingVal {
                                p,
                                x: vx,
                                discarded_c: c,
                                legal_mask,
                                knock_adv: 0.0,
                                has_knock_adv: false,
                            });
                        }

                        if g.act(act).is_err() {
                            break;
                        }
                    }

                    if let Some(res) = g.result {
                        for pv in pending_vals {
                            let me = pv.p;
                            let my_sc = score[me as usize];
                            let opp_sc = score[(1 - me) as usize];
                            let wp = eq.outcome_equity(my_sc, opp_sc, dealer, me, &res) as f32;
                            let signed = if res.kind == ResultKind::Void {
                                0.0
                            } else if res.winner == me {
                                res.points as f32
                            } else {
                                -(res.points as f32)
                            };
                            let gin = if res.kind == ResultKind::Gin && res.winner == me {
                                1.0
                            } else {
                                0.0
                            };
                            let mut pp = [0.0f32; 52];
                            pp[pv.discarded_c as usize] = 1.0;
                            v_samples.push(ValueSample {
                                x: pv.x,
                                target_wp: wp,
                                target_pts: (signed / 40.0).clamp(-2.5, 2.5),
                                target_gin: gin,
                                target_knock_adv: pv.knock_adv,
                                has_knock_adv: pv.has_knock_adv,
                                has_policy: true,
                                policy_mask: pv.legal_mask,
                                policy_probs: pp,
                            });
                        }
                    }
                }
                (b_samples, v_samples)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut all_b = Vec::new();
    let mut all_v = Vec::new();
    for (mut b, mut v) in partials {
        all_b.append(&mut b);
        all_v.append(&mut v);
    }
    (all_b, all_v)
}

/// Generates TRUE Tier 3 ReBeL / CFR+ self-play data using the current champion search engine!
/// Records BOTH actual final outcomes AND ReBeL subgame values (`cfr_value`) AND exact CFR+ policies!
fn generate_rebel_selfplay_data(
    total_hands: usize,
    seed: u64,
    belief_net: Option<&Arc<Mlp>>,
    value_net: Option<&Arc<Mlp>>,
) -> (Vec<BeliefSample>, Vec<ValueSample>) {
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let eq = MatchEquity::global();

    let partials: Vec<(Vec<BeliefSample>, Vec<ValueSample>)> = thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..n_threads {
            let start = t * total_hands / n_threads;
            let end = (t + 1) * total_hands / n_threads;
            let bn = belief_net.cloned();
            let vn = value_net.cloned();
            handles.push(s.spawn(move || {
                let mut rng = Rng::from_seed(seed ^ ((t as u64).wrapping_mul(0x9e3779b97f4a7c15)));
                let mut b_samples = Vec::with_capacity((end - start) * 14);
                let mut v_samples = Vec::with_capacity((end - start) * 14);

                let mut cfg = SearchConfig::self_play_gen();
                cfg.belief_net_override = bn.clone();
                cfg.value_net_override = vn.clone();

                for h_idx in start..end {
                    let score = [((rng.gen_range(95)) as i32), ((rng.gen_range(95)) as i32)];
                    let dealer = (h_idx % 2) as u8;
                    let mut g = GameState::deal_random(&mut rng, dealer);
                    let prof = MatchOpponentProfile::default();
                    // 65% pure ReBeL self-play, 20% vs Original House, 10% vs PLUS, 5% vs ApexRollout
                    // for maximum anti-forgetting & cross-style robustness!
                    let opp_mode = h_idx % 20;

                    struct PendingReBel {
                        p: u8,
                        x: [f32; VALUE_IN],
                        rebel_wp: f32,
                        rebel_pts: f32,
                        knock_adv: f32,
                        has_knock_adv: bool,
                        policy_mask: u64,
                        policy_probs: [f32; 52],
                    }
                    let mut pending: Vec<PendingReBel> = Vec::with_capacity(24);

                    let mut guard = 0;
                    while g.phase != Phase::Over && guard < 180 {
                        guard += 1;
                        let p = g.turn;
                        let opp = 1 - p;
                        let v = g.view(p, score);

                        // Always record BeliefNet sample at every non-forced turn!
                        if matches!(g.phase, Phase::Draw | Phase::Disc) {
                            let info = PublicInfo::derive_analytical_only(&v, &prof);
                            let mut bx = [0.0f32; BELIEF_IN];
                            extract_belief_features(&v, &info, &prof, &mut bx);
                            let opp_mask = g.hands[opp as usize];
                            let opp_dw = deadwood_mask(opp_mask);
                            b_samples.push(BeliefSample {
                                x: bx,
                                unseen_mask: info.free_mask,
                                opp_mask,
                                danger_mask: ground_truth_danger_mask(opp_mask),
                                opp_dw_bin: dw_to_bin(opp_dw) as u8,
                                opp_dw,
                            });
                        }

                        let (act, search_res) = if p == 0 || opp_mode < 13 {
                            let res = search_best_move(&v, &prof, &cfg, rng.next_u64());
                            (res.best_action, Some(res))
                        } else if opp_mode < 17 {
                            (original_house_move(&v, &mut rng), None)
                        } else if opp_mode < 19 {
                            let st = FastState::from_view_and_world(&v, 0, &[]);
                            (plus_policy_action(&st), None)
                        } else {
                            let st = FastState::from_view_and_world(&v, 0, &[]);
                            let aw = ApexWeights::default();
                            (apex_rollout_action(&st, v.score[0], v.score[1], OppArchetype::AggressiveKnocker, &aw), None)
                        };

                        // Record ReBeL Value + CFR Policy targets on Disc turns played by our Search!
                        if let (Some(res), Action::Disc { c, knock: false }) = (search_res, act) {
                            let info = PublicInfo::derive_with_net(&v, &prof, bn.as_deref());
                            let h10 = v.hand_mask ^ (1u64 << c);
                            let mut pm = 0u64;
                            for &pc in &v.pile { pm |= 1u64 << pc; }
                            pm |= 1u64 << c;
                            let mut s2 = extract_my_second_order(&v);
                            s2.my_known_taken_mask &= !(1u64 << c);
                            s2.just_discarded = Some(c);
                            let mut vx = [0.0f32; VALUE_IN];
                            extract_value_features(
                                h10,
                                pm,
                                info.stage,
                                v.stock_count,
                                v.score[0],
                                v.score[1],
                                v.dealer == v.me,
                                &info,
                                info.neural.as_ref(),
                                &s2,
                                &prof,
                                &mut vx,
                            );

                            // Extract CFR+ policy target over discards + knock vs hold advantage!
                            let mut pp = [0.0f32; 52];
                            let mut psum = 0.0f32;
                            let mut best_k_wp = None;
                            let mut best_nk_wp = None;
                            let mut best_pts = 0.0f32;
                            for cand in &res.candidates {
                                if let Action::Disc { c: dc, knock } = cand.action {
                                    if knock {
                                        if best_k_wp.map_or(true, |b| cand.win_prob > b) {
                                            best_k_wp = Some(cand.win_prob);
                                        }
                                    } else {
                                        if best_nk_wp.map_or(true, |b| cand.win_prob > b) {
                                            best_nk_wp = Some(cand.win_prob);
                                        }
                                        pp[dc as usize] += cand.cfr_prob as f32;
                                        psum += cand.cfr_prob as f32;
                                    }
                                    if cand.action == act {
                                        best_pts = cand.expected_pts as f32;
                                    }
                                }
                            }
                            if psum > 1e-4 {
                                for x in &mut pp { *x /= psum; }
                            } else {
                                pp[c as usize] = 1.0;
                            }
                            let (has_ka, ka) = match (best_k_wp, best_nk_wp) {
                                (Some(kw), Some(nkw)) => (true, (kw - nkw).clamp(-1.0, 1.0) as f32),
                                _ => (false, 0.0),
                            };
                            let legal_mask = if v.taken >= 0 {
                                v.hand_mask & !(1u64 << (v.taken as u8))
                            } else {
                                v.hand_mask
                            };
                            pending.push(PendingReBel {
                                p,
                                x: vx,
                                rebel_wp: res.cfr_value.clamp(0.001, 0.999) as f32,
                                rebel_pts: (best_pts / 40.0).clamp(-2.5, 2.5),
                                knock_adv: ka,
                                has_knock_adv: has_ka,
                                policy_mask: legal_mask,
                                policy_probs: pp,
                            });
                        }

                        if g.act(act).is_err() {
                            break;
                        }
                    }

                    if let Some(res) = g.result {
                        for pv in pending {
                            let me = pv.p;
                            let my_sc = score[me as usize];
                            let opp_sc = score[(1 - me) as usize];
                            let true_wp = eq.outcome_equity(my_sc, opp_sc, dealer, me, &res) as f32;
                            let signed = if res.kind == ResultKind::Void {
                                0.0
                            } else if res.winner == me {
                                res.points as f32
                            } else {
                                -(res.points as f32)
                            };
                            let gin = if res.kind == ResultKind::Gin && res.winner == me {
                                1.0
                            } else {
                                0.0
                            };
                            // ReBeL TD(lambda) target: 55% ReBeL CFR subgame value + 45% true Monte Carlo outcome!
                            // Slashes target variance dramatically while staying grounded in true game scores!
                            let target_wp = 0.55 * pv.rebel_wp + 0.45 * true_wp;
                            let target_pts = 0.55 * pv.rebel_pts + 0.45 * (signed / 40.0).clamp(-2.5, 2.5);
                            v_samples.push(ValueSample {
                                x: pv.x,
                                target_wp,
                                target_pts,
                                target_gin: gin,
                                target_knock_adv: pv.knock_adv,
                                has_knock_adv: pv.has_knock_adv,
                                has_policy: true,
                                policy_mask: pv.policy_mask,
                                policy_probs: pv.policy_probs,
                            });
                        }
                    }
                }
                (b_samples, v_samples)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut all_b = Vec::new();
    let mut all_v = Vec::new();
    for (mut b, mut v) in partials {
        all_b.append(&mut b);
        all_v.append(&mut v);
    }
    (all_b, all_v)
}

fn eval_belief_val(net: &Mlp, val_slice: &[BeliefSample], batch_size: usize) -> (f64, f64, f64, f64, f64) {
    let mut hold_bce = 0.0f64;
    let mut hold_cnt = 0usize;
    let mut dang_bce = 0.0f64;
    let mut dang_cnt = 0usize;
    let mut bin_ce = 0.0f64;
    let mut dw_mae = 0.0f64;
    for chunk in val_slice.chunks(batch_size) {
        let bs = chunk.len();
        let mut vx = vec![0.0f32; bs * BELIEF_IN];
        for (bi, s) in chunk.iter().enumerate() {
            vx[bi * BELIEF_IN..(bi + 1) * BELIEF_IN].copy_from_slice(&s.x);
        }
        let out = net.forward_batch_infer(&vx, bs);
        for (bi, s) in chunk.iter().enumerate() {
            let row = &out[bi * BELIEF_OUT..(bi + 1) * BELIEF_OUT];
            let mut um = s.unseen_mask;
            while um != 0 {
                let c = um.trailing_zeros() as usize;
                um &= um - 1;
                let p = sigmoid(row[c]).clamp(1e-6, 1.0 - 1e-6) as f64;
                let y = if (s.opp_mask & (1u64 << c)) != 0 { 1.0 } else { 0.0 };
                hold_bce -= y * p.ln() + (1.0 - y) * (1.0 - p).ln();
                hold_cnt += 1;
            }
            for c in 0..52 {
                let p = sigmoid(row[52 + c]).clamp(1e-6, 1.0 - 1e-6) as f64;
                let y = if (s.danger_mask & (1u64 << c)) != 0 { 1.0 } else { 0.0 };
                dang_bce -= y * p.ln() + (1.0 - y) * (1.0 - p).ln();
                dang_cnt += 1;
            }
            let mut max_l = f32::NEG_INFINITY;
            for k in 0..DW_BINS { if row[104 + k] > max_l { max_l = row[104 + k]; } }
            let mut z = 0.0f64;
            for k in 0..DW_BINS { z += ((row[104 + k] - max_l) as f64).exp(); }
            let pt = (((row[104 + s.opp_dw_bin as usize] - max_l) as f64).exp() / z).max(1e-6);
            bin_ce -= pt.ln();
            dw_mae += ((row[116] * 60.0) - s.opp_dw as f32).abs() as f64;
        }
    }
    let vn = val_slice.len().max(1) as f64;
    let hb = hold_bce / hold_cnt.max(1) as f64;
    let db = dang_bce / dang_cnt.max(1) as f64;
    let bc = bin_ce / vn;
    let dm = dw_mae / vn;
    let composite = hb + 0.70 * db + 0.65 * bc + 0.02 * dm;
    (composite, hb, db, bc, dm)
}

/// Trains `BeliefNet` using AMX BLAS `cblas_sgemm` AdamW with residual dropout,
/// unleaked contiguous tail validation (64-sample guard gap), and best-checkpoint early stopping!
/// Returns best validation metrics: (hold_bce, danger_bce, dw_bin_ce, dw_mae).
fn train_belief_net(
    net: &mut Mlp,
    samples: &[BeliefSample],
    epochs: usize,
    batch_size: usize,
    lr_max: f32,
    drop_p: f32,
    wd: f32,
    seed: u64,
) -> (f64, f64, f64, f64) {
    let n = samples.len();
    if n < batch_size * 2 + 128 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let guard_gap = 64usize;
    let val_n = (n / 15).clamp(2048, 25_000).min(n / 4);
    let train_n = n - val_n - guard_gap;
    let val_slice = &samples[n - val_n..];

    let mut opt = AdamW::new(net);
    let mut rng = Rng::from_seed(seed);
    let mut indices: Vec<usize> = (0..train_n).collect();
    let total_steps = ((train_n / batch_size) * epochs).max(1);
    let mut step = 0usize;

    let mut bx = vec![0.0f32; batch_size * BELIEF_IN];
    let mut d_out = vec![0.0f32; batch_size * BELIEF_OUT];

    let mut best_net = net.clone();
    let mut best_val = eval_belief_val(net, val_slice, batch_size);
    let mut best_ep = 0usize;

    for ep in 0..epochs {
        rng.shuffle(&mut indices);
        let mut ep_loss = 0.0f64;
        let mut nb = 0usize;
        for chunk in indices.chunks_exact(batch_size) {
            for (bi, &idx) in chunk.iter().enumerate() {
                bx[bi * BELIEF_IN..(bi + 1) * BELIEF_IN].copy_from_slice(&samples[idx].x);
            }
            let (out, cache) = net.forward_batch_train_dropout(&bx, batch_size, drop_p, &mut rng);
            d_out.fill(0.0);
            let inv_b = 1.0 / (batch_size as f32);

            for (bi, &idx) in chunk.iter().enumerate() {
                let s = &samples[idx];
                let row = &out[bi * BELIEF_OUT..(bi + 1) * BELIEF_OUT];
                let drow = &mut d_out[bi * BELIEF_OUT..(bi + 1) * BELIEF_OUT];

                // 1. Masked BCE on 52 unseen cards for opponent hold probabilities
                let mut um = s.unseen_mask;
                let n_unseen = (um.count_ones().max(1)) as f32;
                let w_hold = 1.0 / n_unseen;
                while um != 0 {
                    let c = um.trailing_zeros() as usize;
                    um &= um - 1;
                    let p = sigmoid(row[c]);
                    let y = if (s.opp_mask & (1u64 << c)) != 0 { 1.0 } else { 0.0 };
                    drow[c] = (p - y) * w_hold * inv_b;
                    ep_loss += -((y * (p.max(1e-6)).ln() + (1.0 - y) * ((1.0 - p).max(1e-6)).ln()) as f64)
                        * (w_hold as f64);
                }

                // 2. BCE on 52-card meld danger
                let w_dang = 0.70 / 52.0;
                for c in 0..52 {
                    let p = sigmoid(row[52 + c]);
                    let y = if (s.danger_mask & (1u64 << c)) != 0 { 1.0 } else { 0.0 };
                    drow[52 + c] = (p - y) * w_dang * inv_b;
                }

                // 3. Softmax Cross-Entropy on 12 deadwood bins (weight 0.65 — critical for knock/undercut!)
                let mut max_l = f32::NEG_INFINITY;
                for k in 0..DW_BINS {
                    if row[104 + k] > max_l { max_l = row[104 + k]; }
                }
                let mut probs = [0.0f32; DW_BINS];
                let mut z = 0.0f32;
                for k in 0..DW_BINS {
                    let e = (row[104 + k] - max_l).exp();
                    probs[k] = e;
                    z += e;
                }
                let tbin = s.opp_dw_bin as usize;
                for k in 0..DW_BINS {
                    let pk = probs[k] / z.max(1e-9);
                    let y = if k == tbin { 1.0 } else { 0.0 };
                    drow[104 + k] = (pk - y) * 0.65 * inv_b;
                }
                ep_loss += -((probs[tbin] / z.max(1e-9)).max(1e-6).ln() as f64) * 0.65;

                // 4. Smooth Huber loss on scalar opp_dw / 60.0
                let diff = row[116] - (s.opp_dw as f32 / 60.0);
                let g_dw = if diff.abs() <= 0.25 {
                    diff
                } else {
                    0.25 * diff.signum()
                };
                drow[116] = g_dw * 1.2 * inv_b;
            }

            opt.zero_grad();
            net.backward_batch(&d_out, batch_size, &cache, &mut opt);

            // Warmup + cosine LR schedule
            step += 1;
            let prog = (step as f32) / (total_steps as f32);
            let lr = if prog < 0.06 {
                lr_max * (prog / 0.06)
            } else {
                let cp = (prog - 0.06) / 0.94;
                lr_max * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * cp).cos()))
            };
            opt.step_update(net, lr, wd, 2.0);
            nb += 1;
        }
        let v_cur = eval_belief_val(net, val_slice, batch_size);
        let improved = v_cur.0 < best_val.0;
        if improved {
            best_val = v_cur;
            best_net = net.clone();
            best_ep = ep + 1;
        }
        if ep == 0 || ep + 1 == epochs || (ep + 1) % 2 == 0 || improved {
            log_line(&format!(
                "  [BeliefNet] ep {}/{} train={:.4} val={:.4} (hold={:.4} bin={:.4} mae={:.2}){}",
                ep + 1,
                epochs,
                ep_loss / (nb * batch_size).max(1) as f64,
                v_cur.0,
                v_cur.1,
                v_cur.3,
                v_cur.4,
                if improved { " *" } else { "" }
            ));
        }
    }

    *net = best_net;
    log_line(&format!("  [BeliefNet] restored best val checkpoint from epoch {}", best_ep));
    (best_val.1, best_val.2, best_val.3, best_val.4)
}

fn eval_value_val(net: &Mlp, val_slice: &[ValueSample], batch_size: usize) -> (f64, f64, f64, f64) {
    let mut brier = 0.0f64;
    let mut wp_bce = 0.0f64;
    let mut pts_mae = 0.0f64;
    let mut pol_ce = 0.0f64;
    for chunk in val_slice.chunks(batch_size) {
        let bs = chunk.len();
        let mut vx = vec![0.0f32; bs * VALUE_IN];
        for (bi, s) in chunk.iter().enumerate() {
            vx[bi * VALUE_IN..(bi + 1) * VALUE_IN].copy_from_slice(&s.x);
        }
        let out = net.forward_batch_infer(&vx, bs);
        for (bi, s) in chunk.iter().enumerate() {
            let row = &out[bi * VALUE_OUT..(bi + 1) * VALUE_OUT];
            let wp = (sigmoid(row[0]) as f64).clamp(1e-6, 1.0 - 1e-6);
            let t = s.target_wp as f64;
            let d = wp - t;
            brier += d * d;
            wp_bce -= t * wp.ln() + (1.0 - t) * (1.0 - wp).ln();
            pts_mae += ((row[1] - s.target_pts) * 40.0).abs() as f64;
            if s.has_policy && s.policy_mask != 0 {
                let mut max_l = f32::NEG_INFINITY;
                let mut m = s.policy_mask;
                while m != 0 {
                    let c = m.trailing_zeros() as usize;
                    m &= m - 1;
                    if row[4 + c] > max_l { max_l = row[4 + c]; }
                }
                let mut z = 0.0f64;
                let mut m2 = s.policy_mask;
                while m2 != 0 {
                    let c = m2.trailing_zeros() as usize;
                    m2 &= m2 - 1;
                    z += ((row[4 + c] - max_l) as f64).exp();
                }
                let mut m3 = s.policy_mask;
                while m3 != 0 {
                    let c = m3.trailing_zeros() as usize;
                    m3 &= m3 - 1;
                    if s.policy_probs[c] > 0.0 {
                        let pc = (((row[4 + c] - max_l) as f64).exp() / z).max(1e-6);
                        pol_ce -= (s.policy_probs[c] as f64) * pc.ln();
                    }
                }
            }
        }
    }
    let vn = val_slice.len().max(1) as f64;
    let br = brier / vn;
    let pm = pts_mae / vn;
    let pc = pol_ce / vn;
    let composite = (wp_bce / vn) + 0.015 * pm;
    (composite, br, pm, pc)
}

/// Trains `ApexValueNet` using AMX BLAS AdamW with residual dropout,
/// unleaked contiguous tail validation (64-sample guard gap), and best-checkpoint early stopping!
/// Returns best validation metrics: (wp_brier, pts_mae, policy_ce).
fn train_value_net(
    net: &mut Mlp,
    samples: &[ValueSample],
    epochs: usize,
    batch_size: usize,
    lr_max: f32,
    drop_p: f32,
    wd: f32,
    seed: u64,
) -> (f64, f64, f64) {
    let n = samples.len();
    if n < batch_size * 2 + 128 {
        return (0.0, 0.0, 0.0);
    }
    let guard_gap = 64usize;
    let val_n = (n / 15).clamp(2048, 25_000).min(n / 4);
    let train_n = n - val_n - guard_gap;
    let val_slice = &samples[n - val_n..];

    let mut opt = AdamW::new(net);
    let mut rng = Rng::from_seed(seed);
    let mut indices: Vec<usize> = (0..train_n).collect();
    let total_steps = ((train_n / batch_size) * epochs).max(1);
    let mut step = 0usize;

    let mut bx = vec![0.0f32; batch_size * VALUE_IN];
    let mut d_out = vec![0.0f32; batch_size * VALUE_OUT];

    let mut best_net = net.clone();
    let mut best_val = eval_value_val(net, val_slice, batch_size);
    let mut best_ep = 0usize;

    for ep in 0..epochs {
        rng.shuffle(&mut indices);
        let mut ep_loss = 0.0f64;
        let mut nb = 0usize;
        for chunk in indices.chunks_exact(batch_size) {
            for (bi, &idx) in chunk.iter().enumerate() {
                bx[bi * VALUE_IN..(bi + 1) * VALUE_IN].copy_from_slice(&samples[idx].x);
            }
            let (out, cache) = net.forward_batch_train_dropout(&bx, batch_size, drop_p, &mut rng);
            d_out.fill(0.0);
            let inv_b = 1.0 / (batch_size as f32);

            for (bi, &idx) in chunk.iter().enumerate() {
                let s = &samples[idx];
                let row = &out[bi * VALUE_OUT..(bi + 1) * VALUE_OUT];
                let drow = &mut d_out[bi * VALUE_OUT..(bi + 1) * VALUE_OUT];

                // 1. Match Win Probability BCE (primary ReBeL objective!)
                let wp = sigmoid(row[0]);
                drow[0] = (wp - s.target_wp) * 1.4 * inv_b;
                ep_loss += -((s.target_wp * wp.max(1e-6).ln()
                    + (1.0 - s.target_wp) * (1.0 - wp).max(1e-6).ln()) as f64);

                // 2. Expected Signed Points / 40 Huber loss
                let pdiff = row[1] - s.target_pts;
                let pg = if pdiff.abs() <= 0.5 { pdiff } else { 0.5 * pdiff.signum() };
                drow[1] = pg * 0.9 * inv_b;

                // 3. Gin Probability BCE
                let gp = sigmoid(row[2]);
                drow[2] = (gp - s.target_gin) * 0.35 * inv_b;

                // 4. Knock vs Hold Advantage (when available from ReBeL search)
                if s.has_knock_adv {
                    let kd = row[3] - s.target_knock_adv;
                    drow[3] = kd.clamp(-0.5, 0.5) * 0.6 * inv_b;
                }

                // Focus 100% of ValueNet capacity on clean un-leaked V_match, V_pts, V_gin, and V_knock_adv!
                let _ = s.has_policy;
            }

            opt.zero_grad();
            net.backward_batch(&d_out, batch_size, &cache, &mut opt);

            step += 1;
            let prog = (step as f32) / (total_steps as f32);
            let lr = if prog < 0.06 {
                lr_max * (prog / 0.06)
            } else {
                let cp = (prog - 0.06) / 0.94;
                lr_max * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * cp).cos()))
            };
            opt.step_update(net, lr, wd, 2.0);
            nb += 1;
        }
        let v_cur = eval_value_val(net, val_slice, batch_size);
        let improved = v_cur.0 < best_val.0;
        if improved {
            best_val = v_cur;
            best_net = net.clone();
            best_ep = ep + 1;
        }
        if ep == 0 || ep + 1 == epochs || (ep + 1) % 2 == 0 || improved {
            log_line(&format!(
                "  [ValueNet]  ep {}/{} train_wp_bce={:.4} val={:.4} (brier={:.4} pts_mae={:.2}){}",
                ep + 1,
                epochs,
                ep_loss / (nb * batch_size).max(1) as f64,
                v_cur.0,
                v_cur.1,
                v_cur.2,
                if improved { " *" } else { "" }
            ));
        }
    }

    *net = best_net;
    log_line(&format!("  [ValueNet]  restored best val checkpoint from epoch {}", best_ep));
    (best_val.1, best_val.2, best_val.3)
}

/// Runs a parallel head-to-head full-100-point-match Gatekeeper series!
/// Returns (a_match_wins, b_match_wins, hands, net_pts_per_hand, se_pts, a_gins, b_gins, a_uc, b_uc).
fn run_gatekeeper(
    cfg_a: &SearchConfig,
    cfg_b_opt: Option<&SearchConfig>, // None => Original House (makeBot)!
    matches: usize,
    seed: u64,
) -> (usize, usize, usize, f64, f64, usize, usize, usize, usize) {
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(matches);

    let partials: Vec<(usize, usize, usize, i64, f64, usize, usize, usize, usize)> = thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..n_threads {
            let start = t * matches / n_threads;
            let end = (t + 1) * matches / n_threads;
            let ca = cfg_a.clone();
            let cb = cfg_b_opt.cloned();
            handles.push(s.spawn(move || {
                let mut rng = Rng::from_seed(seed ^ ((t as u64).wrapping_mul(0x9e3779b97f4a7c15)));
                let (mut aw, mut bw, mut hands, mut net, mut sq, mut ag, mut bg, mut au, mut bu) =
                    (0, 0, 0, 0i64, 0.0f64, 0, 0, 0, 0);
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
                                search_best_move(&v, &prof_a, &ca, rng.next_u64()).best_action
                            } else if let Some(ref c_b) = cb {
                                search_best_move(&v, &prof_b, c_b, rng.next_u64()).best_action
                            } else {
                                original_house_move(&v, &mut rng)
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
                            g.act(act).expect("legal move");
                        }
                        hands += 1;
                        let r = g.result.unwrap_or(gin_house::game::HandResult {
                            kind: ResultKind::Void,
                            winner: 0,
                            knocker: 0,
                            points: 0,
                            dw: [0, 0],
                        });
                        if r.kind != ResultKind::Void {
                            let signed = if r.winner == 0 { r.points } else { -r.points };
                            net += signed as i64;
                            sq += (signed as f64) * (signed as f64);
                            score[r.winner as usize] += r.points;
                            dealer = r.winner;
                            if r.winner == 0 {
                                if r.kind == ResultKind::Gin { ag += 1; }
                                if r.kind == ResultKind::Undercut { au += 1; }
                            } else {
                                if r.kind == ResultKind::Gin { bg += 1; }
                                if r.kind == ResultKind::Undercut { bu += 1; }
                            }
                            prof_a.hands_observed += 1;
                            prof_b.hands_observed += 1;
                            if r.knocker == 1 {
                                prof_a.total_opp_knocks += 1;
                                prof_a.sum_opp_knock_dw += r.dw[1] as u32;
                                if r.kind == ResultKind::Gin { prof_a.total_opp_gins += 1; }
                            } else {
                                prof_b.total_opp_knocks += 1;
                                prof_b.sum_opp_knock_dw += r.dw[0] as u32;
                                if r.kind == ResultKind::Gin { prof_b.total_opp_gins += 1; }
                            }
                        }
                    }
                    if score[0] >= 100 { aw += 1; } else { bw += 1; }
                }
                (aw, bw, hands, net, sq, ag, bg, au, bu)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let (mut aw, mut bw, mut hands, mut net, mut sq, mut ag, mut bg, mut au, mut bu) =
        (0, 0, 0, 0i64, 0.0f64, 0, 0, 0, 0);
    for p in partials {
        aw += p.0; bw += p.1; hands += p.2; net += p.3; sq += p.4;
        ag += p.5; bg += p.6; au += p.7; bu += p.8;
    }
    let mean = net as f64 / hands.max(1) as f64;
    let var = (sq / hands.max(1) as f64 - mean * mean).max(0.0);
    let se = (var / hands.max(1) as f64).sqrt();
    (aw, bw, hands, mean, se, ag, bg, au, bu)
}

/// Exports raw binary training datasets for optional CUDA GPU co-training on DarkSoul PC!
fn export_dataset_bin(
    b_samples: &[BeliefSample],
    v_samples: &[ValueSample],
    dir: &str,
) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;
    // Belief file: [u32 n][for each: 560 f32 x, u64 unseen, u64 opp, u64 danger, u8 bin, u8 dw]
    let mut bf = BufWriter::new(File::create(format!("{}/belief_data.bin", dir))?);
    bf.write_all(&(b_samples.len() as u32).to_le_bytes())?;
    for s in b_samples {
        for &v in &s.x { bf.write_all(&v.to_le_bytes())?; }
        bf.write_all(&s.unseen_mask.to_le_bytes())?;
        bf.write_all(&s.opp_mask.to_le_bytes())?;
        bf.write_all(&s.danger_mask.to_le_bytes())?;
        bf.write_all(&[s.opp_dw_bin, s.opp_dw])?;
    }
    bf.flush()?;

    // Value file: [u32 n][for each: 432 f32 x, 4 f32 targets, u8 flags, u64 pol_mask, 52 f32 pol_probs]
    let mut vf = BufWriter::new(File::create(format!("{}/value_data.bin", dir))?);
    vf.write_all(&(v_samples.len() as u32).to_le_bytes())?;
    for s in v_samples {
        for &v in &s.x { vf.write_all(&v.to_le_bytes())?; }
        vf.write_all(&s.target_wp.to_le_bytes())?;
        vf.write_all(&s.target_pts.to_le_bytes())?;
        vf.write_all(&s.target_gin.to_le_bytes())?;
        vf.write_all(&s.target_knock_adv.to_le_bytes())?;
        let flags = (if s.has_knock_adv { 1u8 } else { 0u8 }) | (if s.has_policy { 2u8 } else { 0u8 });
        vf.write_all(&[flags])?;
        vf.write_all(&s.policy_mask.to_le_bytes())?;
        for &p in &s.policy_probs { vf.write_all(&p.to_le_bytes())?; }
    }
    vf.flush()?;
    Ok(())
}

fn arg_val(args: &[String], flag: &str, default: usize) -> usize {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            if let Ok(v) = args[i + 1].parse() {
                return v;
            }
        }
    }
    default
}

fn arg_str<'a>(args: &'a [String], flag: &str, default: &'a str) -> &'a str {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            return &args[i + 1];
        }
    }
    default
}

fn arg_f32(args: &[String], flag: &str, default: f32) -> f32 {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            if let Ok(v) = args[i + 1].parse() {
                return v;
            }
        }
    }
    default
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn load_ensemble_csv(csv: &str) -> Vec<Arc<Mlp>> {
    let mut nets = Vec::new();
    for raw in csv.split(',') {
        let p = raw.trim();
        if !p.is_empty() && Path::new(p).exists() {
            nets.push(Arc::new(Mlp::load(p).expect(&format!("load {}", p))));
        }
    }
    nets
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mode = arg_str(&args, "--mode", "full");
    let boot_hands = arg_val(&args, "--boot-hands", 120_000);
    let rebel_gens = arg_val(&args, "--gens", 6);
    let rebel_hands = arg_val(&args, "--rebel-hands", 8_000);
    let gate_matches = arg_val(&args, "--gate-matches", 288);
    let epochs = arg_val(&args, "--epochs", 8);
    let batch_size = arg_val(&args, "--batch", 512);
    let export_dir = arg_str(&args, "--export-dir", "");
    let wide = has_flag(&args, "--wide");
    let drop_p = arg_f32(&args, "--dropout", 0.08);
    let wd = arg_f32(&args, "--wd", 6e-4);
    let prefix = arg_str(&args, "--prefix", "");
    let seed_arg = arg_val(&args, "--seed", 2026001) as u64;

    let belief_apex_path = format!("models/belief_{}apex.bin", prefix);
    let value_apex_path = format!("models/value_{}apex.bin", prefix);

    fs::create_dir_all("models").ok();
    let t_start = Instant::now();
    log_line(&format!(
        "\n======================================================================\n\
         TIER 3 ReBeL / CFR+ SELF-PLAY TRAINING PIPELINE (mode={} wide={} drop={:.2} wd={:.1e} prefix='{}')\n\
         boot_hands={} | gens={} | rebel_hands/gen={} | gate_matches={} | epochs={}\n\
         ======================================================================",
        mode, wide, drop_p, wd, prefix, boot_hands, rebel_gens, rebel_hands, gate_matches, epochs
    ));

    // Arena mode: evaluate single models OR multi-model ensembles head-to-head or vs OrigHouse/Apex-v1!
    if mode == "arena" {
        let b_csv = arg_str(&args, "--beliefs", "models/belief_apex.bin");
        let v_csv = arg_str(&args, "--values", "models/value_apex.bin");
        let b_nets = load_ensemble_csv(b_csv);
        let v_nets = load_ensemble_csv(v_csv);
        let alpha = arg_f32(&args, "--alpha", 0.22) as f64;
        let cont = arg_f32(&args, "--cont", 0.012) as f64;
        let rn_exp = arg_f32(&args, "--rn", 0.55) as f64;
        let heavy = has_flag(&args, "--heavy");

        let mut cfg_a = if heavy {
            SearchConfig::tournament_heavy()
        } else {
            SearchConfig::tournament()
        };
        cfg_a.neural_value_blend = alpha;
        cfg_a.continue_edge = cont;
        cfg_a.rn_exponent = rn_exp;
        cfg_a.belief_ensemble_override = Some(b_nets);
        cfg_a.value_ensemble_override = Some(v_nets);

        let opp = arg_str(&args, "--opp", "orig");
        let b2_csv = arg_str(&args, "--beliefs-b", "");
        let v2_csv = arg_str(&args, "--values-b", "");
        let t0 = Instant::now();
        if !b2_csv.is_empty() || !v2_csv.is_empty() {
            let mut cfg_b = if heavy {
                SearchConfig::tournament_heavy()
            } else {
                SearchConfig::tournament()
            };
            cfg_b.belief_ensemble_override = Some(load_ensemble_csv(b2_csv));
            cfg_b.value_ensemble_override = Some(load_ensemble_csv(v2_csv));
            let (aw, bw, h, mean, se, ag, bg, au, bu) =
                run_gatekeeper(&cfg_a, Some(&cfg_b), gate_matches, seed_arg);
            log_line(&format!(
                "[Arena H2H] ({}+{}) vs ({}+{}): {}-{} ({:.1}%) | {}h | {:+.2}±{:.2} pts/h (z={:+.2}) | Gin {}:{} | UC {}:{} [{:.1}s]",
                b_csv, v_csv, b2_csv, v2_csv, aw, bw, 100.0 * aw as f64 / (aw + bw).max(1) as f64,
                h, mean, se, mean / se.max(1e-9), ag, bg, au, bu, t0.elapsed().as_secs_f64()
            ));
        } else if opp == "v1" {
            let v1 = SearchConfig::v1_baseline();
            let (aw, bw, h, mean, se, ag, bg, au, bu) =
                run_gatekeeper(&cfg_a, Some(&v1), gate_matches, seed_arg);
            log_line(&format!(
                "[Arena vs Apex-v1] ({}+{}) [a={:.2} c={:.3} rn={:.2}]: {}-{} ({:.1}%) | {}h | {:+.2}±{:.2} pts/h (z={:+.2}) | Gin {}:{} | UC {}:{} [{:.1}s]",
                b_csv, v_csv, alpha, cont, rn_exp, aw, bw, 100.0 * aw as f64 / (aw + bw).max(1) as f64,
                h, mean, se, mean / se.max(1e-9), ag, bg, au, bu, t0.elapsed().as_secs_f64()
            ));
        } else {
            let (aw, bw, h, mean, se, ag, bg, au, bu) =
                run_gatekeeper(&cfg_a, None, gate_matches, seed_arg);
            log_line(&format!(
                "[Arena vs OrigHouse] ({}+{}) [a={:.2} c={:.3} rn={:.2}]: {}-{} ({:.1}%) | {}h | {:+.2}±{:.2} pts/h (z={:+.2}) | Gin {}:{} | UC {}:{} [{:.1}s]",
                b_csv, v_csv, alpha, cont, rn_exp, aw, bw, 100.0 * aw as f64 / (aw + bw).max(1) as f64,
                h, mean, se, mean / se.max(1e-9), ag, bg, au, bu, t0.elapsed().as_secs_f64()
            ));
        }
        return;
    }

    // Hyperparameter sweep mode for neural_value_blend, continue_edge, and rn_exponent!
    if mode == "sweep" {
        let b_csv = arg_str(&args, "--beliefs", "models/belief_apex.bin");
        let v_csv = arg_str(&args, "--values", "models/value_apex.bin");
        let b_nets = load_ensemble_csv(b_csv);
        let v_nets = load_ensemble_csv(v_csv);
        let grid: Vec<(f64, f64, f64)> = vec![
            (0.18, 0.012, 0.55),
            (0.22, 0.012, 0.55),
            (0.30, 0.012, 0.55),
            (0.38, 0.012, 0.55),
            (0.22, 0.012, 0.75),
            (0.30, 0.012, 0.75),
            (0.22, 0.018, 0.55),
            (0.30, 0.018, 0.70),
        ];
        for (a, c, rn) in grid {
            let mut cfg = SearchConfig::tournament();
            cfg.neural_value_blend = a;
            cfg.continue_edge = c;
            cfg.rn_exponent = rn;
            cfg.belief_ensemble_override = Some(b_nets.clone());
            cfg.value_ensemble_override = Some(v_nets.clone());
            let t0 = Instant::now();
            let (aw, bw, h, mean, se, ag, bg, au, bu) = run_gatekeeper(&cfg, None, gate_matches, seed_arg);
            log_line(&format!(
                "[Sweep a={:.2} c={:.3} rn={:.2}] vs OrigHouse: {}-{} ({:.1}%) | {}h | {:+.2}±{:.2} (z={:+.2}) | Gin {}:{} | UC {}:{} [{:.1}s]",
                a, c, rn, aw, bw, 100.0 * aw as f64 / (aw + bw).max(1) as f64, h, mean, se, mean / se.max(1e-9), ag, bg, au, bu, t0.elapsed().as_secs_f64()
            ));
        }
        return;
    }

    // Export ReBeL self-play dataset for external GPU co-training (e.g. DarkSoul RTX 4080!)
    if mode == "export-rebel" {
        let out_d = if export_dir.is_empty() { "data_export" } else { export_dir };
        let b_path = arg_str(&args, "--belief", "models/belief_apex.bin");
        let v_path = arg_str(&args, "--value", "models/value_apex.bin");
        let bnet = Path::new(b_path).exists().then(|| Arc::new(Mlp::load(b_path).unwrap()));
        let vnet = Path::new(v_path).exists().then(|| Arc::new(Mlp::load(v_path).unwrap()));
        let t0 = Instant::now();
        let (b_s, v_s) = generate_rebel_selfplay_data(rebel_hands, seed_arg, bnet.as_ref(), vnet.as_ref());
        export_dataset_bin(&b_s, &v_s, out_d).expect("export rebel dataset");
        log_line(&format!(
            "[export-rebel] {} hands -> {} belief & {} value samples written to {}/ in {:.1}s",
            rebel_hands, b_s.len(), v_s.len(), out_d, t0.elapsed().as_secs_f64()
        ));
        return;
    }

    // Export bootstrap dataset using optional existing BeliefNet for neural-PBS ValueNet features!
    if mode == "export-boot" {
        let out_d = if export_dir.is_empty() { "data_export" } else { export_dir };
        let b_path = arg_str(&args, "--belief", "models/belief_apex.bin");
        let bnet = Path::new(b_path).exists().then(|| Arc::new(Mlp::load(b_path).unwrap()));
        let t0 = Instant::now();
        let (b_s, v_s) = generate_bootstrap_data(boot_hands, seed_arg, bnet.as_ref());
        export_dataset_bin(&b_s, &v_s, out_d).expect("export boot dataset");
        log_line(&format!(
            "[export-boot] {} hands -> {} belief & {} value samples written to {}/ in {:.1}s",
            boot_hands, b_s.len(), v_s.len(), out_d, t0.elapsed().as_secs_f64()
        ));
        return;
    }

    // Component ablation verifier: checks each Tier 3 pillar against Original House!
    if mode == "ablate" {
        let bnet = Path::new(&belief_apex_path).exists().then(|| Arc::new(Mlp::load(&belief_apex_path).unwrap()));
        let vnet = Path::new(&value_apex_path).exists().then(|| Arc::new(Mlp::load(&value_apex_path).unwrap()));

        let configs: Vec<(&str, SearchConfig)> = vec![
            ("Apex-v1 (baseline)", SearchConfig::v1_baseline()),
            ("+Endgame only", SearchConfig { use_endgame: true, ..SearchConfig::v1_baseline() }),
            ("+BeliefNet (Radon-Nikodym)", SearchConfig {
                use_neural: true, use_endgame: true, neural_value_blend: 0.0, rn_exponent: 0.55,
                belief_net_override: bnet.clone(), value_net_override: None, ..SearchConfig::v1_baseline()
            }),
            ("+BeliefNet + ValueNet (alpha=0.22)", SearchConfig {
                use_neural: true, use_endgame: true, neural_value_blend: 0.22, rn_exponent: 0.55,
                belief_net_override: bnet.clone(), value_net_override: vnet.clone(), ..SearchConfig::v1_baseline()
            }),
            ("Full Tier 3 (+Safe CFR+)", SearchConfig {
                use_neural: true, use_endgame: true, use_cfr: true, neural_value_blend: 0.22, rn_exponent: 0.55,
                belief_net_override: bnet, value_net_override: vnet, ..SearchConfig::v1_baseline()
            }),
        ];
        for (name, c) in configs {
            let t0 = Instant::now();
            let (aw, bw, h, mean, se, ag, bg, au, bu) = run_gatekeeper(&c, None, gate_matches, 2026999);
            log_line(&format!(
                "[Ablation] {:36} vs OrigHouse: {:3}-{:3} ({:5.1}%) | {:4}h | {:+.2}±{:.2} (z={:+.2}) | Gin {:3}:{:3} | UC {:2}:{:2} [{:.1}s]",
                name, aw, bw, 100.0 * aw as f64 / (aw + bw).max(1) as f64, h, mean, se, mean / se.max(1e-9), ag, bg, au, bu, t0.elapsed().as_secs_f64()
            ));
        }
        return;
    }

    // Gatekeeper-only mode for evaluating arbitrary saved models!
    if mode == "gatekeeper" {
        let b_path = arg_str(&args, "--belief", &belief_apex_path);
        let v_path = arg_str(&args, "--value", &value_apex_path);
        let bnet = Path::new(b_path).exists().then(|| Arc::new(Mlp::load(b_path).unwrap()));
        let vnet = Path::new(v_path).exists().then(|| Arc::new(Mlp::load(v_path).unwrap()));
        let mut tier3 = SearchConfig::tournament();
        tier3.belief_net_override = bnet;
        tier3.value_net_override = vnet;

        let t0 = Instant::now();
        let (aw, bw, h, mean, se, ag, bg, au, bu) = run_gatekeeper(&tier3, None, gate_matches, seed_arg);
        log_line(&format!(
            "[Gatekeeper] Tier3 ({}+{}) vs Original House: {}-{} ({:.1}%) | {} hands | {:+.2}±{:.2} pts/h (z={:+.2}) | Gins {}:{} | UC {}:{} [{:.1}s]",
            b_path, v_path, aw, bw, 100.0 * aw as f64 / (aw + bw) as f64, h, mean, se, mean / se.max(1e-9), ag, bg, au, bu, t0.elapsed().as_secs_f64()
        ));

        let v1 = SearchConfig::v1_baseline();
        let t1 = Instant::now();
        let (aw2, bw2, h2, mean2, se2, ag2, bg2, au2, bu2) = run_gatekeeper(&tier3, Some(&v1), gate_matches, seed_arg + 1);
        log_line(&format!(
            "[Gatekeeper] Tier3 vs Apex-v1 (non-neural): {}-{} ({:.1}%) | {} hands | {:+.2}±{:.2} pts/h (z={:+.2}) | Gins {}:{} | UC {}:{} [{:.1}s]",
            aw2, bw2, 100.0 * aw2 as f64 / (aw2 + bw2) as f64, h2, mean2, se2, mean2 / se2.max(1e-9), ag2, bg2, au2, bu2, t1.elapsed().as_secs_f64()
        ));
        return;
    }

    // Step 1: Load existing or initialize Gen-0 networks!
    let mut rng = Rng::from_seed(0x7133_2026_1207 ^ (if wide { 0xCAFE_BABE } else { 0 }));
    let mut champ_belief = if Path::new(&belief_apex_path).exists() && mode != "bootstrap" && mode != "full" {
        log_line(&format!("Loaded existing {} as starting champion.", belief_apex_path));
        Mlp::load(&belief_apex_path).unwrap()
    } else if wide {
        let m = new_belief_net_wide(&mut rng);
        log_line(&format!("Initialized WIDE BeliefNet ({} params)", m.param_count()));
        m
    } else {
        new_belief_net(&mut rng)
    };
    let mut champ_value = if Path::new(&value_apex_path).exists() && mode != "bootstrap" && mode != "full" {
        log_line(&format!("Loaded existing {} as starting champion.", value_apex_path));
        Mlp::load(&value_apex_path).unwrap()
    } else if wide {
        let m = new_value_net_wide(&mut rng);
        log_line(&format!("Initialized WIDE ValueNet ({} params)", m.param_count()));
        m
    } else {
        new_value_net(&mut rng)
    };

    // Keep sliding replay buffer across generations!
    let mut replay_b: Vec<BeliefSample> = Vec::new();
    let mut replay_v: Vec<ValueSample> = Vec::new();
    let max_replay = 1_600_000usize;

    // Optional rebel-only mode: starts from already-trained champion checkpoints
    if mode == "rebel" {
        let bn_arc = Arc::new(champ_belief.clone());
        let t0 = Instant::now();
        let (b_seed, v_seed) = generate_bootstrap_data(60_000, 100_777, Some(&bn_arc));
        replay_b.extend(b_seed.into_iter().take(250_000));
        replay_v.extend(v_seed.into_iter().take(250_000));
        log_line(&format!(
            "[rebel resume] Seeded replay buffer ({} belief, {} value) in {:.1}s",
            replay_b.len(), replay_v.len(), t0.elapsed().as_secs_f64()
        ));
        let mut cfg_g0 = SearchConfig::tournament();
        cfg_g0.belief_net_override = Some(bn_arc);
        cfg_g0.value_net_override = Some(Arc::new(champ_value.clone()));
        let tg = Instant::now();
        let (aw, bw, h, mean, se, ag, bg, au, bu) = run_gatekeeper(&cfg_g0, None, gate_matches, 4001);
        log_line(&format!(
            "[Gen 0 Gatekeeper] vs Original House: {}-{} ({:.1}%) | {} hands | {:+.2}±{:.2} pts/h (z={:+.2}) | Gins {}:{} | UC {}:{} [{:.1}s]",
            aw, bw, 100.0 * aw as f64 / (aw + bw).max(1) as f64, h, mean, se, mean / se.max(1e-9), ag, bg, au, bu, tg.elapsed().as_secs_f64()
        ));
    }

    // Gen 0: Massive Bootstrap Training (or Export Shards for DarkSoul GPU!)
    if mode == "full" || mode == "bootstrap" || mode == "export" {
        let t0 = Instant::now();
        log_line(&format!("\n--- GEN 0: Generating {} diverse bootstrap hands across all cores ---", boot_hands));
        let (mut b0, mut v0) = generate_bootstrap_data(boot_hands, 100_001 ^ (if wide { 0x55AA } else { 0 }), None);
        log_line(&format!(
            "Generated {} belief samples & {} value samples in {:.1}s",
            b0.len(),
            v0.len(),
            t0.elapsed().as_secs_f64()
        ));

        if !export_dir.is_empty() || mode == "export" {
            let out_d = if export_dir.is_empty() { "data_export" } else { export_dir };
            export_dataset_bin(&b0, &v0, out_d).expect("export dataset");
            log_line(&format!("Exported binary training dataset to {}/", out_d));
            if mode == "export" {
                return;
            }
        }

        // Train Gen-0 BeliefNet first so ValueNet can use neural beliefs on subsequent gens!
        let tb = Instant::now();
        let (hbce, dbce, bce, dmae) = train_belief_net(&mut champ_belief, &b0, epochs, batch_size, 1.4e-3, drop_p, wd, 2001);
        log_line(&format!(
            "[Gen 0 BeliefNet] val hold_bce={:.4} danger_bce={:.4} dw_bin_ce={:.4} dw_mae={:.2} pts [{:.1}s]",
            hbce, dbce, bce, dmae, tb.elapsed().as_secs_f64()
        ));
        champ_belief.save(format!("models/belief_{}gen0.bin", prefix)).unwrap();
        champ_belief.save(&belief_apex_path).unwrap();

        // Regenerate ValueNet bootstrap features WITH trained Gen-0 BeliefNet features!
        let t_vgen = Instant::now();
        let bn_arc = Arc::new(champ_belief.clone());
        let (b0_extra, v0_neural) = generate_bootstrap_data(boot_hands / 2, 100_099 ^ (if wide { 0x55AA } else { 0 }), Some(&bn_arc));
        log_line(&format!(
            "Generated {} neural-PBS value samples in {:.1}s",
            v0_neural.len(),
            t_vgen.elapsed().as_secs_f64()
        ));
        let tv = Instant::now();
        let (brier, pmae, pce) = train_value_net(&mut champ_value, &v0_neural, epochs, batch_size, 1.2e-3, drop_p, wd, 3001);
        log_line(&format!(
            "[Gen 0 ValueNet]  val wp_brier={:.4} pts_mae={:.2} policy_ce={:.4} [{:.1}s]",
            brier, pmae, pce, tv.elapsed().as_secs_f64()
        ));
        champ_value.save(format!("models/value_{}gen0.bin", prefix)).unwrap();
        champ_value.save(&value_apex_path).unwrap();

        // Seed sliding replay buffer with a portion of Gen-0 data
        b0.truncate(250_000);
        replay_b.append(&mut b0);
        replay_b.extend(b0_extra.into_iter().take(150_000));
        v0.truncate(100_000);
        replay_v.extend(v0_neural.into_iter().take(300_000));

        // Benchmark Gen 0 vs Original House!
        let mut cfg_g0 = SearchConfig::tournament();
        cfg_g0.belief_net_override = Some(Arc::new(champ_belief.clone()));
        cfg_g0.value_net_override = Some(Arc::new(champ_value.clone()));
        let tg = Instant::now();
        let (aw, bw, h, mean, se, ag, bg, au, bu) = run_gatekeeper(&cfg_g0, None, gate_matches, 4001);
        log_line(&format!(
            "[Gen 0 Gatekeeper] vs Original House: {}-{} ({:.1}%) | {} hands | {:+.2}±{:.2} pts/h (z={:+.2}) | Gins {}:{} | UC {}:{} [{:.1}s]",
            aw, bw, 100.0 * aw as f64 / (aw + bw) as f64, h, mean, se, mean / se.max(1e-9), ag, bg, au, bu, tg.elapsed().as_secs_f64()
        ));

        if mode == "bootstrap" {
            return;
        }
    }

    // Step 2: Iterative ReBeL / CFR+ Self-Play Generations (Gen 1 -> Gen N)!
    for gen in 1..=rebel_gens {
        let t_gen = Instant::now();
        log_line(&format!(
            "\n==================== REBEL SELF-PLAY GENERATION {} ====================",
            gen
        ));

        let bn_arc = Arc::new(champ_belief.clone());
        let vn_arc = Arc::new(champ_value.clone());

        let (mut new_b, mut new_v) = generate_rebel_selfplay_data(
            rebel_hands,
            500_000 + (gen as u64) * 7919 + if wide { 1_000_000 } else { 0 },
            Some(&bn_arc),
            Some(&vn_arc),
        );
        log_line(&format!(
            "[Gen {}] ReBeL/CFR self-play generated {} belief & {} value/policy samples in {:.1}s",
            gen,
            new_b.len(),
            new_v.len(),
            t_gen.elapsed().as_secs_f64()
        ));

        // Push into sliding replay buffer (keeping newest data freshest!)
        replay_b.append(&mut new_b);
        if replay_b.len() > max_replay {
            let drain = replay_b.len() - max_replay;
            replay_b.drain(0..drain);
        }
        replay_v.append(&mut new_v);
        if replay_v.len() > max_replay {
            let drain = replay_v.len() - max_replay;
            replay_v.drain(0..drain);
        }

        // Train candidate BeliefNet & ValueNet warm-started from champion (with early stopping + dropout!)
        let mut cand_belief = champ_belief.clone();
        let mut cand_value = champ_value.clone();
        let gen_lr = 6.5e-4 * (0.88f32).powi((gen - 1) as i32);

        let tb = Instant::now();
        let (hbce, dbce, bce, dmae) = train_belief_net(
            &mut cand_belief,
            &replay_b,
            epochs.min(8),
            batch_size,
            gen_lr,
            drop_p,
            wd,
            7000 + gen as u64 * 31,
        );
        log_line(&format!(
            "[Gen {} Cand BeliefNet] val hold_bce={:.4} danger_bce={:.4} dw_bin_ce={:.4} dw_mae={:.2} [{:.1}s]",
            gen, hbce, dbce, bce, dmae, tb.elapsed().as_secs_f64()
        ));

        let tv = Instant::now();
        let (brier, pmae, pce) = train_value_net(
            &mut cand_value,
            &replay_v,
            epochs.min(8),
            batch_size,
            gen_lr,
            drop_p,
            wd,
            9000 + gen as u64 * 37,
        );
        log_line(&format!(
            "[Gen {} Cand ValueNet]  val wp_brier={:.4} pts_mae={:.2} policy_ce={:.4} [{:.1}s]",
            gen, brier, pmae, pce, tv.elapsed().as_secs_f64()
        ));

        cand_belief.save(format!("models/belief_{}gen{}.bin", prefix, gen)).unwrap();
        cand_value.save(format!("models/value_{}gen{}.bin", prefix, gen)).unwrap();

        // Automated Gatekeeper: Candidate vs Current Champion!
        let mut cfg_cand = SearchConfig::tournament();
        cfg_cand.belief_net_override = Some(Arc::new(cand_belief.clone()));
        cfg_cand.value_net_override = Some(Arc::new(cand_value.clone()));

        let mut cfg_champ = SearchConfig::tournament();
        cfg_champ.belief_net_override = Some(bn_arc);
        cfg_champ.value_net_override = Some(vn_arc);

        let tg = Instant::now();
        let (cw, lw, ch, cmean, cse, cg, lg, cu, lu) =
            run_gatekeeper(&cfg_cand, Some(&cfg_champ), gate_matches, 80_000 + gen as u64 * 101);
        let c_wr = 100.0 * cw as f64 / (cw + lw).max(1) as f64;
        log_line(&format!(
            "[Gen {} Gatekeeper] Cand vs Champ: {}-{} ({:.1}%) | {} hands | {:+.2}±{:.2} pts/h (z={:+.2}) | Gins {}:{} | UC {}:{} [{:.1}s]",
            gen, cw, lw, c_wr, ch, cmean, cse, cmean / cse.max(1e-9), cg, lg, cu, lu, tg.elapsed().as_secs_f64()
        ));

        if cw >= lw && cmean >= -0.10 {
            log_line(&format!("*** PROMOTED GEN {} TO NEW CHAMPION! ***", gen));
            champ_belief = cand_belief;
            champ_value = cand_value;
            champ_belief.save(&belief_apex_path).unwrap();
            champ_value.save(&value_apex_path).unwrap();
        } else {
            log_line(&format!("(Kept previous champion — Gen {} saved for inspection)", gen));
        }

        // Also track absolute strength vs Original House every generation!
        let mut cfg_best = SearchConfig::tournament();
        cfg_best.belief_net_override = Some(Arc::new(champ_belief.clone()));
        cfg_best.value_net_override = Some(Arc::new(champ_value.clone()));
        let (ow, ol, oh, omean, ose, og, olg, ou, olu) =
            run_gatekeeper(&cfg_best, None, gate_matches, 90_000 + gen as u64 * 103);
        log_line(&format!(
            "[Gen {} Champion vs Original House]: {}-{} ({:.1}%) | {} hands | {:+.2}±{:.2} pts/h (z={:+.2}) | Gins {}:{} | UC {}:{}",
            gen, ow, ol, 100.0 * ow as f64 / (ow + ol).max(1) as f64, oh, omean, ose, omean / ose.max(1e-9), og, olg, ou, olu
        ));
    }

    log_line(&format!(
        "\n=== TIER 3 TRAINING COMPLETE in {:.1} minutes! ===",
        t_start.elapsed().as_secs_f64() / 60.0
    ));
}
