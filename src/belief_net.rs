//! Sequence-Aware Neural Opponent Belief & Card-Danger Network (`BeliefNet`).
//! Takes the full public game trajectory (hand, pile, known takes, recency-bucketed discards
//! and declines, meld-partner evidence, rank/suit patterns, match score, and opponent profile)
//! and predicts:
//!   - 52 per-card opponent hold probabilities P(opp holds c)
//!   - 52 per-card meld danger probabilities P(c melds with opp hand)
//!   - 12-bin opponent deadwood distribution P(opp_dw in bucket k)
//!   - Expected opponent deadwood scalar E[opp_dw]

use std::path::Path;
use std::sync::{Arc, OnceLock, RwLock};

use crate::belief::{partner_pairs, MatchOpponentProfile, PublicInfo};
use crate::cards::{card_pts, Rng};
use crate::game::{LogKind, PlayerView};
use crate::nn::{sigmoid, Mlp};

pub const BELIEF_IN: usize = 560;
pub const BELIEF_OUT: usize = 117; // 52 hold + 52 danger + 12 dw_bins + 1 exp_dw
pub const DW_BINS: usize = 12;

/// Maps an opponent's deadwood `0..=100` to one of 12 fine-grained bins
/// (ultra-high resolution in the critical 0..10 knock/undercut zone!).
#[inline]
pub fn dw_to_bin(dw: u8) -> usize {
    match dw {
        0 => 0,
        1..=2 => 1,
        3..=4 => 2,
        5..=6 => 3,
        7..=8 => 4,
        9..=10 => 5,
        11..=15 => 6,
        16..=20 => 7,
        21..=28 => 8,
        29..=38 => 9,
        39..=50 => 10,
        _ => 11,
    }
}

/// Output prediction of `BeliefNet` for a single decision state.
#[derive(Clone, Debug)]
pub struct NeuralBeliefPred {
    pub hold_prob: [f64; 52],
    pub card_danger: [f64; 52],
    pub dw_dist: [f64; DW_BINS],
    pub est_dw: f64,
    pub p_le10: f64,
}

/// Global hot-swappable `BeliefNet` (single model OR cross-machine ensemble!).
static GLOBAL_BELIEF_NETS: OnceLock<RwLock<Vec<Arc<Mlp>>>> = OnceLock::new();

fn belief_cell() -> &'static RwLock<Vec<Arc<Mlp>>> {
    GLOBAL_BELIEF_NETS.get_or_init(|| RwLock::new(Vec::new()))
}

pub fn set_global_belief_net(net: Option<Arc<Mlp>>) {
    if let Ok(mut g) = belief_cell().write() {
        g.clear();
        if let Some(n) = net {
            g.push(n);
        }
    }
}

pub fn set_global_belief_ensemble(nets: Vec<Arc<Mlp>>) {
    if let Ok(mut g) = belief_cell().write() {
        *g = nets;
    }
}

pub fn get_global_belief_net() -> Option<Arc<Mlp>> {
    belief_cell().read().ok().and_then(|g| g.first().cloned())
}

pub fn get_global_belief_ensemble() -> Vec<Arc<Mlp>> {
    belief_cell().read().map(|g| g.clone()).unwrap_or_default()
}

pub fn load_global_belief_net<P: AsRef<Path>>(path: P) -> std::io::Result<Arc<Mlp>> {
    let mlp = Arc::new(Mlp::load(path)?);
    set_global_belief_net(Some(mlp.clone()));
    Ok(mlp)
}

pub fn new_belief_net(rng: &mut Rng) -> Mlp {
    Mlp::new(&[BELIEF_IN, 384, 384, 256, BELIEF_OUT], rng)
}

pub fn new_belief_net_wide(rng: &mut Rng) -> Mlp {
    Mlp::new(&[BELIEF_IN, 512, 512, 512, 256, BELIEF_OUT], rng)
}

/// Projects any match score pair `(my_score, opp_score)` to target `target_score`
/// into in-distribution 100-point neural feature coordinates while preserving late-match urgency.
#[inline]
pub fn effective_100_scores(my_score: i32, opp_score: i32, target_score: i32) -> (i32, i32) {
    if target_score <= 100 {
        return (my_score, opp_score);
    }
    let target = target_score.max(100);
    let rem_my = (target - my_score).max(0);
    let rem_opp = (target - opp_score).max(0);
    let rem_min = rem_my.min(rem_opp);
    if rem_min <= 80 {
        ((100 - rem_my).clamp(0, 100), (100 - rem_opp).clamp(0, 100))
    } else {
        let scale = 100.0 / (target as f32);
        (
            ((my_score as f32) * scale).round().clamp(0.0, 80.0) as i32,
            ((opp_score as f32) * scale).round().clamp(0.0, 80.0) as i32,
        )
    }
}

/// Extracts the 560-dimensional sequence-aware feature vector strictly from public info + my hand.
pub fn extract_belief_features(
    v: &PlayerView,
    info: &PublicInfo,
    profile: &MatchOpponentProfile,
    out: &mut [f32; BELIEF_IN],
) {
    out.fill(0.0);

    // [0..52] My hand bitmask
    for &c in &v.hand {
        out[c as usize] = 1.0;
    }
    // [52..104] Discard pile bitmask
    for &c in &v.pile {
        out[52 + c as usize] = 1.0;
    }
    // [104..156] Opponent's KNOWN held taken cards
    for &c in &info.known_opp {
        out[104 + c as usize] = 1.0;
    }

    // [156..312] Recency-bucketed opponent discards: recent (<=4), mid (5..10), old (>10)
    let mut disc_rank_cnt = [0.0f32; 13];
    let mut disc_suit_cnt = [0.0f32; 4];
    let mut recent_disc_pts_sum = 0.0f32;
    let mut recent_disc_cnt = 0.0f32;
    let mut min_disc_pts = 10.0f32;

    for td in &info.opp_discs {
        let age = info.log_len.saturating_sub(td.log_idx);
        let c = td.c as usize;
        if age <= 4 {
            out[156 + c] = 1.0;
            recent_disc_pts_sum += card_pts(td.c) as f32;
            recent_disc_cnt += 1.0;
        } else if age <= 10 {
            out[208 + c] = 1.0;
        } else {
            out[260 + c] = 1.0;
        }
        disc_rank_cnt[c % 13] += 1.0;
        disc_suit_cnt[c / 13] += 1.0;
        min_disc_pts = min_disc_pts.min(card_pts(td.c) as f32);
    }

    // [312..416] Recency-bucketed opponent declined upcards: recent (<=4), older (>4)
    for td in &info.opp_declined {
        let age = info.log_len.saturating_sub(td.log_idx);
        let c = td.c as usize;
        if age <= 4 {
            out[312 + c] = 1.0;
        } else {
            out[364 + c] = 1.0;
        }
    }

    // [416..468] Structural meld-partner evidence with opponent's known takes!
    let avail_mask = info.free_mask | info.known_opp_mask;
    let mut pairs = [[0u8; 2]; 12];
    let mut take_suit_cnt = [0.0f32; 4];
    for &p in &info.known_opp {
        take_suit_cnt[(p / 13) as usize] += 1.0;
        let np = partner_pairs(p, avail_mask, &mut pairs);
        if np == 0 {
            continue;
        }
        let inv = 1.0 / (np as f32).sqrt();
        for k in 0..np {
            let [a, b] = pairs[k];
            out[416 + a as usize] += inv;
            out[416 + b as usize] += inv;
        }
    }

    // [468..520] Analytical hold_prob prior + sequential recency trace!
    // Gives the neural network both exact sequence recency AND analytical Bayesian features as skip signal.
    let mut opp_last_take: Option<u8> = None;
    for (idx, e) in v.log.iter().enumerate() {
        if e.p == info.opp {
            if let LogKind::Take(c) = e.kind {
                opp_last_take = Some(c);
                let rec = ((idx + 1) as f32) / (v.log.len().max(1) as f32);
                out[468 + c as usize] = 0.5 + 0.5 * rec;
            }
        }
    }
    for &c in &info.unseen {
        out[468 + c as usize] = info.hold_prob[c as usize] as f32;
    }
    if let Some(lt) = opp_last_take {
        let lr = lt % 13;
        let ls = lt / 13;
        for os in 0..4u8 {
            if os != ls {
                let oc = (os * 13 + lr) as usize;
                if (info.free_mask & (1u64 << oc)) != 0 {
                    out[468 + oc] += 0.35;
                }
            }
        }
        let base = ls * 13;
        if lr >= 1 && (info.free_mask & (1u64 << (base + lr - 1))) != 0 {
            out[468 + (base + lr - 1) as usize] += 0.35;
        }
        if lr <= 11 && (info.free_mask & (1u64 << (base + lr + 1))) != 0 {
            out[468 + (base + lr + 1) as usize] += 0.35;
        }
    }

    // [520..560] 40 rich global & sequential context features
    let mut k = 520;
    out[k] = (info.stage as f32) / 31.0; k += 1;
    out[k] = (v.stock_count as f32) / 31.0; k += 1;
    out[k] = (info.opp_turns as f32) / 15.0; k += 1;
    out[k] = (info.opp_takes as f32) / 5.0; k += 1;
    out[k] = (info.opp_low_discs as f32) / 4.0; k += 1;
    out[k] = (info.known_opp.len() as f32) / 5.0; k += 1;
    out[k] = (info.unseen.len() as f32) / 41.0; k += 1;
    let (eff_my, eff_opp) = effective_100_scores(v.score[0], v.score[1], v.target_score);
    out[k] = (eff_my as f32) / 100.0; k += 1;
    out[k] = (eff_opp as f32) / 100.0; k += 1;
    out[k] = ((eff_my - eff_opp) as f32) / 100.0; k += 1;
    out[k] = if v.dealer == v.me { 1.0 } else { 0.0 }; k += 1;
    out[k] = if eff_opp >= 85 { 1.0 } else { 0.0 }; k += 1;
    out[k] = if eff_my >= 85 { 1.0 } else { 0.0 }; k += 1;
    out[k] = if recent_disc_cnt > 0.0 {
        (recent_disc_pts_sum / recent_disc_cnt) / 10.0
    } else {
        0.5
    };
    k += 1;
    out[k] = min_disc_pts / 10.0; k += 1;
    // Online opponent profile features (4)
    let avg_k_dw = if profile.total_opp_knocks > 0 {
        (profile.sum_opp_knock_dw as f32 / profile.total_opp_knocks as f32) / 10.0
    } else {
        0.55
    };
    let take_rate = if profile.total_opp_turns > 0 {
        (profile.total_opp_takes as f32 / profile.total_opp_turns as f32).min(1.0)
    } else {
        0.18
    };
    let gin_rate = if profile.hands_observed > 0 {
        (profile.total_opp_gins as f32 / profile.hands_observed as f32).min(1.0)
    } else {
        0.20
    };
    out[k] = avg_k_dw; k += 1;
    out[k] = take_rate; k += 1;
    out[k] = gin_rate; k += 1;
    out[k] = (profile.hands_observed.min(10) as f32) / 10.0; k += 1;

    // 13 rank discard counts (539..552)
    for r in 0..13 {
        out[k] = (disc_rank_cnt[r] / 3.0).min(1.0);
        k += 1;
    }
    // 4 suit discard counts + 4 suit take counts (552..560)
    for s in 0..4 {
        out[k] = (disc_suit_cnt[s] / 4.0).min(1.0);
        k += 1;
    }
    for s in 0..4 {
        out[k] = (take_suit_cnt[s] / 3.0).min(1.0);
        k += 1;
    }
    debug_assert_eq!(k, BELIEF_IN);
}

/// Decodes raw 117-dim `BeliefNet` logits into normalized hold, card-danger, and deadwood-bin beliefs.
fn decode_belief_logits(raw: &[f32; BELIEF_OUT], info: &PublicInfo) -> NeuralBeliefPred {
    // 1. Per-card hold probabilities masked strictly to legal unseen/known cards & normalized!
    let mut hold_prob = [0.0f64; 52];
    let unknown_slots = 10usize.saturating_sub(info.known_opp.len()) as f64;
    for c in 0..52usize {
        if (info.known_opp_mask & (1u64 << c)) != 0 {
            hold_prob[c] = 1.0;
        } else if (info.free_mask & (1u64 << c)) != 0 {
            hold_prob[c] = (sigmoid(raw[c]) as f64).clamp(0.005, 0.97);
        }
    }
    if !info.unseen.is_empty() && unknown_slots > 0.0 {
        for _ in 0..4 {
            let sum: f64 = info.unseen.iter().map(|&c| hold_prob[c as usize]).sum();
            if sum <= 1e-9 {
                break;
            }
            let scale = unknown_slots / sum;
            for &c in &info.unseen {
                hold_prob[c as usize] = (hold_prob[c as usize] * scale).clamp(0.004, 0.98);
            }
        }
    }

    // 2. Per-card meld danger probabilities
    let mut card_danger = [0.0f64; 52];
    for c in 0..52usize {
        card_danger[c] = (sigmoid(raw[52 + c]) as f64).clamp(0.0, 1.0);
    }

    // 3. Softmax over 12 deadwood bins
    let mut max_l = f32::NEG_INFINITY;
    for i in 0..DW_BINS {
        if raw[104 + i] > max_l {
            max_l = raw[104 + i];
        }
    }
    let mut dw_dist = [0.0f64; DW_BINS];
    let mut z = 0.0f64;
    for i in 0..DW_BINS {
        let e = ((raw[104 + i] - max_l) as f64).exp();
        dw_dist[i] = e;
        z += e;
    }
    for i in 0..DW_BINS {
        dw_dist[i] /= z.max(1e-12);
    }

    let p_le10: f64 = dw_dist[0..=5].iter().sum();
    let est_dw = (raw[116] as f64 * 60.0).clamp(0.0, 90.0);

    NeuralBeliefPred {
        hold_prob,
        card_danger,
        dw_dist,
        est_dw,
        p_le10,
    }
}

/// Runs fast single-sample `BeliefNet` inference (~15 µs) and normalizes output probabilities.
pub fn predict_belief(
    net: &Mlp,
    v: &PlayerView,
    info: &PublicInfo,
    profile: &MatchOpponentProfile,
) -> NeuralBeliefPred {
    let mut feats = [0.0f32; BELIEF_IN];
    extract_belief_features(v, info, profile, &mut feats);
    let mut raw = [0.0f32; BELIEF_OUT];
    net.forward_one(&feats, &mut raw);
    decode_belief_logits(&raw, info)
}

/// Runs ensemble `BeliefNet` inference (extracts features once, averages raw logits across all nets!).
pub fn predict_belief_ensemble(
    nets: &[Arc<Mlp>],
    v: &PlayerView,
    info: &PublicInfo,
    profile: &MatchOpponentProfile,
) -> NeuralBeliefPred {
    let mut feats = [0.0f32; BELIEF_IN];
    extract_belief_features(v, info, profile, &mut feats);
    let mut avg = [0.0f32; BELIEF_OUT];
    let mut tmp = [0.0f32; BELIEF_OUT];
    let inv = 1.0 / (nets.len().max(1) as f32);
    for net in nets {
        net.forward_one(&feats, &mut tmp);
        for i in 0..BELIEF_OUT {
            avg[i] += tmp[i] * inv;
        }
    }
    decode_belief_logits(&avg, info)
}
