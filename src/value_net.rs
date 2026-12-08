//! Public-Belief Value, Advantage & Second-Order Theory-of-Mind Network (`ApexValueNet`).
//! Evaluates a 10-card Public Belief State (PBS): our hand structure, live outs,
//! neural opponent belief distribution, AND second-order belief features (what the opponent
//! knows about OUR hand!) to predict exact post-hand Match Win Probability, Expected Points,
//! Gin Probability, Knock Advantage, and CFR Policy Logits.

use std::path::Path;
use std::sync::{Arc, OnceLock, RwLock};

use crate::belief::{MatchOpponentProfile, PublicInfo};
use crate::belief_net::{effective_100_scores, NeuralBeliefPred, DW_BINS};
use crate::cards::{analyze_mask, card_pts, deadwood_and_dead_mask, deadwood_mask, melds3_mask, Meld, Rng};
use crate::eval::MatchEquity;
use crate::nn::{sigmoid, Mlp};

pub const VALUE_IN: usize = 432;
pub const VALUE_OUT: usize = 56; // [win_logit, exp_pts/40, gin_logit, knock_adv, 52 policy_logits]

#[derive(Clone, Debug)]
pub struct NeuralValuePred {
    pub win_prob: f64,
    pub expected_pts: f64,
    pub gin_prob: f64,
    pub knock_adv: f64,
    pub policy_logits: [f32; 52],
}

static GLOBAL_VALUE_NETS: OnceLock<RwLock<Vec<Arc<Mlp>>>> = OnceLock::new();

fn value_cell() -> &'static RwLock<Vec<Arc<Mlp>>> {
    GLOBAL_VALUE_NETS.get_or_init(|| RwLock::new(Vec::new()))
}

pub fn set_global_value_net(net: Option<Arc<Mlp>>) {
    if let Ok(mut g) = value_cell().write() {
        g.clear();
        if let Some(n) = net {
            g.push(n);
        }
    }
}

pub fn set_global_value_ensemble(nets: Vec<Arc<Mlp>>) {
    if let Ok(mut g) = value_cell().write() {
        *g = nets;
    }
}

pub fn get_global_value_net() -> Option<Arc<Mlp>> {
    value_cell().read().ok().and_then(|g| g.first().cloned())
}

pub fn get_global_value_ensemble() -> Vec<Arc<Mlp>> {
    value_cell().read().map(|g| g.clone()).unwrap_or_default()
}

pub fn load_global_value_net<P: AsRef<Path>>(path: P) -> std::io::Result<Arc<Mlp>> {
    let mlp = Arc::new(Mlp::load(path)?);
    set_global_value_net(Some(mlp.clone()));
    Ok(mlp)
}

pub fn new_value_net(rng: &mut Rng) -> Mlp {
    Mlp::new(&[VALUE_IN, 384, 384, 256, VALUE_OUT], rng)
}

pub fn new_value_net_wide(rng: &mut Rng) -> Mlp {
    Mlp::new(&[VALUE_IN, 512, 512, 512, 256, VALUE_OUT], rng)
}

/// Second-order belief summary: what public information WE have leaked to the opponent!
#[derive(Clone, Copy, Debug, Default)]
pub struct SecondOrderInfo {
    pub my_known_taken_mask: u64,
    pub my_recent_disc_mask: u64,
    pub my_takes_count: usize,
    pub just_discarded: Option<u8>,
}

/// Extracts the 432-dimensional Public Belief State (PBS) feature vector for a 10-card hand mask `h10`.
pub fn extract_value_features(
    h10: u64,
    pile_mask: u64,
    stage: usize,
    stock_remaining: usize,
    my_score: i32,
    opp_score: i32,
    i_am_dealer: bool,
    info: &PublicInfo,
    belief: Option<&NeuralBeliefPred>,
    second_order: &SecondOrderInfo,
    profile: &MatchOpponentProfile,
    out: &mut [f32; VALUE_IN],
) {
    out.fill(0.0);

    let (dw, dead_mask) = deadwood_and_dead_mask(h10);
    let melded_mask = h10 & !dead_mask;
    let seen_mask = h10 | pile_mask;
    let live_mask = !seen_mask & ((1u64 << 52) - 1);

    // [0..52] My 10-card hand
    // [52..104] My melded cards
    // [104..156] My deadwood cards
    let mut m = h10;
    while m != 0 {
        let c = m.trailing_zeros() as usize;
        m &= m - 1;
        out[c] = 1.0;
        if (melded_mask & (1u64 << c)) != 0 {
            out[52 + c] = 1.0;
        } else {
            out[104 + c] = 1.0;
        }
    }

    // [156..208] Live-out mask + exact structural counts (pair_outs, run_outs, gin_outs, knock_outs, triangles)
    let mut live_outs_mask = 0u64;
    let mut pair_outs = 0.0f32;
    let mut run_outs = 0.0f32;
    let mut meld_gap_outs = 0.0f32;
    let mut triangles = 0.0f32;
    let mut low_dead_cnt = 0.0f32;
    let mut high_dead_cnt = 0.0f32;
    let mut min_dead_pts = 10.0f32;
    let mut max_dead_pts = 0.0f32;

    let mut dm = dead_mask;
    let mut dead_cards = [0u8; 10];
    let mut dn = 0usize;
    while dm != 0 {
        let c = dm.trailing_zeros() as u8;
        dm &= dm - 1;
        dead_cards[dn] = c;
        dn += 1;
        let pts = card_pts(c) as f32;
        if pts <= 3.0 { low_dead_cnt += 1.0; }
        if pts >= 8.0 { high_dead_cnt += 1.0; }
        if pts < min_dead_pts { min_dead_pts = pts; }
        if pts > max_dead_pts { max_dead_pts = pts; }
    }
    if dn == 0 {
        min_dead_pts = 0.0;
    }

    let mut conn = [0u8; 10];
    for i in 0..dn {
        let a = dead_cards[i];
        let ra = a % 13;
        let sa = a / 13;
        let base = sa * 13;
        // Meld-gap check
        if melded_mask != 0 {
            if ra >= 2 && (melded_mask & (1u64 << (base + ra - 2))) != 0 && (live_mask & (1u64 << (base + ra - 1))) != 0 {
                live_outs_mask |= 1u64 << (base + ra - 1);
                meld_gap_outs += 1.0;
            }
            if ra <= 10 && (melded_mask & (1u64 << (base + ra + 2))) != 0 && (live_mask & (1u64 << (base + ra + 1))) != 0 {
                live_outs_mask |= 1u64 << (base + ra + 1);
                meld_gap_outs += 1.0;
            }
        }
        for j in (i + 1)..dn {
            let b = dead_cards[j];
            let rb = b % 13;
            let sb = b / 13;
            if ra == rb {
                for os in 0..4u8 {
                    if os != sa && os != sb {
                        let oc = os * 13 + ra;
                        if (live_mask & (1u64 << oc)) != 0 {
                            live_outs_mask |= 1u64 << oc;
                            pair_outs += 1.0;
                            conn[i] |= 1;
                            conn[j] |= 1;
                        }
                    }
                }
            } else if sa == sb {
                let diff = if rb > ra { rb - ra } else { ra - rb };
                if diff == 1 {
                    let lo = ra.min(rb);
                    let hi = ra.max(rb);
                    if lo >= 1 && (live_mask & (1u64 << (base + lo - 1))) != 0 {
                        live_outs_mask |= 1u64 << (base + lo - 1);
                        run_outs += 1.0;
                        conn[i] |= 2;
                        conn[j] |= 2;
                    }
                    if hi <= 11 && (live_mask & (1u64 << (base + hi + 1))) != 0 {
                        live_outs_mask |= 1u64 << (base + hi + 1);
                        run_outs += 1.0;
                        conn[i] |= 2;
                        conn[j] |= 2;
                    }
                } else if diff == 2 {
                    let mid = (ra + rb) / 2;
                    if (live_mask & (1u64 << (base + mid))) != 0 {
                        live_outs_mask |= 1u64 << (base + mid);
                        run_outs += 0.7;
                        conn[i] |= 2;
                        conn[j] |= 2;
                    }
                }
            }
        }
    }
    for i in 0..dn {
        if conn[i] == 3 {
            triangles += 1.0;
        }
    }

    // Also count live meld extensions + exact 1-draw Gin / Knock outs!
    let mut gin_outs = 0.0f32;
    let mut knock_outs = 0.0f32;
    let mut lm = live_mask;
    while lm != 0 {
        let c = lm.trailing_zeros() as u8;
        lm &= lm - 1;
        if melds3_mask(h10, c) {
            live_outs_mask |= 1u64 << c;
        }
        // Only check exact 1-draw Gin/Knock outs when hand is close enough (fast!)
        if dw <= 22 && ((live_outs_mask & (1u64 << c)) != 0 || card_pts(c) <= 4) {
            let h11 = h10 | (1u64 << c);
            // Best single discard among deadwood cards (approx min dw after 1 draw)
            let mut best1 = 255u8;
            let mut tm = dead_mask;
            while tm != 0 {
                let dc = tm.trailing_zeros() as u8;
                tm &= tm - 1;
                let d = deadwood_mask(h11 ^ (1u64 << dc));
                if d < best1 {
                    best1 = d;
                }
            }
            if best1 == 0 {
                gin_outs += 1.0;
            }
            if best1 <= 10 {
                knock_outs += 1.0;
            }
        }
    }
    let mut om = live_outs_mask;
    while om != 0 {
        let c = om.trailing_zeros() as usize;
        om &= om - 1;
        out[156 + c] = 1.0;
    }

    // [208..260] Opponent hold probabilities (from BeliefNet if available, else analytical)
    // [260..312] Opponent card danger probabilities
    let (hp, cd) = match belief {
        Some(b) => (&b.hold_prob, &b.card_danger),
        None => (&info.hold_prob, &info.card_danger),
    };
    for c in 0..52 {
        out[208 + c] = hp[c] as f32;
        out[260 + c] = cd[c] as f32;
    }

    // [312..364] SECOND-ORDER BELIEF (what opponent can infer about OUR hand!)
    for c in 0..52usize {
        let b = 1u64 << c;
        let mut s2 = 0.0f32;
        if (second_order.my_known_taken_mask & b) != 0 {
            s2 += 1.0;
        }
        if (second_order.my_recent_disc_mask & b) != 0 {
            s2 -= 0.7;
        }
        if second_order.just_discarded == Some(c as u8) {
            s2 -= 1.0;
        }
        out[312 + c] = s2;
    }
    // Highlight opponent's danger of the card we JUST threw (critical for evaluating non-knock discards!)
    let just_disc_danger = second_order
        .just_discarded
        .map(|c| cd[c as usize] as f32)
        .unwrap_or(0.0);

    // [364..376] 12-bin Neural Opponent Deadwood Distribution!
    let (opp_est_dw, opp_p_le10) = if let Some(b) = belief {
        for i in 0..DW_BINS {
            out[364 + i] = b.dw_dist[i] as f32;
        }
        (b.est_dw as f32, b.p_le10 as f32)
    } else {
        // Clean analytical fallback prior
        let est = (48.0 - 2.6 * (info.stage as f32)).max(9.0);
        let ple10 = if info.stage <= 6 {
            0.03
        } else if info.stage <= 11 {
            0.18
        } else {
            0.50
        };
        (est, ple10)
    };

    // Count layoff openings on our current melds (how vulnerable we are if we knock!)
    let mut layoff_openings = 0.0f32;
    let mut layoff_danger = 0.0f32;
    if dw <= 14 && melded_mask != 0 {
        let an = analyze_mask(h10);
        for meld in &an.melds {
            match *meld {
                Meld::Set { rank, suits_mask } if suits_mask.count_ones() == 3 => {
                    let ms = (!suits_mask & 0b1111).trailing_zeros() as u8;
                    let lc = ms * 13 + rank;
                    if (live_mask & (1u64 << lc)) != 0 {
                        layoff_openings += 1.0;
                        layoff_danger += hp[lc as usize] as f32;
                    }
                }
                Meld::Run { suit, lo, hi } => {
                    let base = suit * 13;
                    if lo >= 1 {
                        let lc = base + lo - 1;
                        if (live_mask & (1u64 << lc)) != 0 {
                            layoff_openings += 1.0;
                            layoff_danger += hp[lc as usize] as f32;
                        }
                    }
                    if hi <= 11 {
                        let lc = base + hi + 1;
                        if (live_mask & (1u64 << lc)) != 0 {
                            layoff_openings += 1.0;
                            layoff_danger += hp[lc as usize] as f32;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // [376..432] 56 scalar hand, belief, second-order, match-score & exploitative features!
    let eq_now = MatchEquity::global().win_prob_to_target(
        my_score,
        opp_score,
        info.target_score,
        i_am_dealer,
    ) as f32;
    let (eff_my, eff_opp) = effective_100_scores(my_score, opp_score, info.target_score);
    let mut k = 376;
    out[k] = (dw as f32) / 60.0; k += 1;
    out[k] = if dw == 0 { 1.0 } else { 0.0 }; k += 1;
    out[k] = if dw <= 10 { 1.0 } else { 0.0 }; k += 1;
    out[k] = if dw <= 10 { (10 - dw) as f32 / 10.0 } else { 0.0 }; k += 1;
    out[k] = (melded_mask.count_ones() as f32) / 10.0; k += 1;
    out[k] = (dn as f32) / 10.0; k += 1;
    out[k] = (gin_outs / 8.0).min(1.5); k += 1;
    out[k] = (knock_outs / 15.0).min(1.5); k += 1;
    out[k] = (pair_outs / 8.0).min(1.5); k += 1;
    out[k] = (run_outs / 8.0).min(1.5); k += 1;
    out[k] = (meld_gap_outs / 4.0).min(1.5); k += 1;
    out[k] = (triangles / 4.0).min(1.5); k += 1;
    out[k] = (live_outs_mask.count_ones() as f32) / 14.0; k += 1;
    out[k] = (layoff_openings / 6.0).min(1.5); k += 1;
    out[k] = (layoff_danger / 3.0).min(1.5); k += 1;
    out[k] = min_dead_pts / 10.0; k += 1;
    out[k] = max_dead_pts / 10.0; k += 1;
    out[k] = low_dead_cnt / 4.0; k += 1;
    out[k] = high_dead_cnt / 4.0; k += 1;
    out[k] = (stage as f32) / 31.0; k += 1;
    out[k] = (stock_remaining as f32) / 31.0; k += 1;
    out[k] = if stock_remaining <= 7 { 1.0 } else { 0.0 }; k += 1;
    out[k] = if stock_remaining <= 4 { 1.0 } else { 0.0 }; k += 1;
    out[k] = (eff_my as f32) / 100.0; k += 1;
    out[k] = (eff_opp as f32) / 100.0; k += 1;
    out[k] = ((eff_my - eff_opp) as f32) / 100.0; k += 1;
    out[k] = eq_now; k += 1;
    out[k] = if i_am_dealer { 1.0 } else { 0.0 }; k += 1;
    out[k] = ((100 - eff_my).max(0) as f32) / 100.0; k += 1;
    out[k] = ((100 - eff_opp).max(0) as f32) / 100.0; k += 1;
    out[k] = if eff_my >= 88 { 1.0 } else { 0.0 }; k += 1;
    out[k] = if eff_opp >= 88 { 1.0 } else { 0.0 }; k += 1;
    out[k] = opp_est_dw / 60.0; k += 1;
    out[k] = opp_p_le10; k += 1;
    out[k] = ((opp_est_dw - dw as f32) / 40.0).clamp(-2.0, 2.0); k += 1;
    out[k] = (info.opp_takes as f32) / 5.0; k += 1;
    out[k] = (info.opp_turns as f32) / 15.0; k += 1;
    out[k] = (info.known_opp.len() as f32) / 5.0; k += 1;
    out[k] = (info.opp_low_discs as f32) / 4.0; k += 1;
    // Second-order exposure scalars!
    out[k] = (second_order.my_known_taken_mask.count_ones() as f32) / 5.0; k += 1;
    out[k] = (second_order.my_takes_count as f32) / 5.0; k += 1;
    out[k] = just_disc_danger; k += 1;
    out[k] = if second_order.just_discarded.is_some() { 1.0 } else { 0.0 }; k += 1;
    // Opponent's exact deadwood CDF at our current deadwood (approx undercut risk if we knock!)
    let mut approx_uc = 0.0f32;
    if dw <= 10 {
        let my_bin = crate::belief_net::dw_to_bin(dw);
        for bi in 0..=my_bin.min(DW_BINS - 1) {
            approx_uc += out[364 + bi];
        }
    }
    out[k] = approx_uc; k += 1;
    // Online opponent exploitative profile features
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

    // 8 deadwood rank-bucket features (how many deadwood cards in A-2, 3-4, 5-6, 7-8, 9-10, J-K, etc.)
    let mut r_buckets = [0.0f32; 8];
    for i in 0..dn {
        let r = (dead_cards[i] % 13) as usize;
        let b = (r * 8 / 13).min(7);
        r_buckets[b] += 1.0 / 3.0;
    }
    for b in 0..8 {
        out[k] = r_buckets[b];
        k += 1;
    }
    debug_assert_eq!(k, VALUE_IN);
}

/// Runs fast single-sample `ApexValueNet` inference (~14 µs).
pub fn predict_value(net: &Mlp, feats: &[f32; VALUE_IN]) -> NeuralValuePred {
    let mut raw = [0.0f32; VALUE_OUT];
    net.forward_one(feats, &mut raw);
    let mut policy_logits = [0.0f32; 52];
    policy_logits.copy_from_slice(&raw[4..56]);
    NeuralValuePred {
        win_prob: (sigmoid(raw[0]) as f64).clamp(0.001, 0.999),
        expected_pts: (raw[1] as f64 * 40.0).clamp(-90.0, 90.0),
        gin_prob: (sigmoid(raw[2]) as f64).clamp(0.0, 1.0),
        knock_adv: (raw[3] as f64).clamp(-1.0, 1.0),
        policy_logits,
    }
}

/// Batched AMX inference across 1 or more `ApexValueNet` models (averages raw outputs!).
pub fn forward_batch_value_ensemble(nets: &[Arc<Mlp>], batch_x: &[f32], batch: usize) -> Vec<f32> {
    if nets.len() == 1 {
        return nets[0].forward_batch_infer(batch_x, batch);
    }
    let mut avg = vec![0.0f32; batch * VALUE_OUT];
    let inv = 1.0 / (nets.len().max(1) as f32);
    for net in nets {
        let out = net.forward_batch_infer(batch_x, batch);
        for i in 0..avg.len() {
            avg[i] += out[i] * inv;
        }
    }
    avg
}
