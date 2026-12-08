//! Championship Gin Rummy hand evaluation, defensive card safety,
//! exact dealer-aware Match Equity DP table, and parameterized Apex rollout policies.

use std::sync::OnceLock;
use crate::belief::OppArchetype;
use crate::cards::{card_pts, deadwood_and_dead_mask, deadwood_mask};
use crate::game::{Action, FastState, HandResult, Phase, ResultKind};

/// Empirical point-size frequencies from 55,942 decided self-play hands (index = points scored 0..=92).
const DEFAULT_NONDEALER_WIN_FREQ: [f64; 93] = [
    0.0, 534.0, 809.0, 1069.0, 1254.0, 1307.0, 1328.0, 1393.0, 1440.0, 1383.0, 1412.0, 1350.0,
    1236.0, 1207.0, 1152.0, 1086.0, 1064.0, 996.0, 998.0, 1016.0, 940.0, 906.0, 881.0, 729.0,
    726.0, 1099.0, 3928.0, 2716.0, 2190.0, 2316.0, 1899.0, 1780.0, 1532.0, 1371.0, 1138.0, 1040.0,
    911.0, 797.0, 648.0, 620.0, 548.0, 457.0, 446.0, 409.0, 363.0, 291.0, 276.0, 288.0, 267.0,
    245.0, 220.0, 200.0, 175.0, 134.0, 150.0, 125.0, 113.0, 124.0, 102.0, 92.0, 97.0, 83.0, 57.0,
    58.0, 38.0, 53.0, 43.0, 28.0, 26.0, 24.0, 20.0, 20.0, 21.0, 15.0, 13.0, 15.0, 12.0, 9.0, 8.0,
    7.0, 3.0, 5.0, 6.0, 4.0, 7.0, 7.0, 5.0, 2.0, 5.0, 2.0, 5.0, 1.0, 17.0,
];

/// Non-dealer win rate empirically calibrated across 55,942 strong self-play hands.
const NONDEALER_WIN_RATE: f64 = 0.5116;

/// Maximum exact match score target supported directly in the DP table (supports 100, 250, and any target <= 250 exactly!).
pub const MAX_MATCH_TARGET: usize = 250;

pub struct MatchEquity {
    /// Flat heap-allocated table: idx = ((a * MAX_MATCH_TARGET) + b) * 2 + d (zero stack usage for WASM safety!)
    table: Box<[f64]>,
}

static MATCH_EQ: OnceLock<MatchEquity> = OnceLock::new();

impl MatchEquity {
    pub fn global() -> &'static MatchEquity {
        MATCH_EQ.get_or_init(MatchEquity::build_default)
    }

    #[inline(always)]
    fn idx(a: usize, b: usize, d: usize) -> usize {
        ((a * MAX_MATCH_TARGET) + b) * 2 + d
    }

    pub fn build(win_freq: &[f64; 93], nondealer_wr: f64) -> Self {
        let total: f64 = win_freq.iter().sum();
        let mut p_k = [0.0f64; 93];
        for k in 1..93 {
            p_k[k] = win_freq[k] / total;
        }
        let mut table = vec![0.5f64; MAX_MATCH_TARGET * MAX_MATCH_TARGET * 2].into_boxed_slice();

        // Backward induction: winner of a hand becomes the next dealer!
        // Because winning from (my, opp) to target T depends only on remaining points (T - my, T - opp),
        // solving once for MAX_MATCH_TARGET = 250 yields exact match equities for EVERY target T <= 250!
        for a in (0..MAX_MATCH_TARGET).rev() {
            for b in (0..MAX_MATCH_TARGET).rev() {
                for d in 0..2 {
                    let p_win = if d == 0 { nondealer_wr } else { 1.0 - nondealer_wr };
                    let p_lose = 1.0 - p_win;
                    let mut v_win = 0.0;
                    let mut v_lose = 0.0;
                    for k in 1..93 {
                        let pk = p_k[k];
                        if pk == 0.0 {
                            continue;
                        }
                        let w_next = if a + k >= MAX_MATCH_TARGET {
                            1.0
                        } else {
                            table[Self::idx(a + k, b, 1)]
                        };
                        let l_next = if b + k >= MAX_MATCH_TARGET {
                            0.0
                        } else {
                            table[Self::idx(a, b + k, 0)]
                        };
                        v_win += pk * w_next;
                        v_lose += pk * l_next;
                    }
                    table[Self::idx(a, b, d)] = p_win * v_win + p_lose * v_lose;
                }
            }
        }
        MatchEquity { table }
    }

    fn build_default() -> Self {
        Self::build(&DEFAULT_NONDEALER_WIN_FREQ, NONDEALER_WIN_RATE)
    }

    #[inline(always)]
    pub fn win_prob_to_target(
        &self,
        my_score: i32,
        opp_score: i32,
        target: i32,
        i_am_dealer: bool,
    ) -> f64 {
        let target = target.max(1);
        if my_score >= target {
            return 1.0;
        }
        if opp_score >= target {
            return 0.0;
        }
        let rem_a = (target - my_score).max(1);
        let rem_b = (target - opp_score).max(1);
        let (a, b) = if target <= MAX_MATCH_TARGET as i32 {
            (
                (MAX_MATCH_TARGET as i32 - rem_a).clamp(0, MAX_MATCH_TARGET as i32 - 1) as usize,
                (MAX_MATCH_TARGET as i32 - rem_b).clamp(0, MAX_MATCH_TARGET as i32 - 1) as usize,
            )
        } else {
            let scale = (MAX_MATCH_TARGET as f64) / (target as f64);
            (
                ((MAX_MATCH_TARGET as f64) - (rem_a as f64) * scale)
                    .round()
                    .clamp(0.0, (MAX_MATCH_TARGET - 1) as f64) as usize,
                ((MAX_MATCH_TARGET as f64) - (rem_b as f64) * scale)
                    .round()
                    .clamp(0.0, (MAX_MATCH_TARGET - 1) as f64) as usize,
            )
        };
        self.table[Self::idx(a, b, if i_am_dealer { 1 } else { 0 })]
    }

    #[inline(always)]
    pub fn win_prob(&self, my_score: i32, opp_score: i32, i_am_dealer: bool) -> f64 {
        self.win_prob_to_target(my_score, opp_score, 100, i_am_dealer)
    }

    /// Converts a hand outcome (signed points for `me`, or void) into exact post-hand Match Win Probability!
    #[inline(always)]
    pub fn outcome_equity_to_target(
        &self,
        my_score: i32,
        opp_score: i32,
        target: i32,
        dealer: u8,
        me: u8,
        res: &HandResult,
    ) -> f64 {
        if res.kind == ResultKind::Void {
            return self.win_prob_to_target(my_score, opp_score, target, dealer == me);
        }
        if res.winner == me {
            self.win_prob_to_target(my_score + res.points, opp_score, target, true)
        } else {
            self.win_prob_to_target(my_score, opp_score + res.points, target, false)
        }
    }

    #[inline(always)]
    pub fn outcome_equity(
        &self,
        my_score: i32,
        opp_score: i32,
        dealer: u8,
        me: u8,
        res: &HandResult,
    ) -> f64 {
        self.outcome_equity_to_target(my_score, opp_score, 100, dealer, me, res)
    }

    #[inline(always)]
    pub fn signed_points_equity_to_target(
        &self,
        my_score: i32,
        opp_score: i32,
        target: i32,
        dealer: u8,
        me: u8,
        signed_pts: i32,
    ) -> f64 {
        if signed_pts == 0 {
            self.win_prob_to_target(my_score, opp_score, target, dealer == me)
        } else if signed_pts > 0 {
            self.win_prob_to_target(my_score + signed_pts, opp_score, target, true)
        } else {
            self.win_prob_to_target(my_score, opp_score - signed_pts, target, false)
        }
    }

    #[inline(always)]
    pub fn signed_points_equity(
        &self,
        my_score: i32,
        opp_score: i32,
        dealer: u8,
        me: u8,
        signed_pts: i32,
    ) -> f64 {
        self.signed_points_equity_to_target(my_score, opp_score, 100, dealer, me, signed_pts)
    }
}

/// Tunable weight vector for our Apex Policy (optimized via multi-core self-play in `gin-tune`).
#[derive(Clone, Copy, Debug)]
pub struct ApexWeights {
    pub meld_card_bonus: f64,
    pub pair_out: f64,
    pub adj_out: f64,
    pub gap_out: f64,
    pub triangle_bonus: f64,
    pub meld_gap_out: f64,
    pub extend_out: f64,
    pub out_fade: f64,
    pub dw_weight: f64,
    pub dw_late_boost: f64,
    pub knock_ballast: f64,
    pub high_isolated_pen: f64,
    pub center_bonus: f64,
    pub def_start_stage: f64,
    pub def_base: f64,
    pub def_stage_slope: f64,
    pub def_known_adj: f64,
    pub def_dead_bonus: f64,
    pub def_opp_disc_safe: f64,
    pub def_low_late: f64,
    pub take_reveal_cost: f64,
    pub take_nonmeld_bar: f64,
    pub knock_hold_stage: f64,
    pub knock_slope: f64,
    pub knock_floor: f64,
    pub knock_opp_take_tighten: f64,
}

impl Default for ApexWeights {
    fn default() -> Self {
        Self {
            meld_card_bonus: 5.0,
            pair_out: 3.10,
            adj_out: 3.20,
            gap_out: 2.15,
            triangle_bonus: 0.75,
            meld_gap_out: 2.25,
            extend_out: 0.75,
            out_fade: 0.032,
            dw_weight: 1.0,
            dw_late_boost: 0.01,
            knock_ballast: 0.45,
            high_isolated_pen: 0.25,
            center_bonus: 0.15,
            def_start_stage: 6.0,
            def_base: 0.25,
            def_stage_slope: 0.185,
            def_known_adj: 3.40,
            def_dead_bonus: 1.05,
            def_opp_disc_safe: 0.55,
            def_low_late: 0.90,
            take_reveal_cost: 0.50,
            take_nonmeld_bar: 8.50,
            knock_hold_stage: 9.5,
            knock_slope: 4.5,
            knock_floor: 0.0,
            knock_opp_take_tighten: 1.20,
        }
    }
}

/// Evaluates the offensive strength of a 10-card hand mask (higher is better!),
/// generalized for any legal `knock_limit` (10 Standard, 0..=10 Oklahoma).
#[inline]
pub fn eval_hand_10(hand_mask: u64, seen_mask: u64, stage: usize, w: &ApexWeights) -> f64 {
    eval_hand_10_for_limit(hand_mask, seen_mask, stage, 10, w)
}

#[inline]
pub fn eval_hand_10_for_limit(
    hand_mask: u64,
    seen_mask: u64,
    stage: usize,
    knock_limit: u8,
    w: &ApexWeights,
) -> f64 {
    let (dw, dead_mask) = deadwood_and_dead_mask(hand_mask);
    if dw == 0 {
        return 250.0; // Instant Gin!
    }

    let stg = stage as f64;
    let out_mult = (1.0 - w.out_fade * stg).max(0.15);
    let dw_mult = w.dw_weight + w.dw_late_boost * stg;

    let live_mask = !seen_mask & ((1u64 << 52) - 1);
    let melded_mask = hand_mask & !dead_mask;
    let melded_count = melded_mask.count_ones() as f64;

    // Fundamental Gin Rummy value: minimize deadwood AND reward every melded card
    // (guarantees completing ANY meld strictly dominates holding an unfinished partial!).
    let mut score = -dw_mult * (dw as f64) + w.meld_card_bonus * melded_count;

    // 1. Evaluate unmelded cards: pairs, adjacent suited runs, gapped suited runs, triangles, ballast!
    let mut dm = dead_mask;
    let mut dead_cards = [0u8; 10];
    let mut dn = 0usize;
    let mut low_dead_count = 0u32;
    let mut max_dead_pts = 0u8;

    while dm != 0 {
        let c = dm.trailing_zeros() as u8;
        dead_cards[dn] = c;
        dn += 1;
        let p = card_pts(c);
        if p <= 3 {
            low_dead_count += 1;
        }
        if p > max_dead_pts {
            max_dead_pts = p;
        }
        dm &= dm - 1;
    }

    let mut conn_types = [0u8; 10];
    let mut card_outs = [0.0f64; 10];

    for i in 0..dn {
        let a = dead_cards[i];
        let ra = a % 13;
        let sa = a / 13;
        for j in (i + 1)..dn {
            let b = dead_cards[j];
            let rb = b % 13;
            let sb = b / 13;
            if ra == rb {
                let mut live = 0.0f64;
                for os in 0..4u8 {
                    if os != sa && os != sb && (live_mask & (1u64 << (os * 13 + ra))) != 0 {
                        live += 1.0;
                    }
                }
                if live > 0.0 {
                    score += w.pair_out * live * out_mult;
                    conn_types[i] |= 1;
                    conn_types[j] |= 1;
                    card_outs[i] += live;
                    card_outs[j] += live;
                }
            } else if sa == sb {
                let diff = if rb > ra { rb - ra } else { ra - rb };
                if diff == 1 {
                    let lo = ra.min(rb);
                    let hi = ra.max(rb);
                    let base = sa * 13;
                    let mut live = 0.0f64;
                    if lo >= 1 && (live_mask & (1u64 << (base + lo - 1))) != 0 {
                        live += 1.0;
                    }
                    if hi <= 11 && (live_mask & (1u64 << (base + hi + 1))) != 0 {
                        live += 1.0;
                    }
                    if live > 0.0 {
                        score += w.adj_out * live * out_mult;
                        conn_types[i] |= 2;
                        conn_types[j] |= 2;
                        card_outs[i] += live;
                        card_outs[j] += live;
                    }
                } else if diff == 2 {
                    let mid = (ra + rb) / 2;
                    let base = sa * 13;
                    if (live_mask & (1u64 << (base + mid))) != 0 {
                        score += w.gap_out * out_mult;
                        conn_types[i] |= 2;
                        conn_types[j] |= 2;
                        card_outs[i] += 1.0;
                        card_outs[j] += 1.0;
                    }
                }
            }
        }
    }

    for i in 0..dn {
        let c = dead_cards[i];
        let r = c % 13;
        let pts = card_pts(c) as f64;
        if conn_types[i] == 3 {
            score += w.triangle_bonus * card_outs[i].min(4.0) * out_mult;
        } else if conn_types[i] == 0 && pts >= 8.0 {
            score -= w.high_isolated_pen * (pts - 6.0) * 0.25;
        }
        if stage <= 10 && (3..=8).contains(&r) {
            score += w.center_bonus * out_mult;
        }
    }

    // 2. Melded-card extension bonus (live cards extending our existing melds -> fast Gin/split!)
    if melded_mask != 0 && stage <= 18 {
        let mut ext_outs = 0u32;
        for s in 0..4u8 {
            let sm = ((melded_mask >> (s * 13)) & 0x1FFF) as u16;
            if sm == 0 {
                continue;
            }
            let lm = ((live_mask >> (s * 13)) & 0x1FFF) as u16;
            let adj = ((sm << 1) | (sm >> 1)) & 0x1FFF;
            ext_outs += (adj & lm).count_ones();
        }
        score += w.extend_out * (ext_outs.min(6) as f64) * out_mult;
    }

    // 3. Knock-readiness & ballast bonus (generalized to Oklahoma knock_limit, Audit #8!)
    let kl = knock_limit.min(10);
    if kl >= 1 {
        if dw <= kl {
            score += 4.0 + (kl - dw) as f64 * 0.45;
        } else if dw <= kl.saturating_add(10) {
            let one_swap_dw = dw.saturating_sub(max_dead_pts);
            let near_lim = kl.min(7);
            if one_swap_dw <= near_lim {
                score += 1.6 * (near_lim + 1 - one_swap_dw) as f64 * 0.30;
            }
            score += w.knock_ballast * (low_dead_count.min(2) as f64);
        }
    } else if dw <= 10 {
        // Gin-only (Ace upcard Oklahoma): reward 9-card meld proximity (1-card away from Gin!)
        if melded_count >= 9.0 {
            score += 5.5;
        }
    }

    score
}

/// Fast defensive danger score of discarding card `c` in a FastState (higher = MORE DANGEROUS!).
/// Captures dead cards (100% safe), known opponent takes, opponent discards, declines, and late low cards.
#[inline]
pub fn fast_discard_danger(
    c: u8,
    seen_mask: u64,       // my_hand | pile (cards NOT available to opponent as hidden partners)
    opp_taken_mask: u64,  // cards opponent is KNOWN to hold from pile
    opp_disc_mask: u64,   // cards opponent previously discarded
    opp_decl_mask: u64,   // cards opponent declined
    stage: usize,
    w: &ApexWeights,
) -> f64 {
    let r = c % 13;
    let s = c / 13;
    let base = s * 13;
    let all52 = (1u64 << 52) - 1;
    // Cards opponent could potentially hold: anything not in my hand or pile (including opp_taken_mask)
    let opp_avail = (all52 & !seen_mask) | opp_taken_mask;

    // 1. Check direct proximity to opponent's KNOWN taken cards (MASSIVE red alert!)
    let mut known_threat = 0.0f64;
    if opp_taken_mask != 0 {
        // Same rank as a taken card
        for os in 0..4u8 {
            if os != s && (opp_taken_mask & (1u64 << (os * 13 + r))) != 0 {
                known_threat += 1.0;
            }
        }
        // Adjacent or 1-gap same suit as a taken card
        if r >= 1 && (opp_taken_mask & (1u64 << (base + r - 1))) != 0 {
            known_threat += 1.15;
        }
        if r <= 11 && (opp_taken_mask & (1u64 << (base + r + 1))) != 0 {
            known_threat += 1.15;
        }
        if r >= 2 && (opp_taken_mask & (1u64 << (base + r - 2))) != 0 {
            known_threat += 0.55;
        }
        if r <= 10 && (opp_taken_mask & (1u64 << (base + r + 2))) != 0 {
            known_threat += 0.55;
        }
    }

    // 2. Count how many live 3-card melds containing `c` remain possible for opponent!
    let mut live_sets = 0u32;
    let mut avail_same = 0u32;
    let mut opp_disc_same = 0u32;
    for os in 0..4u8 {
        if os != s {
            let oc = os * 13 + r;
            let b = 1u64 << oc;
            if (opp_avail & b) != 0 {
                avail_same += 1;
            }
            if (opp_disc_mask & b) != 0 {
                opp_disc_same += 1;
            }
        }
    }
    if avail_same == 2 {
        live_sets = 1;
    } else if avail_same == 3 {
        live_sets = 3;
    }

    let mut live_runs = 0u32;
    if r >= 2
        && (opp_avail & (1u64 << (base + r - 2))) != 0
        && (opp_avail & (1u64 << (base + r - 1))) != 0
    {
        live_runs += 1;
    }
    if r >= 1
        && r <= 11
        && (opp_avail & (1u64 << (base + r - 1))) != 0
        && (opp_avail & (1u64 << (base + r + 1))) != 0
    {
        live_runs += 1;
    }
    if r <= 10
        && (opp_avail & (1u64 << (base + r + 1))) != 0
        && (opp_avail & (1u64 << (base + r + 2))) != 0
    {
        live_runs += 1;
    }

    let total_live_ways = live_sets + live_runs;
    if total_live_ways == 0 && known_threat == 0.0 {
        // 100% DEAD CARD! Opponent CANNOT form ANY 3-card meld with this card!
        // Only minor risk if it's a late low card (A/2/3) that lets opponent knock.
        let pts = card_pts(c) as f64;
        let low_pen = if pts <= 3.0 && stage >= 9 {
            (4.0 - pts) * 0.25 * w.def_low_late
        } else {
            0.0
        };
        return -w.def_dead_bonus + low_pen;
    }

    // 3. Base live meld threat, reduced by opponent's own discard & decline safety clues!
    let mut set_threat = (live_sets as f64) * 0.42;
    if opp_disc_same > 0 {
        set_threat *= 1.0 - w.def_opp_disc_safe;
    }
    let mut run_threat = (live_runs as f64) * 0.50;
    let opp_disc_adj = (r >= 1 && (opp_disc_mask & (1u64 << (base + r - 1))) != 0)
        || (r <= 11 && (opp_disc_mask & (1u64 << (base + r + 1))) != 0);
    if opp_disc_adj {
        run_threat *= 1.0 - w.def_opp_disc_safe;
    }
    let opp_decl_adj = (r >= 1 && (opp_decl_mask & (1u64 << (base + r - 1))) != 0)
        || (r <= 11 && (opp_decl_mask & (1u64 << (base + r + 1))) != 0);
    if opp_decl_adj {
        run_threat *= 0.78;
    }

    // Low-card knock danger late
    let pts = card_pts(c) as f64;
    let low_pen = if pts <= 3.0 && stage >= 8 {
        (4.0 - pts) * 0.35 * w.def_low_late * ((stage as f64 - 6.0) / 14.0).min(1.0)
    } else {
        0.0
    };

    // High cards (10, J, Q, K) that are NOT dead are extra painful if melded (30+ pt swing!),
    // though slightly less likely held late
    set_threat + run_threat + w.def_known_adj * known_threat + low_pen
}

/// Legitimate continuation knock-policy family evaluated with outer-max across sampled worlds
/// (zero per-world peeking! Replaces a single brittle rollout knock threshold).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContKnockPolicy {
    Balanced,
    GinHunt,
    FastKnock,
}

/// Computes the empirically calibrated, score-aware, rules-aware knock deadwood threshold for rollout play.
/// Replaces Tier 3's broken stage-12 gin-only cliff with smooth stage decay grounded in empirical knock curves.
#[inline]
pub fn dynamic_knock_limit_for_rules(
    stage: usize,
    my_score: i32,
    opp_score: i32,
    opp_taken_count: u32,
    arch: OppArchetype,
    w: &ApexWeights,
    legal_knock_limit: u8,
    target_score: i32,
) -> u8 {
    let legal = legal_knock_limit.min(10);
    if legal == 0 {
        return 0;
    }
    if arch == OppArchetype::AggressiveKnocker {
        return legal;
    }
    // Smooth empirical base curve instead of cliff at stage 12
    let mut limit: f64 = match stage {
        0..=4 => 10.0,
        5..=8 => 8.0,
        9..=11 => 6.0,
        12..=15 => 5.0,
        16..=20 => 4.0,
        _ => 5.0, // near wall: solid low knock beats void
    };

    // Tighten when opponent has picked up cards from discard pile (higher undercut risk)
    limit -= w.knock_opp_take_tighten * (opp_taken_count as f64);

    // Archetype flavor
    match arch {
        OppArchetype::GinHunter => limit -= 4.0,
        OppArchetype::DefensiveMaster => limit -= 1.5,
        _ => {}
    }

    // Match score game theory scaled to target_score
    let target = target_score.max(20);
    if my_score >= target - 8 {
        limit += 4.0; // Almost any knock wins the match!
    } else if my_score >= target - 15 {
        limit += 1.5;
    } else if opp_score >= target - 18 && my_score < target - 32 {
        limit -= 2.0; // Getting undercut loses the match; hunt lower dw / Gin
    }

    limit.round().clamp(0.0, legal as f64) as u8
}

/// Decides whether a rollout player knocks with post-discard 10-card hand `h10` (`dw`) under
/// `ContKnockPolicy` + `OppArchetype`, respecting the empirical Gin-hunt zone (9 melded cards + low dw).
#[inline]
pub fn should_knock_rollout(
    h10: u64,
    dw: u8,
    stage: usize,
    stock_rem: usize,
    my_score: i32,
    opp_score: i32,
    opp_taken_count: u32,
    arch: OppArchetype,
    policy: ContKnockPolicy,
    w: &ApexWeights,
    legal_knock_limit: u8,
    target_score: i32,
) -> bool {
    if dw == 0 {
        return true;
    }
    let legal = legal_knock_limit.min(10);
    if dw > legal {
        return false;
    }
    let target = target_score.max(20);
    let match_closing = my_score >= target - 8;

    match policy {
        ContKnockPolicy::GinHunt => {
            // Hunt Gin unless match-closing, final discard before void, or very early weak high-dw cashout
            if match_closing {
                return dw <= legal;
            }
            if stock_rem <= 2 {
                return dw <= (5u8.saturating_sub(opp_taken_count as u8)).min(legal);
            }
            stage <= 3 && dw >= 7 && opp_taken_count == 0
        }
        ContKnockPolicy::FastKnock => {
            let base: i32 = if stage <= 9 {
                legal as i32
            } else if stage <= 15 {
                (legal as i32).min(7) - (opp_taken_count as i32)
            } else {
                (legal as i32).min(5) - (opp_taken_count as i32)
            };
            let adj = if match_closing { 3 } else { 0 };
            dw <= (base + adj).clamp(0, legal as i32) as u8
        }
        ContKnockPolicy::Balanced => {
            let k_lim = dynamic_knock_limit_for_rules(
                stage,
                my_score,
                opp_score,
                opp_taken_count,
                arch,
                w,
                legal,
                target,
            );
            if dw > k_lim {
                return false;
            }
            // Empirical Gin-hunt zone (9 melded cards + single low deadwood card 1..=4):
            // Strong players HOLD 9-meld Gin draws mid-game instead of cashing out small knocks!
            if !match_closing && arch != OppArchetype::AggressiveKnocker && stock_rem > 4 && dw <= 4 && stage >= 4 && stage <= 16 {
                let (_, dead_m) = deadwood_and_dead_mask(h10);
                if dead_m.count_ones() <= 1 {
                    return false;
                }
            }
            true
        }
    }
}

/// Computes the score-aware knock deadwood threshold for Standard Gin (knock <= 10, target 100).
#[inline]
pub fn dynamic_knock_limit(
    stage: usize,
    my_score: i32,
    opp_score: i32,
    opp_taken_count: u32,
    arch: OppArchetype,
    w: &ApexWeights,
) -> u8 {
    dynamic_knock_limit_for_rules(stage, my_score, opp_score, opp_taken_count, arch, w, 10, 100)
}

/// Blazingly fast O(n) single-pass discard evaluator for an 11-card hand `h11`.
/// Returns `(best_discard_card, best_dw_after, best_discard_cost_lower_is_better)`.
/// Evaluates deadwood, melded-card preservation, live-out pairs/runs/gaps, triangles,
/// knock ballast, isolated high-card shedding, AND defensive discard safety in ~220ns!
#[inline]
pub fn best_discard_11(
    h11: u64,
    forbidden: i8,
    seen_mask: u64,
    opp_taken: u64,
    opp_disc: u64,
    opp_decl: u64,
    stage: usize,
    def_mult: f64,
    w: &ApexWeights,
) -> (u8, u8, f64) {
    let (all_dw, all_dead_mask) = deadwood_and_dead_mask(h11);
    let live_mask = !seen_mask & ((1u64 << 52) - 1);
    let stg = stage as f64;
    let out_mult = (1.0 - w.out_fade * stg).max(0.10);
    let dw_mult = w.dw_weight + w.dw_late_boost * stg;

    let mut cards = [0u8; 11];
    let mut dws = [0u8; 11];
    let mut is_dead = [false; 11];
    let mut n = 0usize;
    let mut m = h11;
    while m != 0 {
        let c = m.trailing_zeros() as u8;
        m &= m - 1;
        let rem = h11 ^ (1u64 << c);
        let dw = deadwood_mask(rem);
        // Immediate Gin check!
        if dw == 0 && c as i8 != forbidden {
            return (c, 0, -1000.0);
        }
        cards[n] = c;
        dws[n] = dw;
        // Card is unmelded in optimal 11-card partition if removing it drops dw by its exact face pts
        is_dead[n] = (all_dead_mask & (1u64 << c)) != 0 || dw == all_dw.saturating_sub(card_pts(c));
        n += 1;
    }

    // Compute per-dead-card keep equity (value LOST if we discard card i!) in one O(n^2) pass over dead cards only
    let mut keep_val = [0.0f64; 11];
    let mut conn_type = [0u8; 11]; // bit0 = pair, bit1 = suited partial
    let mut card_outs = [0.0f64; 11];

    for i in 0..n {
        if !is_dead[i] {
            // Card is inside a meld! If dws[i] == all_dw, it's the 4th card of a 4-card meld (still valuable!)
            keep_val[i] += w.meld_card_bonus * 0.65;
            continue;
        }
        let a = cards[i];
        let ra = a % 13;
        let sa = a / 13;
        for j in (i + 1)..n {
            if !is_dead[j] {
                continue;
            }
            let b = cards[j];
            let rb = b % 13;
            let sb = b / 13;
            if ra == rb {
                let mut live = 0.0f64;
                for os in 0..4u8 {
                    if os != sa && os != sb && (live_mask & (1u64 << (os * 13 + ra))) != 0 {
                        live += 1.0;
                    }
                }
                if live > 0.0 {
                    let v = w.pair_out * live * out_mult;
                    keep_val[i] += v;
                    keep_val[j] += v;
                    conn_type[i] |= 1;
                    conn_type[j] |= 1;
                    card_outs[i] += live;
                    card_outs[j] += live;
                }
            } else if sa == sb {
                let diff = if rb > ra { rb - ra } else { ra - rb };
                if diff == 1 {
                    let lo = ra.min(rb);
                    let hi = ra.max(rb);
                    let base = sa * 13;
                    let mut live = 0.0f64;
                    if lo >= 1 && (live_mask & (1u64 << (base + lo - 1))) != 0 {
                        live += 1.0;
                    }
                    if hi <= 11 && (live_mask & (1u64 << (base + hi + 1))) != 0 {
                        live += 1.0;
                    }
                    if live > 0.0 {
                        let v = w.adj_out * live * out_mult;
                        keep_val[i] += v;
                        keep_val[j] += v;
                        conn_type[i] |= 2;
                        conn_type[j] |= 2;
                        card_outs[i] += live;
                        card_outs[j] += live;
                    }
                } else if diff == 2 {
                    let mid = (ra + rb) / 2;
                    let base = sa * 13;
                    if (live_mask & (1u64 << (base + mid))) != 0 {
                        let v = w.gap_out * out_mult;
                        keep_val[i] += v;
                        keep_val[j] += v;
                        conn_type[i] |= 2;
                        conn_type[j] |= 2;
                        card_outs[i] += 1.0;
                        card_outs[j] += 1.0;
                    }
                }
            }
        }
    }

    // Add triangle hub bonus, meld-gap/4-card-split outs, center bias, knock ballast, and stage-gated defense!
    let melded_mask = h11 & !all_dead_mask;
    let mut best_i = 0usize;
    let mut best_cost = f64::INFINITY;
    let stg_def = if stg >= w.def_start_stage {
        def_mult
    } else {
        // Early game: only care about direct feeds to opponent's known taken cards!
        def_mult * 0.20
    };

    for i in 0..n {
        let c = cards[i];
        if c as i8 == forbidden {
            continue;
        }
        let r = c % 13;
        let s = c / 13;
        let base = s * 13;
        let pts = card_pts(c) as f64;
        let mut kv = keep_val[i];
        if is_dead[i] {
            if conn_type[i] == 3 {
                kv += w.triangle_bonus * card_outs[i].min(4.0) * out_mult;
            } else if conn_type[i] == 0 && pts >= 8.0 {
                kv -= w.high_isolated_pen * (pts - 6.0) * 0.25;
            }
            // Meld-gap out ("off-card next to our run"): e.g. we have 3-4-5♠ melded + 7♠ dead, 6♠ live!
            if melded_mask != 0 {
                let mut mg_outs = 0.0f64;
                if r >= 2
                    && (melded_mask & (1u64 << (base + r - 2))) != 0
                    && (live_mask & (1u64 << (base + r - 1))) != 0
                {
                    mg_outs += 1.0;
                }
                if r <= 10
                    && (melded_mask & (1u64 << (base + r + 2))) != 0
                    && (live_mask & (1u64 << (base + r + 1))) != 0
                {
                    mg_outs += 1.0;
                }
                // 4-card meld split out: dead card pairs with a card in a 4+ card meld (e.g. 5-6-7-8♠ + 8♥)
                for os in 0..4u8 {
                    if os != s {
                        let mc = os * 13 + r;
                        if (melded_mask & (1u64 << mc)) != 0
                            && deadwood_mask(h11 ^ (1u64 << mc)) == all_dw
                        {
                            // mc is a spare card of a 4+ card meld -> live remaining suits of rank r split it!
                            for ls in 0..4u8 {
                                if ls != s && ls != os && (live_mask & (1u64 << (ls * 13 + r))) != 0 {
                                    mg_outs += 0.85;
                                }
                            }
                        }
                    }
                }
                kv += w.meld_gap_out * mg_outs * out_mult;
            }
            if stage <= 10 && (3..=8).contains(&r) {
                kv += w.center_bonus * out_mult;
            }
            if pts <= 3.0 && dws[i] <= 20 {
                kv += w.knock_ballast;
            }
        }

        let danger = fast_discard_danger(c, seen_mask, opp_taken, opp_disc, opp_decl, stage, w);
        // Always guard strongly against feeding opponent's known taken cards even early!
        let eff_def = if opp_taken != 0 && danger > 2.2 { def_mult } else { stg_def };
        let cost = dw_mult * (dws[i] as f64) + kv + eff_def * danger * 0.35 - 0.001 * pts;
        if cost < best_cost {
            best_cost = cost;
            best_i = i;
        }
    }

    (cards[best_i], dws[best_i], best_cost)
}

/// Returns the top `K` (up to 3) discards by heuristic cost for an 11-card hand `h11`,
/// used by Stock Expectimax to compare multiple post-draw discards with neural value evaluation!
/// Returns `(cards, dws, count)` sorted best-first.
#[inline]
pub fn best_discard_11_top_k(
    h11: u64,
    forbidden: i8,
    seen_mask: u64,
    opp_taken: u64,
    opp_disc: u64,
    opp_decl: u64,
    stage: usize,
    def_mult: f64,
    w: &ApexWeights,
    root_danger: Option<&[f64; 52]>,
    knock_limit: u8,
) -> ([u8; 3], [u8; 3], usize) {
    let (all_dw, all_dead_mask) = deadwood_and_dead_mask(h11);
    let live_mask = !seen_mask & ((1u64 << 52) - 1);
    let stg = stage as f64;
    let out_mult = (1.0 - w.out_fade * stg).max(0.10);
    let dw_mult = w.dw_weight + w.dw_late_boost * stg;

    let mut cards = [0u8; 11];
    let mut dws = [0u8; 11];
    let mut is_dead = [false; 11];
    let mut n = 0usize;
    let mut m = h11;
    while m != 0 {
        let c = m.trailing_zeros() as u8;
        m &= m - 1;
        let rem = h11 ^ (1u64 << c);
        let dw = deadwood_mask(rem);
        if dw == 0 && c as i8 != forbidden {
            return ([c, 0, 0], [0, 0, 0], 1);
        }
        cards[n] = c;
        dws[n] = dw;
        is_dead[n] = (all_dead_mask & (1u64 << c)) != 0 || dw == all_dw.saturating_sub(card_pts(c));
        n += 1;
    }

    let mut keep_val = [0.0f64; 11];
    let mut conn_type = [0u8; 11];
    let mut card_outs = [0.0f64; 11];
    for i in 0..n {
        if !is_dead[i] {
            keep_val[i] += w.meld_card_bonus * 0.65;
            continue;
        }
        let a = cards[i];
        let ra = a % 13;
        let sa = a / 13;
        for j in (i + 1)..n {
            if !is_dead[j] { continue; }
            let b = cards[j];
            let rb = b % 13;
            let sb = b / 13;
            if ra == rb {
                let mut live = 0.0f64;
                for os in 0..4u8 {
                    if os != sa && os != sb && (live_mask & (1u64 << (os * 13 + ra))) != 0 {
                        live += 1.0;
                    }
                }
                if live > 0.0 {
                    let v = w.pair_out * live * out_mult;
                    keep_val[i] += v; keep_val[j] += v;
                    conn_type[i] |= 1; conn_type[j] |= 1;
                    card_outs[i] += live; card_outs[j] += live;
                }
            } else if sa == sb {
                let diff = if rb > ra { rb - ra } else { ra - rb };
                if diff == 1 {
                    let lo = ra.min(rb);
                    let hi = ra.max(rb);
                    let base = sa * 13;
                    let mut live = 0.0f64;
                    if lo >= 1 && (live_mask & (1u64 << (base + lo - 1))) != 0 { live += 1.0; }
                    if hi <= 11 && (live_mask & (1u64 << (base + hi + 1))) != 0 { live += 1.0; }
                    if live > 0.0 {
                        let v = w.adj_out * live * out_mult;
                        keep_val[i] += v; keep_val[j] += v;
                        conn_type[i] |= 2; conn_type[j] |= 2;
                        card_outs[i] += live; card_outs[j] += live;
                    }
                } else if diff == 2 {
                    let mid = (ra + rb) / 2;
                    let base = sa * 13;
                    if (live_mask & (1u64 << (base + mid))) != 0 {
                        let v = w.gap_out * out_mult;
                        keep_val[i] += v; keep_val[j] += v;
                        conn_type[i] |= 2; conn_type[j] |= 2;
                        card_outs[i] += 1.0; card_outs[j] += 1.0;
                    }
                }
            }
        }
    }

    let melded_mask = h11 & !all_dead_mask;
    let stg_def = if stg >= w.def_start_stage { def_mult } else { def_mult * 0.22 };
    let mut scored = [(f64::INFINITY, 0u8, 0u8); 11];
    let mut sn = 0usize;

    for i in 0..n {
        let c = cards[i];
        if c as i8 == forbidden { continue; }
        let r = c % 13;
        let s = c / 13;
        let base = s * 13;
        let pts = card_pts(c) as f64;
        let mut kv = keep_val[i];
        if is_dead[i] {
            if conn_type[i] == 3 {
                kv += w.triangle_bonus * card_outs[i].min(4.0) * out_mult;
            } else if conn_type[i] == 0 && pts >= 8.0 {
                kv -= w.high_isolated_pen * (pts - 6.0) * 0.25;
            }
            if melded_mask != 0 {
                let mut mg_outs = 0.0f64;
                if r >= 2 && (melded_mask & (1u64 << (base + r - 2))) != 0 && (live_mask & (1u64 << (base + r - 1))) != 0 {
                    mg_outs += 1.0;
                }
                if r <= 10 && (melded_mask & (1u64 << (base + r + 2))) != 0 && (live_mask & (1u64 << (base + r + 1))) != 0 {
                    mg_outs += 1.0;
                }
                kv += w.meld_gap_out * mg_outs * out_mult;
            }
            if stage <= 10 && (3..=8).contains(&r) {
                kv += w.center_bonus * out_mult;
            }
            if knock_limit >= 1 && pts <= 3.0 && dws[i] <= knock_limit.saturating_add(10) {
                kv += w.knock_ballast;
            }
        }
        let fast_d = fast_discard_danger(c, seen_mask, opp_taken, opp_disc, opp_decl, stage, w);
        let danger = if let Some(rd) = root_danger {
            0.60 * fast_d + 0.40 * (rd[c as usize] * 4.5)
        } else {
            fast_d
        };
        let eff_def = if opp_taken != 0 && danger > 2.2 { def_mult } else { stg_def };
        let cost = dw_mult * (dws[i] as f64) + kv + eff_def * danger * 0.35 - 0.001 * pts;
        scored[sn] = (cost, c, dws[i]);
        sn += 1;
    }

    scored[..sn].sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let k = sn.min(3);
    let mut out_c = [0u8; 3];
    let mut out_dw = [0u8; 3];
    for idx in 0..k {
        out_c[idx] = scored[idx].1;
        out_dw[idx] = scored[idx].2;
    }
    (out_c, out_dw, k)
}

/// Superhuman fast policy used inside rollouts (both for our Apex continuation AND strong opponent archetypes).
/// Optional `root_danger` injects our Bayesian root card-danger beliefs on early rollout plies!
/// Zero heap allocations, ~250 nanoseconds per decision!
#[inline]
pub fn apex_rollout_action(
    st: &FastState,
    my_score: i32,
    opp_score: i32,
    arch: OppArchetype,
    w: &ApexWeights,
) -> Action {
    apex_rollout_action_with_policy(st, my_score, opp_score, arch, ContKnockPolicy::Balanced, w, None)
}

#[inline]
pub fn apex_rollout_action_with_belief(
    st: &FastState,
    my_score: i32,
    opp_score: i32,
    arch: OppArchetype,
    w: &ApexWeights,
    root_danger: Option<&[f64; 52]>,
) -> Action {
    apex_rollout_action_with_policy(st, my_score, opp_score, arch, ContKnockPolicy::Balanced, w, root_danger)
}

#[inline]
pub fn apex_rollout_action_with_policy(
    st: &FastState,
    my_score: i32,
    opp_score: i32,
    arch: OppArchetype,
    policy: ContKnockPolicy,
    w: &ApexWeights,
    root_danger: Option<&[f64; 52]>,
) -> Action {
    let p = st.turn as usize;
    let opp = 1 - p;
    let h_mask = st.hands[p];
    let stage = st.stage();
    let seen_mask = h_mask | st.pile_mask;
    let opp_taken = st.opp_taken_mask[opp];
    let opp_disc = st.opp_disc_mask[opp];
    let opp_decl = st.opp_decl_mask[opp];
    let def_mult = match arch {
        OppArchetype::DefensiveMaster => (w.def_base + w.def_stage_slope * stage as f64) * 1.45,
        OppArchetype::AggressiveKnocker => (w.def_base + w.def_stage_slope * stage as f64) * 0.45,
        _ => w.def_base + w.def_stage_slope * stage as f64,
    };
    let k_limit = dynamic_knock_limit_for_rules(
        stage,
        my_score,
        opp_score,
        opp_taken.count_ones(),
        arch,
        w,
        st.knock_limit,
        st.target_score,
    );

    match st.phase {
        Phase::Forced => Action::Stock,
        Phase::First | Phase::Draw => {
            let top = st.top_pile();
            let cur_dw = deadwood_mask(h_mask);
            let h11 = h_mask | (1u64 << top);
            let dw11 = deadwood_mask(h11);

            if dw11 <= cur_dw {
                let seen_after = seen_mask | (1u64 << top);
                let (best_c, best_dw, _) = best_discard_11(
                    h11,
                    top as i8,
                    seen_after,
                    opp_taken,
                    opp_disc,
                    opp_decl,
                    stage,
                    def_mult,
                    w,
                );
                if best_dw == 0
                    || should_knock_rollout(
                        h11 ^ (1u64 << best_c),
                        best_dw,
                        stage,
                        st.stock_remaining(),
                        my_score,
                        opp_score,
                        opp_taken.count_ones(),
                        arch,
                        policy,
                        w,
                        st.knock_limit,
                        st.target_score,
                    )
                {
                    return Action::Take;
                }
                let drop = cur_dw as f64 - best_dw as f64;
                if drop >= w.take_reveal_cost {
                    return Action::Take;
                }
            } else {
                let top_pts = card_pts(top);
                if st.knock_limit >= 1 && top_pts <= 5 && cur_dw <= k_limit + 10 {
                    let mut min_dw = 255u8;
                    let mut min_c = 0u8;
                    let mut m = h_mask;
                    while m != 0 {
                        let c = m.trailing_zeros() as u8;
                        m &= m - 1;
                        let d = deadwood_mask(h11 ^ (1u64 << c));
                        if d < min_dw {
                            min_dw = d;
                            min_c = c;
                        }
                    }
                    if min_dw == 0
                        || (cur_dw > k_limit
                            && should_knock_rollout(
                                h11 ^ (1u64 << min_c),
                                min_dw,
                                stage,
                                st.stock_remaining(),
                                my_score,
                                opp_score,
                                opp_taken.count_ones(),
                                arch,
                                policy,
                                w,
                                st.knock_limit,
                                st.target_score,
                            ))
                    {
                        return Action::Take;
                    }
                    if (cur_dw as f64 - min_dw as f64) >= w.take_nonmeld_bar {
                        return Action::Take;
                    }
                }
            }

            if st.phase == Phase::First {
                Action::Pass
            } else {
                Action::Stock
            }
        }
        Phase::Disc => {
            let (best_c, best_dw) = if let Some(rd) = root_danger {
                best_discard_11_with_belief(
                    h_mask,
                    st.taken,
                    seen_mask,
                    opp_taken,
                    opp_disc,
                    opp_decl,
                    stage,
                    def_mult,
                    w,
                    rd,
                )
            } else {
                let (c, d, _) = best_discard_11(
                    h_mask,
                    st.taken,
                    seen_mask,
                    opp_taken,
                    opp_disc,
                    opp_decl,
                    stage,
                    def_mult,
                    w,
                );
                (c, d)
            };
            let knock = should_knock_rollout(
                h_mask ^ (1u64 << best_c),
                best_dw,
                stage,
                st.stock_remaining(),
                my_score,
                opp_score,
                opp_taken.count_ones(),
                arch,
                policy,
                w,
                st.knock_limit,
                st.target_score,
            );
            Action::Disc { c: best_c, knock }
        }
        Phase::Over => Action::Pass,
    }
}

#[inline]
fn best_discard_11_with_belief(
    h11: u64,
    forbidden: i8,
    seen_mask: u64,
    opp_taken: u64,
    opp_disc: u64,
    opp_decl: u64,
    stage: usize,
    def_mult: f64,
    w: &ApexWeights,
    root_danger: &[f64; 52],
) -> (u8, u8) {
    let (all_dw, all_dead_mask) = deadwood_and_dead_mask(h11);
    let live_mask = !seen_mask & ((1u64 << 52) - 1);
    let stg = stage as f64;
    let out_mult = (1.0 - w.out_fade * stg).max(0.10);
    let dw_mult = w.dw_weight + w.dw_late_boost * stg;

    let mut cards = [0u8; 11];
    let mut dws = [0u8; 11];
    let mut is_dead = [false; 11];
    let mut n = 0usize;
    let mut m = h11;
    while m != 0 {
        let c = m.trailing_zeros() as u8;
        m &= m - 1;
        let rem = h11 ^ (1u64 << c);
        let dw = deadwood_mask(rem);
        if dw == 0 && c as i8 != forbidden {
            return (c, 0);
        }
        cards[n] = c;
        dws[n] = dw;
        is_dead[n] = (all_dead_mask & (1u64 << c)) != 0 || dw == all_dw.saturating_sub(card_pts(c));
        n += 1;
    }

    let mut keep_val = [0.0f64; 11];
    let mut conn_type = [0u8; 11];
    let mut card_outs = [0.0f64; 11];

    for i in 0..n {
        if !is_dead[i] {
            keep_val[i] += w.meld_card_bonus * 0.65;
            continue;
        }
        let a = cards[i];
        let ra = a % 13;
        let sa = a / 13;
        for j in (i + 1)..n {
            if !is_dead[j] {
                continue;
            }
            let b = cards[j];
            let rb = b % 13;
            let sb = b / 13;
            if ra == rb {
                let mut live = 0.0f64;
                for os in 0..4u8 {
                    if os != sa && os != sb && (live_mask & (1u64 << (os * 13 + ra))) != 0 {
                        live += 1.0;
                    }
                }
                if live > 0.0 {
                    let v = w.pair_out * live * out_mult;
                    keep_val[i] += v;
                    keep_val[j] += v;
                    conn_type[i] |= 1;
                    conn_type[j] |= 1;
                    card_outs[i] += live;
                    card_outs[j] += live;
                }
            } else if sa == sb {
                let diff = if rb > ra { rb - ra } else { ra - rb };
                if diff == 1 {
                    let lo = ra.min(rb);
                    let hi = ra.max(rb);
                    let base = sa * 13;
                    let mut live = 0.0f64;
                    if lo >= 1 && (live_mask & (1u64 << (base + lo - 1))) != 0 {
                        live += 1.0;
                    }
                    if hi <= 11 && (live_mask & (1u64 << (base + hi + 1))) != 0 {
                        live += 1.0;
                    }
                    if live > 0.0 {
                        let v = w.adj_out * live * out_mult;
                        keep_val[i] += v;
                        keep_val[j] += v;
                        conn_type[i] |= 2;
                        conn_type[j] |= 2;
                        card_outs[i] += live;
                        card_outs[j] += live;
                    }
                } else if diff == 2 {
                    let mid = (ra + rb) / 2;
                    let base = sa * 13;
                    if (live_mask & (1u64 << (base + mid))) != 0 {
                        let v = w.gap_out * out_mult;
                        keep_val[i] += v;
                        keep_val[j] += v;
                        conn_type[i] |= 2;
                        conn_type[j] |= 2;
                        card_outs[i] += 1.0;
                        card_outs[j] += 1.0;
                    }
                }
            }
        }
    }

    let melded_mask = h11 & !all_dead_mask;
    let mut best_i = 0usize;
    let mut best_cost = f64::INFINITY;
    let stg_def = if stg >= w.def_start_stage { def_mult } else { def_mult * 0.25 };

    for i in 0..n {
        let c = cards[i];
        if c as i8 == forbidden {
            continue;
        }
        let r = c % 13;
        let s = c / 13;
        let base = s * 13;
        let pts = card_pts(c) as f64;
        let mut kv = keep_val[i];
        if is_dead[i] {
            if conn_type[i] == 3 {
                kv += w.triangle_bonus * card_outs[i].min(4.0) * out_mult;
            } else if conn_type[i] == 0 && pts >= 8.0 {
                kv -= w.high_isolated_pen * (pts - 6.0) * 0.25;
            }
            if melded_mask != 0 {
                let mut mg_outs = 0.0f64;
                if r >= 2
                    && (melded_mask & (1u64 << (base + r - 2))) != 0
                    && (live_mask & (1u64 << (base + r - 1))) != 0
                {
                    mg_outs += 1.0;
                }
                if r <= 10
                    && (melded_mask & (1u64 << (base + r + 2))) != 0
                    && (live_mask & (1u64 << (base + r + 1))) != 0
                {
                    mg_outs += 1.0;
                }
                // 4-card meld split out parity with best_discard_11
                for os in 0..4u8 {
                    if os != s {
                        let mc = os * 13 + r;
                        if (melded_mask & (1u64 << mc)) != 0
                            && deadwood_mask(h11 ^ (1u64 << mc)) == all_dw
                        {
                            for ls in 0..4u8 {
                                if ls != s && ls != os && (live_mask & (1u64 << (ls * 13 + r))) != 0 {
                                    mg_outs += 0.85;
                                }
                            }
                        }
                    }
                }
                kv += w.meld_gap_out * mg_outs * out_mult;
            }
            if stage <= 10 && (3..=8).contains(&r) {
                kv += w.center_bonus * out_mult;
            }
            if pts <= 3.0 && dws[i] <= 20 {
                kv += w.knock_ballast;
            }
        }

        let fast_d = fast_discard_danger(c, seen_mask, opp_taken, opp_disc, opp_decl, stage, w);
        // Blend exact Bayesian root danger (0..1 -> scaled to 0..5) into early rollout defense!
        let bayes_d = root_danger[c as usize] * 4.5;
        let danger = 0.60 * fast_d + 0.40 * bayes_d;
        let eff_def = if opp_taken != 0 && danger > 2.2 { def_mult } else { stg_def };
        let cost = dw_mult * (dws[i] as f64) + kv + eff_def * danger * 0.35 - 0.001 * pts;
        if cost < best_cost {
            best_cost = cost;
            best_i = i;
        }
    }

    (cards[best_i], dws[best_i])
}
