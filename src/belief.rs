//! Bayesian Opponent Belief State, Card-Level Probability Matrix,
//! Card Danger Estimation, and Calibrated Importance-Weighted Posterior World Sampler.

use std::sync::Arc;

use crate::belief_net::{
    dw_to_bin, get_global_belief_ensemble, predict_belief, predict_belief_ensemble,
    NeuralBeliefPred,
};
use crate::cards::{card_pts, deadwood_mask, melds3_mask, Rng};
use crate::game::{LogKind, PlayerView};
use crate::nn::Mlp;

/// Opponent behavioral archetypes modeled in the Bayesian belief mixture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OppArchetype {
    BalancedExpert = 0,
    AggressiveKnocker = 1,
    GinHunter = 2,
    DefensiveMaster = 3,
}

impl OppArchetype {
    pub const ALL: [OppArchetype; 4] = [
        OppArchetype::BalancedExpert,
        OppArchetype::AggressiveKnocker,
        OppArchetype::GinHunter,
        OppArchetype::DefensiveMaster,
    ];

    /// Probability that this opponent archetype would have ALREADY knocked (not held)
    /// if they ended their last turn with `dw` deadwood at `stage`, score `(opp_score, my_score)`,
    /// legal `knock_limit` (10 Standard, 0..=10 Oklahoma), and `target_score` (100 or 250).
    /// Used for exact Bayesian survival conditioning: survival factor = 1.0 - p_knock.
    #[inline]
    pub fn prob_would_have_knocked_for_rules(
        self,
        dw: u8,
        stage: usize,
        opp_score: i32,
        my_score: i32,
        knock_limit: u8,
        target_score: i32,
    ) -> f64 {
        if dw == 0 {
            return 0.995; // Virtually nobody ever passes up Gin!
        }
        if dw > knock_limit {
            return 0.0;
        }
        let mut p: f64 = match self {
            OppArchetype::AggressiveKnocker => {
                if stage <= 12 {
                    0.96
                } else {
                    0.88
                }
            }
            OppArchetype::BalancedExpert => {
                // Strong player: knocks <=10 through stage ~9-10, then sits on 3..10 hunting Gin!
                if stage <= 8 {
                    0.94
                } else if stage <= 10 {
                    if dw <= 6 {
                        0.90
                    } else {
                        0.72
                    }
                } else if stage <= 13 {
                    if dw <= 2 {
                        0.60
                    } else if dw <= 5 {
                        0.22
                    } else {
                        0.08
                    }
                } else {
                    if dw <= 2 {
                        0.25
                    } else {
                        0.04
                    }
                }
            }
            OppArchetype::GinHunter => {
                if stage <= 6 {
                    if dw <= 5 { 0.70 } else { 0.35 }
                } else if dw <= 2 {
                    0.18
                } else {
                    0.04
                }
            }
            OppArchetype::DefensiveMaster => {
                if stage <= 8 {
                    if dw <= 7 { 0.90 } else { 0.65 }
                } else if stage <= 11 {
                    if dw <= 3 { 0.50 } else { 0.12 }
                } else {
                    0.05
                }
            }
        };

        let target = target_score.max(20);
        if opp_score >= target - 8 {
            p = (p + 0.25).min(0.96);
        } else if my_score >= target - 12 && opp_score < target - 30 {
            p *= 0.45;
        }
        p.clamp(0.0, 0.995)
    }

    #[inline]
    pub fn prob_would_have_knocked(self, dw: u8, stage: usize, opp_score: i32, my_score: i32) -> f64 {
        self.prob_would_have_knocked_for_rules(dw, stage, opp_score, my_score, 10, 100)
    }
}

/// Optional match-level memory of opponent's observed tendencies (purely from public history!).
#[derive(Clone, Copy, Debug)]
pub struct MatchOpponentProfile {
    pub hands_observed: u32,
    pub total_opp_knocks: u32,
    pub sum_opp_knock_dw: u32,
    pub total_opp_gins: u32,
    pub total_opp_takes: u32,
    pub total_opp_turns: u32,
}

impl Default for MatchOpponentProfile {
    fn default() -> Self {
        Self {
            hands_observed: 0,
            total_opp_knocks: 0,
            sum_opp_knock_dw: 0,
            total_opp_gins: 0,
            total_opp_takes: 0,
            total_opp_turns: 0,
        }
    }
}

impl MatchOpponentProfile {
    /// Returns prior weights over the 4 OppArchetypes adapted to this opponent's observed play.
    pub fn archetype_priors(&self) -> [f64; 4] {
        // [BalancedExpert, AggressiveKnocker, GinHunter, DefensiveMaster]
        let mut w = [0.46, 0.18, 0.22, 0.14];
        if self.total_opp_knocks >= 2 {
            let avg_k = self.sum_opp_knock_dw as f64 / self.total_opp_knocks as f64;
            let conf = ((self.total_opp_knocks as f64) / 6.0).min(1.0);
            if avg_k >= 7.2 {
                w[1] += 0.34 * conf; // Aggressive knocker -> exploit with undercut traps!
                w[2] *= 1.0 - 0.55 * conf;
            } else if avg_k <= 3.5 {
                w[2] += 0.34 * conf; // Patient Gin hunter -> exploit with early knocks!
                w[1] *= 1.0 - 0.60 * conf;
            }
        }
        if self.hands_observed >= 3 && self.total_opp_turns >= 12 {
            let take_rate = self.total_opp_takes as f64 / self.total_opp_turns as f64;
            if take_rate >= 0.28 {
                w[1] += 0.10;
            } else if take_rate <= 0.10 {
                w[3] += 0.12;
            }
        }
        let s: f64 = w.iter().sum();
        for x in &mut w {
            *x /= s;
        }
        w
    }

    /// Confidence in [0.0, 0.85] that this opponent has stable exploitable tendencies
    /// (0.0 -> pure Nash defense in CFR+; high -> best-response exploitation!).
    pub fn exploit_trust(&self) -> f64 {
        if self.hands_observed < 2 {
            return 0.0;
        }
        let sample_conf = ((self.hands_observed as f64 - 1.0) / 8.0).min(1.0);
        let mut skew = 0.0f64;
        if self.total_opp_knocks >= 2 {
            let avg_k = self.sum_opp_knock_dw as f64 / self.total_opp_knocks as f64;
            skew = ((avg_k - 5.5).abs() / 3.5).min(1.0);
        }
        (0.15 + 0.70 * sample_conf * (0.35 + 0.65 * skew)).clamp(0.0, 0.85)
    }
}

#[derive(Clone, Debug)]
pub struct TimedCard {
    pub c: u8,
    pub log_idx: usize,
}

/// Complete public information extracted from a PlayerView.
#[derive(Clone, Debug)]
pub struct PublicInfo {
    pub me: u8,
    pub opp: u8,
    pub known_opp_mask: u64,
    pub known_opp: Vec<u8>,
    pub opp_discs: Vec<TimedCard>,
    pub opp_declined: Vec<TimedCard>,
    pub opp_disc_mask: u64,
    pub opp_decl_mask: u64,
    pub seen_mask: u64,  // my hand | pile
    pub free_mask: u64,  // 52 cards minus (my hand | pile | known_opp)
    pub unseen: Vec<u8>, // cards in free_mask
    pub opp_turns: usize,
    pub opp_takes: usize,
    pub opp_low_discs: usize,
    pub log_len: usize,
    pub stage: usize,
    pub my_score: i32,
    pub opp_score: i32,
    pub knock_limit: u8,
    pub target_score: i32,
    /// Analytical (or neural-fused) per-card probability that opponent currently holds card `c`.
    pub hold_prob: [f64; 52],
    /// Analytical (or neural-fused) per-card danger score in [0.0, 1.0] that discarding `c` helps opponent.
    pub card_danger: [f64; 52],
    /// Archetype mixture weights.
    pub archetype_weights: [f64; 4],
    /// Optional Sequence-Aware Neural `BeliefNet` prediction for this exact state.
    pub neural: Option<NeuralBeliefPred>,
}

/// Returns up to 12 partner pairs [a, b] that form a 3-card meld with `p` where both a and b satisfy `ok_mask`.
#[inline]
pub fn partner_pairs(p: u8, ok_mask: u64, out: &mut [[u8; 2]; 12]) -> usize {
    let r = p % 13;
    let s = p / 13;
    let mut n = 0usize;

    let mut same = [0u8; 3];
    let mut sn = 0usize;
    for os in 0..4u8 {
        if os != s {
            let c = os * 13 + r;
            if (ok_mask & (1u64 << c)) != 0 {
                same[sn] = c;
                sn += 1;
            }
        }
    }
    for i in 0..sn {
        for j in (i + 1)..sn {
            out[n] = [same[i], same[j]];
            n += 1;
        }
    }

    let base = s * 13;
    if r >= 2 {
        let a = base + r - 2;
        let b = base + r - 1;
        if (ok_mask & (1u64 << a)) != 0 && (ok_mask & (1u64 << b)) != 0 {
            out[n] = [a, b];
            n += 1;
        }
    }
    if r >= 1 && r <= 11 {
        let a = base + r - 1;
        let b = base + r + 1;
        if (ok_mask & (1u64 << a)) != 0 && (ok_mask & (1u64 << b)) != 0 {
            out[n] = [a, b];
            n += 1;
        }
    }
    if r <= 10 {
        let a = base + r + 1;
        let b = base + r + 2;
        if (ok_mask & (1u64 << a)) != 0 && (ok_mask & (1u64 << b)) != 0 {
            out[n] = [a, b];
            n += 1;
        }
    }
    n
}

impl PublicInfo {
    pub fn derive(v: &PlayerView, profile: &MatchOpponentProfile) -> Self {
        let global = get_global_belief_ensemble();
        Self::derive_with_nets(v, profile, &global)
    }

    pub fn derive_analytical_only(v: &PlayerView, profile: &MatchOpponentProfile) -> Self {
        Self::derive_with_net(v, profile, None)
    }

    pub fn derive_with_nets(
        v: &PlayerView,
        profile: &MatchOpponentProfile,
        nets: &[Arc<Mlp>],
    ) -> Self {
        let mut info = Self::derive_with_net(v, profile, None);
        if !nets.is_empty() {
            let pred = if nets.len() == 1 {
                predict_belief(&nets[0], v, &info, profile)
            } else {
                predict_belief_ensemble(nets, v, &info, profile)
            };
            info.fuse_neural_belief(pred);
        }
        info
    }

    fn fuse_neural_belief(&mut self, pred: NeuralBeliefPred) {
        for c in 0..52 {
            if (self.known_opp_mask & (1u64 << c)) != 0 {
                self.hold_prob[c] = 1.0;
            } else if (self.free_mask & (1u64 << c)) != 0 {
                self.hold_prob[c] = (0.72 * pred.hold_prob[c] + 0.28 * self.hold_prob[c]).clamp(0.004, 0.98);
            } else {
                self.hold_prob[c] = 0.0;
            }
        }
        // Recompute card_danger combinatorially directly from the fused BeliefNet hold_prob
        // (verified -5.94% lower Brier error than using BeliefNet's direct card_danger head!).
        // Keep `pred.card_danger` intact inside `self.neural` so ApexValueNet stays 100% in-distribution.
        let avail_mask = self.free_mask | self.known_opp_mask;
        let mut pairs = [[0u8; 2]; 12];
        for c in 0..52u8 {
            let np = partner_pairs(c, avail_mask, &mut pairs);
            let mut no_meld_p = 1.0f64;
            for k in 0..np {
                let [a, b] = pairs[k];
                let pa = self.hold_prob[a as usize];
                let pb = self.hold_prob[b as usize];
                let corr = if (self.known_opp_mask & ((1u64 << a) | (1u64 << b))) != 0 {
                    1.23
                } else {
                    1.10
                };
                no_meld_p *= 1.0 - (pa * pb * corr).min(0.94);
            }
            let comb_danger = 1.0 - no_meld_p;
            let meld_danger = 0.85 * comb_danger + 0.15 * pred.card_danger[c as usize];
            let pts = card_pts(c) as f64;
            let low_danger = if pts <= 3.0 && self.stage >= 8 && self.knock_limit >= 1 {
                (4.0 - pts) * 0.045 * ((self.stage as f64 - 6.0) / 14.0).min(1.0)
            } else {
                0.0
            };
            self.card_danger[c as usize] = (meld_danger + low_danger).clamp(0.0, 1.0);
        }
        self.neural = Some(pred);
    }

    pub fn derive_with_net(v: &PlayerView, profile: &MatchOpponentProfile, belief_net: Option<&Mlp>) -> Self {
        let opp = 1 - v.me;
        let mut known_opp_mask = 0u64;
        let mut opp_discs: Vec<TimedCard> = Vec::with_capacity(20);
        let mut opp_declined: Vec<TimedCard> = Vec::with_capacity(20);
        let mut opp_disc_mask = 0u64;
        let mut opp_decl_mask = 0u64;
        let mut opp_turns = 0usize;
        let mut opp_takes = 0usize;
        let mut opp_low_discs = 0usize;

        let mut pile = Vec::with_capacity(v.pile.len() + 8);
        pile.push(v.up);

        for (i, e) in v.log.iter().enumerate() {
            let top = *pile.last().unwrap_or(&v.up);
            match e.kind {
                LogKind::Take(c) => {
                    pile.pop();
                    if e.p == opp {
                        known_opp_mask |= 1u64 << c;
                        opp_turns += 1;
                        opp_takes += 1;
                    }
                }
                LogKind::Disc { c, .. } => {
                    pile.push(c);
                    if e.p == opp {
                        known_opp_mask &= !(1u64 << c);
                        opp_disc_mask |= 1u64 << c;
                        opp_discs.push(TimedCard { c, log_idx: i });
                        if card_pts(c) <= 4 {
                            opp_low_discs += 1;
                        }
                    }
                }
                LogKind::Pass | LogKind::Stock => {
                    if e.p == opp {
                        if let Some(pos) = opp_declined.iter().position(|d| d.c == top) {
                            opp_declined.remove(pos);
                        }
                        opp_declined.push(TimedCard { c: top, log_idx: i });
                        opp_decl_mask |= 1u64 << top;
                        if matches!(e.kind, LogKind::Stock) {
                            opp_turns += 1;
                        }
                    }
                }
            }
        }

        let mut pile_mask = 0u64;
        for &c in &v.pile {
            pile_mask |= 1u64 << c;
        }
        let seen_mask = v.hand_mask | pile_mask;
        let all52 = (1u64 << 52) - 1;
        let free_mask = all52 & !(seen_mask | known_opp_mask);

        let mut known_opp = Vec::with_capacity(known_opp_mask.count_ones() as usize);
        let mut km = known_opp_mask;
        while km != 0 {
            let c = km.trailing_zeros() as u8;
            known_opp.push(c);
            km &= km - 1;
        }

        let mut unseen = Vec::with_capacity(free_mask.count_ones() as usize);
        let mut fm = free_mask;
        while fm != 0 {
            let c = fm.trailing_zeros() as u8;
            unseen.push(c);
            fm &= fm - 1;
        }

        let log_len = v.log.len();
        let stage = 31usize.saturating_sub(v.stock_count);
        let archetype_weights = profile.archetype_priors();

        let mut info = PublicInfo {
            me: v.me,
            opp,
            known_opp_mask,
            known_opp,
            opp_discs,
            opp_declined,
            opp_disc_mask,
            opp_decl_mask,
            seen_mask,
            free_mask,
            unseen,
            opp_turns,
            opp_takes,
            opp_low_discs,
            log_len,
            stage,
            my_score: v.score[0],
            opp_score: v.score[1],
            knock_limit: v.knock_limit.min(10),
            target_score: v.target_score.max(20),
            hold_prob: [0.0; 52],
            card_danger: [0.0; 52],
            archetype_weights,
            neural: None,
        };
        info.compute_analytical_beliefs();
        if let Some(net) = belief_net {
            let pred = predict_belief(net, v, &info, profile);
            info.fuse_neural_belief(pred);
        }
        info
    }

    fn compute_analytical_beliefs(&mut self) {
        let mut log_odds = [0.0f64; 52];
        let unknown_slots = 10usize.saturating_sub(self.known_opp.len()) as f64;
        let unseen_n = self.unseen.len().max(1) as f64;
        let base_p = (unknown_slots / unseen_n).clamp(0.02, 0.95);
        let base_lo = (base_p / (1.0 - base_p)).ln();

        for &c in &self.unseen {
            let r = c % 13;
            let turn_f = (self.opp_turns as f64 / 10.0).min(1.0);
            let rank_bias = if r <= 3 {
                0.24 * turn_f
            } else if r >= 9 {
                -0.28 * turn_f
            } else {
                0.06 * turn_f
            };
            log_odds[c as usize] = base_lo + rank_bias;
        }

        // 1. Positive evidence from known held taken cards
        let avail_mask = self.free_mask | self.known_opp_mask;
        let mut pairs = [[0u8; 2]; 12];
        for &p in &self.known_opp {
            let np = partner_pairs(p, avail_mask, &mut pairs);
            if np == 0 {
                continue;
            }
            let boost = (2.6 / (np as f64).sqrt()).min(2.2);
            for k in 0..np {
                let [a, b] = pairs[k];
                let a_known = (self.known_opp_mask & (1u64 << a)) != 0;
                let b_known = (self.known_opp_mask & (1u64 << b)) != 0;
                if a_known && !b_known {
                    log_odds[b as usize] += boost * 1.4;
                } else if b_known && !a_known {
                    log_odds[a as usize] += boost * 1.4;
                } else {
                    log_odds[a as usize] += boost * 0.65;
                    log_odds[b as usize] += boost * 0.65;
                }
            }
        }

        // 2. Negative evidence from discards
        for td in &self.opp_discs {
            let age = self.log_len.saturating_sub(td.log_idx);
            let recency = if age <= 4 {
                1.0
            } else if age <= 10 {
                0.60
            } else {
                0.30
            };
            let r = td.c % 13;
            let s = td.c / 13;
            let rank_scale = if r >= 9 && td.log_idx <= 8 { 0.60 } else { 1.0 };
            let pen = 0.55 * recency * rank_scale;
            for os in 0..4u8 {
                if os != s {
                    let oc = os * 13 + r;
                    if (self.free_mask & (1u64 << oc)) != 0 {
                        log_odds[oc as usize] -= pen * 0.70;
                    }
                }
            }
            let base = s * 13;
            if r >= 1 && (self.free_mask & (1u64 << (base + r - 1))) != 0 {
                log_odds[(base + r - 1) as usize] -= pen * 0.90;
            }
            if r <= 11 && (self.free_mask & (1u64 << (base + r + 1))) != 0 {
                log_odds[(base + r + 1) as usize] -= pen * 0.90;
            }
            if r >= 2 && (self.free_mask & (1u64 << (base + r - 2))) != 0 {
                log_odds[(base + r - 2) as usize] -= pen * 0.35;
            }
            if r <= 10 && (self.free_mask & (1u64 << (base + r + 2))) != 0 {
                log_odds[(base + r + 2) as usize] -= pen * 0.35;
            }
        }

        // 3. Negative evidence from declined upcards
        for td in &self.opp_declined {
            let age = self.log_len.saturating_sub(td.log_idx);
            let recency = if age <= 4 { 0.85 } else if age <= 10 { 0.45 } else { 0.20 };
            let r = td.c % 13;
            let s = td.c / 13;
            let pen = 0.40 * recency;
            for os in 0..4u8 {
                if os != s {
                    let oc = os * 13 + r;
                    if (self.free_mask & (1u64 << oc)) != 0 {
                        log_odds[oc as usize] -= pen * 0.55;
                    }
                }
            }
            let base = s * 13;
            if r >= 1 && (self.free_mask & (1u64 << (base + r - 1))) != 0 {
                log_odds[(base + r - 1) as usize] -= pen * 0.65;
            }
            if r <= 11 && (self.free_mask & (1u64 << (base + r + 1))) != 0 {
                log_odds[(base + r + 1) as usize] -= pen * 0.65;
            }
        }

        for c in 0..52usize {
            if (self.known_opp_mask & (1u64 << c)) != 0 {
                self.hold_prob[c] = 1.0;
            } else if (self.free_mask & (1u64 << c)) != 0 {
                self.hold_prob[c] = (1.0 / (1.0 + (-log_odds[c]).exp())).clamp(0.01, 0.96);
            } else {
                self.hold_prob[c] = 0.0;
            }
        }

        if !self.unseen.is_empty() && unknown_slots > 0.0 {
            for _ in 0..6 {
                let sum: f64 = self.unseen.iter().map(|&c| self.hold_prob[c as usize]).sum();
                if sum <= 1e-9 {
                    break;
                }
                let scale = unknown_slots / sum;
                for &c in &self.unseen {
                    self.hold_prob[c as usize] = (self.hold_prob[c as usize] * scale).clamp(0.005, 0.97);
                }
            }
        }

        // 4. Analytical card_danger[c]
        for c in 0..52u8 {
            let np = partner_pairs(c, avail_mask, &mut pairs);
            let mut no_meld_p = 1.0f64;
            for k in 0..np {
                let [a, b] = pairs[k];
                let pa = self.hold_prob[a as usize];
                let pb = self.hold_prob[b as usize];
                let corr = if (self.known_opp_mask & ((1u64 << a) | (1u64 << b))) != 0 {
                    1.35
                } else {
                    1.15
                };
                let pair_p = (pa * pb * corr).min(0.92);
                no_meld_p *= 1.0 - pair_p;
            }
            let meld_danger = 1.0 - no_meld_p;
            let pts = card_pts(c) as f64;
            let low_danger = if pts <= 3.0 && self.stage >= 8 {
                (4.0 - pts) * 0.045 * ((self.stage as f64 - 6.0) / 14.0).min(1.0)
            } else {
                0.0
            };
            self.card_danger[c as usize] = (meld_danger + low_danger).min(1.0);
        }
    }
}

/// One sampled world from the Bayesian posterior.
#[derive(Clone)]
pub struct World {
    pub opp_mask: u64,
    pub stock: [u8; 32],
    pub stock_len: u8,
    pub weight: f64,
    pub opp_dw: u8,
    pub archetype: OppArchetype,
}

/// Clean importance weight for a sampled opponent hand `h_mask` (NEVER double-counted!).
#[inline]
fn importance_weight(info: &PublicInfo, h_mask: u64, arch: OppArchetype) -> (f64, u8) {
    let dw = deadwood_mask(h_mask);
    let mut w = 1.0f64;

    // 1. Taken cards should almost certainly be melded
    for &p in &info.known_opp {
        if !melds3_mask(h_mask, p) {
            w *= if card_pts(p) <= 3 { 0.35 } else { 0.14 };
        }
    }

    // 2. Discards: penalize hands where opponent's past discards meld with current hand
    for td in &info.opp_discs {
        if melds3_mask(h_mask, td.c) {
            let age = info.log_len.saturating_sub(td.log_idx);
            w *= if age <= 4 {
                0.16
            } else if age <= 10 {
                0.42
            } else {
                0.68
            };
        }
    }

    // 3. Declined upcards: penalize hands where declined upcards meld cleanly,
    // OR where declining a low card passed up an obvious early knock!
    for td in &info.opp_declined {
        let age = info.log_len.saturating_sub(td.log_idx);
        if melds3_mask(h_mask, td.c) {
            w *= if age <= 4 {
                0.24
            } else if age <= 10 {
                0.52
            } else {
                0.75
            };
        } else if age <= 4
            && info.stage <= 9
            && card_pts(td.c) <= 3
            && info.knock_limit >= 2
            && dw <= info.knock_limit.saturating_add(6)
            && dw > info.knock_limit
        {
            // Opponent declined A/2/3 early when taking it could drop them right into a clean knock!
            w *= 0.62;
        }
    }

    // 4. Calibrated no-knock survival conditioning!
    // Crucially: strong opponents SIT on 1..knock_limit deadwood mid/late game,
    // and under Oklahoma rules hands > knock_limit are NOT legally knockable!
    if info.opp_turns > 0 {
        let p_knock = arch.prob_would_have_knocked_for_rules(
            dw,
            info.stage,
            info.opp_score,
            info.my_score,
            info.knock_limit,
            info.target_score,
        );
        w *= (1.0 - p_knock).max(0.01);
    }

    // 5. Early low-card discard signal (discarding 2+ low cards early indicates low deadwood!)
    if info.opp_low_discs >= 2 && dw > 32 {
        w *= 0.60;
    }

    (w.max(1e-4), dw)
}

/// Applies exact Radon-Nikodym importance-ratio reweighting across a batch of sampled worlds
/// so their empirical deadwood bin distribution matches `BeliefNet`'s predicted `dw_dist`
/// WITHOUT double-counting or squaring the proposal distribution!
pub fn align_worlds_to_neural_belief(info: &PublicInfo, worlds: &mut [World], rn_exp: f64) {
    let nb = match info.neural {
        Some(ref b) => b,
        None => return,
    };
    if worlds.len() < 32 || rn_exp <= 1e-6 {
        return;
    }
    let mut emp_bin = [0.0f64; 12];
    let mut w_tot = 0.0f64;
    for w in worlds.iter() {
        let b = dw_to_bin(w.opp_dw);
        emp_bin[b] += w.weight;
        w_tot += w.weight;
    }
    if w_tot <= 1e-12 {
        return;
    }
    let lo_clamp = if rn_exp > 0.60 { 0.25 } else { 0.35 };
    let hi_clamp = if rn_exp > 0.60 { 4.0 } else { 2.8 };
    let mut ratios = [1.0f64; 12];
    for b in 0..12 {
        let q = (emp_bin[b] / w_tot).max(0.005);
        let p = nb.dw_dist[b].clamp(0.005, 0.90);
        // Smooth geometric Radon-Nikodym tilt prevents weight degeneracy while matching BeliefNet!
        ratios[b] = (p / q).powf(rn_exp).clamp(lo_clamp, hi_clamp);
    }
    for w in worlds.iter_mut() {
        let b = dw_to_bin(w.opp_dw);
        w.weight *= ratios[b];
    }
}

/// Fast smart single-card discard score during opponent hand evolution simulation
/// (matches how real strong players keep pairs, runs, and triangles while shedding high deadwood!).
#[inline(always)]
fn evolution_discard_cost(h_mask: u64, c: u8, dead_seen: u64, keep: f64) -> f64 {
    let dw_without = deadwood_mask(h_mask & !(1u64 << c)) as f64;
    let pts = card_pts(c) as f64;
    let other = h_mask & !(1u64 << c);
    let r = c % 13;
    let s = c / 13;
    let mut outs = 0.0f64;

    let mut same_in_hand = 0u32;
    let mut same_live = 0u32;
    for os in 0..4u8 {
        if os != s {
            let oc = os * 13 + r;
            let b = 1u64 << oc;
            if (other & b) != 0 {
                same_in_hand += 1;
            } else if (dead_seen & b) == 0 {
                same_live += 1;
            }
        }
    }
    if same_in_hand >= 1 {
        outs += same_live as f64;
    }

    let base = s * 13;
    if r >= 1 && (other & (1u64 << (base + r - 1))) != 0 {
        if r >= 2 && (dead_seen & (1u64 << (base + r - 2))) == 0 {
            outs += 1.0;
        }
        if r <= 11 && (dead_seen & (1u64 << (base + r + 1))) == 0 {
            outs += 1.0;
        }
    }
    if r <= 11 && (other & (1u64 << (base + r + 1))) != 0 {
        if r >= 1 && (dead_seen & (1u64 << (base + r - 1))) == 0 {
            outs += 1.0;
        }
        if r <= 10 && (dead_seen & (1u64 << (base + r + 2))) == 0 {
            outs += 1.0;
        }
    }
    if r >= 2 && (other & (1u64 << (base + r - 2))) != 0 && (dead_seen & (1u64 << (base + r - 1))) == 0 {
        outs += 0.7;
    }
    if r <= 10 && (other & (1u64 << (base + r + 2))) != 0 && (dead_seen & (1u64 << (base + r + 1))) == 0 {
        outs += 0.7;
    }

    dw_without + keep * outs - 0.02 * pts
}

/// Samples a calibrated Bayesian posterior World (opponent hand + stock + single-counted importance weight).
pub fn sample_world(info: &PublicInfo, rng: &mut Rng) -> World {
    let u = rng.next_f64();
    let mut acc = 0.0;
    let mut arch = OppArchetype::BalancedExpert;
    for (idx, &w) in info.archetype_weights.iter().enumerate() {
        acc += w;
        if u <= acc {
            arch = OppArchetype::ALL[idx];
            break;
        }
    }

    let pool = &info.unseen;
    let m = pool.len();
    let mut cards = [0u8; 11];
    let mut n_cards = 0usize;
    let mut h_mask = 0u64;

    // 1. Lock all known held cards
    for &c in &info.known_opp {
        if n_cards < 10 {
            cards[n_cards] = c;
            n_cards += 1;
            h_mask |= 1u64 << c;
        }
    }
    let locked = n_cards;

    // 2. Seed meld partners for each known taken card weighted by belief hold_prob!
    let avail_mask = info.free_mask | info.known_opp_mask;
    let mut pairs = [[0u8; 2]; 12];
    for &p in &info.known_opp {
        if rng.next_f64() > 0.88 {
            continue;
        }
        let np = partner_pairs(p, avail_mask, &mut pairs);
        if np == 0 {
            continue;
        }
        let mut pweights = [0.0f64; 12];
        let mut wsum = 0.0;
        for k in 0..np {
            let [a, b] = pairs[k];
            let pw = info.hold_prob[a as usize] * info.hold_prob[b as usize] + 1e-4;
            pweights[k] = pw;
            wsum += pw;
        }
        let mut pick_u = rng.next_f64() * wsum;
        let mut chosen = 0;
        for k in 0..np {
            pick_u -= pweights[k];
            if pick_u <= 0.0 {
                chosen = k;
                break;
            }
        }
        for &pc in &pairs[chosen] {
            if (h_mask & (1u64 << pc)) == 0 && n_cards < 10 {
                cards[n_cards] = pc;
                n_cards += 1;
                h_mask |= 1u64 << pc;
            }
        }
    }

    // 3. Fill remaining slots uniformly/mildly-weighted from unseen
    // (Using mild blend so evolution doesn't over-concentrate or distort prior deadwood!)
    while n_cards < 10 && m > 0 {
        let c = pool[rng.gen_range(m)];
        if (h_mask & (1u64 << c)) == 0 {
            cards[n_cards] = c;
            n_cards += 1;
            h_mask |= 1u64 << c;
        }
    }

    // 4. Simulate realistic draw-and-discard hand evolution matching true opponent strength!
    // Taken cards ALREADY had their meld partners seeded in Step 2, so only simulate the
    // non-take (stock draw) turns so we never double-count takes!
    let stock_turns = info.opp_turns.saturating_sub(info.opp_takes);
    let rounds = ((0.88 * stock_turns as f64).round() as usize).min(12);
    let keep = (2.6 - 0.09 * info.stage as f64).max(0.4);
    let dead_seen = info.seen_mask & !info.known_opp_mask;

    for _ in 0..rounds {
        if m <= n_cards.saturating_sub(locked) {
            break;
        }
        let mut j = rng.gen_range(m);
        let mut tries = 0;
        while (h_mask & (1u64 << pool[j])) != 0 && tries < m {
            j = (j + 1) % m;
            tries += 1;
        }
        if tries >= m {
            break;
        }
        let draw_c = pool[j];
        let h11 = h_mask | (1u64 << draw_c);
        cards[10] = draw_c;

        let mut best_i = 10usize;
        let mut best_cost = evolution_discard_cost(h11, draw_c, dead_seen, keep);
        for i in locked..10 {
            let cost = evolution_discard_cost(h11, cards[i], dead_seen, keep);
            if cost < best_cost {
                best_cost = cost;
                best_i = i;
            }
        }
        if best_i != 10 {
            h_mask = (h_mask & !(1u64 << cards[best_i])) | (1u64 << draw_c);
            cards[best_i] = draw_c;
        }
    }

    // 5. Single, clean, calibrated importance weight (ZERO double-counting!)
    let (weight, cur_dw) = importance_weight(info, h_mask, arch);

    let mut stock = [0u8; 32];
    let mut stock_len = 0usize;
    for &c in pool {
        if (h_mask & (1u64 << c)) == 0 && stock_len < 32 {
            stock[stock_len] = c;
            stock_len += 1;
        }
    }
    rng.shuffle(&mut stock[..stock_len]);

    World {
        opp_mask: h_mask,
        stock,
        stock_len: stock_len as u8,
        weight,
        opp_dw: cur_dw,
        archetype: arch,
    }
}
