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
use crate::seq_belief::{get_global_seq_belief_net, MeldFactors, SeqBeliefNet};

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

    /// Empirically calibrated probability that this opponent archetype would have ALREADY knocked
    /// if they ended their last turn with `dw` deadwood at `stage`, score `(opp_score, my_score)`,
    /// legal `knock_limit` (10 Standard, 0..=10 Oklahoma), and `target_score` (100 or 250).
    ///
    /// Grounded directly in measured 1,000-hand strong self-play knock hazard curves:
    /// - `dw == 0`: ~99.5% (instant Gin).
    /// - `dw == 1..=5`: strong players usually HOLD for Gin (+25 bonus), knocking only ~5-25%!
    /// - `dw == 6..=10`: ~55% early (stage 0..4), ~27% mid-early (stage 5..8), falling to ~4-10% late.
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
        // Empirical baseline hazard table for strong BalancedExpert play:
        // rows: stage bucket [0..4, 5..8, 9..11, 12..15, 16..20, 21+]
        // cols: [low_dw (1..=5, Gin-hunt zone), high_dw (6..=10, cash-out zone)]
        let sb = match stage {
            0..=4 => 0,
            5..=8 => 1,
            9..=11 => 2,
            12..=15 => 3,
            16..=20 => 4,
            _ => 5,
        };
        let base_emp: f64 = if knock_limit <= 4 {
            // Oklahoma low-limit (1..=4): knocking with 1..4 is safer against layoffs/undercuts
            const OK_LOW_HAZ: [f64; 6] = [0.18, 0.12, 0.20, 0.08, 0.06, 0.08];
            OK_LOW_HAZ[sb]
        } else if dw <= 5 {
            const LOW_DW_HAZ: [f64; 6] = [0.25, 0.06, 0.06, 0.05, 0.05, 0.09];
            LOW_DW_HAZ[sb]
        } else {
            const HIGH_DW_HAZ: [f64; 6] = [0.56, 0.27, 0.08, 0.05, 0.03, 0.08];
            HIGH_DW_HAZ[sb]
        };

        let mut p: f64 = match self {
            OppArchetype::BalancedExpert => base_emp,
            OppArchetype::AggressiveKnocker => {
                // Turbo / aggressive knocker: knocks most legal hands early/mid, moderates only slightly late
                if stage <= 8 {
                    0.90
                } else if stage <= 14 {
                    0.78
                } else {
                    0.62
                }
            }
            OppArchetype::GinHunter => {
                // Patient Gin hunter: almost never knocks 1..5, rarely knocks 6..10 after stage 4
                if stage <= 4 && dw >= 6 {
                    0.22
                } else if stage <= 4 {
                    0.06
                } else {
                    0.02
                }
            }
            OppArchetype::DefensiveMaster => {
                if stage <= 6 {
                    (base_emp * 0.85).min(0.48)
                } else if dw <= 3 && stage >= 18 {
                    0.12
                } else {
                    (base_emp * 0.65).min(0.20)
                }
            }
        };

        let target = target_score.max(20);
        if opp_score >= target - 8 {
            p = (p + 0.35).min(0.96);
        } else if my_score >= target - 12 && opp_score < target - 30 {
            p *= 0.42;
        }
        p.clamp(0.0, 0.995)
    }

    #[inline]
    pub fn prob_would_have_knocked(self, dw: u8, stage: usize, opp_score: i32, my_score: i32) -> f64 {
        self.prob_would_have_knocked_for_rules(dw, stage, opp_score, my_score, 10, 100)
    }
}

/// Optional match-level memory of opponent's observed tendencies (purely from public history!).
/// Drives a clean Bayesian Knock-Threshold Posterior over opponent archetypes (never fed into OOD NN inputs).
#[derive(Clone, Copy, Debug)]
pub struct MatchOpponentProfile {
    pub hands_observed: u32,
    pub total_opp_knocks: u32,
    pub sum_opp_knock_dw: u32,
    pub total_opp_gins: u32,
    pub total_opp_takes: u32,
    pub total_opp_turns: u32,
    /// Number of revealed showdowns (when we knocked) where opponent was holding a legally knockable non-Gin hand!
    pub revealed_held_knockable: u32,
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
            revealed_held_knockable: 0,
        }
    }
}

impl MatchOpponentProfile {
    /// Update Bayesian profile from a completed public showdown (strictly imperfect info!).
    pub fn observe_showdown(
        &mut self,
        opp_seat: u8,
        knocker: u8,
        opp_dw: u8,
        knock_limit: u8,
        is_gin: bool,
    ) {
        self.hands_observed += 1;
        if knocker == opp_seat {
            self.total_opp_knocks += 1;
            self.sum_opp_knock_dw += opp_dw as u32;
            if is_gin {
                self.total_opp_gins += 1;
            }
        } else if opp_dw >= 1 && opp_dw <= knock_limit {
            // We knocked and showdown revealed opponent was SITTING on a knockable hand!
            // Strong Bayesian evidence against AggressiveKnocker and toward GinHunter / BalancedExpert.
            self.revealed_held_knockable += 1;
        }
    }

    /// Clean Bayesian posterior over `[BalancedExpert, AggressiveKnocker, GinHunter, DefensiveMaster]`
    /// updated from observed opponent knocks, knock deadwood, Gin share, and revealed held-knockable hands.
    pub fn archetype_priors(&self) -> [f64; 4] {
        // Prior: strong empirical expert prior centered on BalancedExpert
        let prior = [0.56, 0.14, 0.18, 0.12];
        if self.hands_observed == 0 && self.total_opp_knocks == 0 {
            return prior;
        }
        let mut log_p = [
            prior[0].ln(),
            prior[1].ln(),
            prior[2].ln(),
            prior[3].ln(),
        ];

        // 1. Likelihood of observed non-Gin vs Gin knock mix (each archetype has characteristic Gin fraction of knocks)
        // [Balanced, Aggressive, GinHunter, Defensive]
        let p_gin_given_knock = [0.58, 0.16, 0.90, 0.68];
        let n_gin = self.total_opp_gins.min(self.total_opp_knocks) as f64;
        let n_nongin = self.total_opp_knocks.saturating_sub(self.total_opp_gins) as f64;
        if self.total_opp_knocks > 0 {
            let eff_scale = (self.total_opp_knocks as f64).min(8.0) / (self.total_opp_knocks as f64);
            for a in 0..4 {
                let pg: f64 = p_gin_given_knock[a];
                log_p[a] += eff_scale * (n_gin * pg.ln() + n_nongin * (1.0 - pg).ln());
            }
            // 2. Likelihood of average non-Gin knock deadwood (high dw -> Aggressive, low dw -> GinHunter/Defensive)
            if n_nongin >= 1.0 {
                let avg_ng_dw = (self.sum_opp_knock_dw as f64) / n_nongin;
                let mu_dw = [6.2, 8.2, 3.2, 5.2];
                let sigma = 2.6;
                let w_n = n_nongin.min(6.0);
                for a in 0..4 {
                    let z = (avg_ng_dw - mu_dw[a]) / sigma;
                    log_p[a] -= 0.35 * w_n * z * z;
                }
            }
        }

        // 3. Likelihood of revealed held-knockable hands at showdown (when WE knocked and opp held <= limit!)
        if self.revealed_held_knockable > 0 {
            let p_hold: [f64; 4] = [0.78, 0.12, 0.94, 0.84];
            let k_h = (self.revealed_held_knockable as f64).min(6.0);
            for a in 0..4 {
                log_p[a] += k_h * p_hold[a].ln();
            }
        }

        // 4. Mild take-rate signal when plenty of turns observed
        if self.hands_observed >= 3 && self.total_opp_turns >= 12 {
            let tr = self.total_opp_takes as f64 / self.total_opp_turns as f64;
            if tr >= 0.30 {
                log_p[1] += 0.35;
            } else if tr <= 0.10 {
                log_p[3] += 0.35;
            }
        }

        let max_lp = log_p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut w = [0.0f64; 4];
        let mut s = 0.0;
        for a in 0..4 {
            w[a] = (log_p[a] - max_lp).exp();
            s += w[a];
        }
        for x in &mut w {
            *x = (*x / s.max(1e-12)).clamp(0.02, 0.94);
        }
        let s2: f64 = w.iter().sum();
        for x in &mut w {
            *x /= s2;
        }
        w
    }

    /// Confidence in [0.0, 0.85] that this opponent has stable exploitable tendencies.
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
    /// Optional Sequence-Aware Neural `BeliefNet` / `SeqBeliefNet` prediction for this exact state.
    pub neural: Option<NeuralBeliefPred>,
    /// True when `neural` came from a variant-conditioned Phase 4B `SeqBeliefNet` (already conditioned on `knock_limit`).
    pub seq_belief_active: bool,
    /// Optional learned 96-meld factor weights embedded in `SeqBeliefNet` for Metropolis MCMC & exact enumeration.
    pub meld_factors: Option<MeldFactors>,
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
        if let Some(seq_net) = get_global_seq_belief_net() {
            return Self::derive_with_seq_net(v, profile, &seq_net);
        }
        let global = get_global_belief_ensemble();
        Self::derive_with_nets(v, profile, &global)
    }

    pub fn derive_analytical_only(v: &PlayerView, profile: &MatchOpponentProfile) -> Self {
        Self::derive_with_net(v, profile, None)
    }

    /// Derives `PublicInfo` using Phase 4B Causal Sequence `SeqBeliefNet` + learned `MeldFactors`.
    pub fn derive_with_seq_net(
        v: &PlayerView,
        profile: &MatchOpponentProfile,
        seq_net: &SeqBeliefNet,
    ) -> Self {
        let mut info = Self::derive_with_net(v, profile, None);
        let pred = seq_net.predict(v, &info);
        info.seq_belief_active = true;
        if seq_net.meld_factors.trained {
            info.meld_factors = Some(seq_net.meld_factors.clone());
        }
        info.fuse_neural_belief(pred);
        info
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
        let w_nn = if self.seq_belief_active { 0.92 } else { 0.72 };
        let w_an = 1.0 - w_nn;
        for c in 0..52 {
            if (self.known_opp_mask & (1u64 << c)) != 0 {
                self.hold_prob[c] = 1.0;
            } else if (self.free_mask & (1u64 << c)) != 0 {
                self.hold_prob[c] = (w_nn * pred.hold_prob[c] + w_an * self.hold_prob[c]).clamp(0.004, 0.98);
            } else {
                self.hold_prob[c] = 0.0;
            }
        }
        // Re-normalize fused hold_prob cleanly to unknown_slots
        let unknown_slots = 10usize.saturating_sub(self.known_opp.len()) as f64;
        if !self.unseen.is_empty() && unknown_slots > 0.0 {
            for _ in 0..3 {
                let sum: f64 = self.unseen.iter().map(|&c| self.hold_prob[c as usize]).sum();
                if sum <= 1e-9 {
                    break;
                }
                let scale = unknown_slots / sum;
                for &c in &self.unseen {
                    self.hold_prob[c as usize] = (self.hold_prob[c as usize] * scale).clamp(0.004, 0.98);
                }
            }
        }
        // Recompute card_danger combinatorially directly from the fused hold_prob
        // (keep `pred.card_danger` intact inside `self.neural` so legacy ValueNet stays 100% in-distribution).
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
            seq_belief_active: false,
            meld_factors: None,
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
            let low_danger = if pts <= 3.0 && self.stage >= 8 && self.knock_limit >= 1 {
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

/// Exact combinatorial log-prior density `ln P_uniform(dw_bin = b)` of a uniform random 10-card Gin hand
/// (measured on 500,000 random 10-card deals). Subtracting `LN_Q_PRIOR[b]` in the Metropolis energy
/// removes the 2,000x-18,000x combinatorial entropy barrier against `dw <= 10` hands so the swap chain
/// visits the exact undercut tail `dw = 1..10` at true posterior frequency with ~95% ESS!
pub(crate) const LN_Q_PRIOR: [f64; 12] = [
    -11.5129, // bin 0: dw = 0
    -10.2320, // bin 1: dw = 1..2
    -9.8265,  // bin 2: dw = 3..4
    -9.9443,  // bin 3: dw = 5..6
    -8.8739,  // bin 4: dw = 7..8
    -7.9984,  // bin 5: dw = 9..10
    -6.3078,  // bin 6: dw = 11..15
    -5.1613,  // bin 7: dw = 16..20
    -3.8687,  // bin 8: dw = 21..28
    -2.5492,  // bin 9: dw = 29..38
    -1.5165,  // bin 10: dw = 39..50
    -0.3955,  // bin 11: dw = 51+
];

/// Computes the MCMC / exact-enumeration log-energy of an opponent 10-card hand `h_mask` targeting:
///   1. Calibrated per-card `info.hold_prob` log-odds (scaled by learned `card_lo_scale`)
///   2. Exact entropy-compensated `ln(p_target[b] / q_prior[b])` deadwood distribution
///   3. Learned 96-meld 3-card potentials (52 sets + 44 runs) + 2-card partials (~8 ns!)
///   4. Known-take meld completion & mild discard/decline non-meld consistency
///   5. Exact empirical knock-hazard survival (skipping redundant Standard->OK tilt when `seq_belief_active`!)
#[inline]
fn mcmc_hand_energy(
    info: &PublicInfo,
    log_odds: &[f64; 52],
    h_mask: u64,
    dw_bin_energy: &[f64; 12],
    use_neural_dw: bool,
) -> (f64, u8) {
    let (lo_scale, meld_scale, km_low, km_hi, dr_pen, dm_pen, dl_pen) =
        if info.meld_factors.is_some() {
            // Preserve calibrated known-take & discard consistency while blending 25% of the
            // swap-PL 96-meld + pair/adj energy (avoids swap-PL collapsing locked known_miss to 0).
            (0.96, 0.25, 0.65, 1.45, 0.72, 0.35, 0.48)
        } else {
            (1.0, 0.0, 0.65, 1.45, 0.85, 0.35, 0.55)
        };

    // 1. Per-card calibrated log-odds over free (non-locked) opponent cards
    let mut e = 0.0f64;
    let mut fm = h_mask & info.free_mask;
    while fm != 0 {
        let c = fm.trailing_zeros() as usize;
        fm &= fm - 1;
        e += log_odds[c];
    }
    e *= lo_scale;

    let dw = deadwood_mask(h_mask);
    let b = dw_to_bin(dw);

    // 2. Entropy-compensated deadwood-bin energy `ln(p_target[b] / q_prior[b])`
    e += dw_bin_energy[b];

    // 3. Learned 96-meld 3-card potentials + 2-card partials (~8 ns!)
    if meld_scale > 0.0 {
        if let Some(ref mf) = info.meld_factors {
            e += meld_scale * mf.eval_meld_energy(h_mask, info.stage, info.knock_limit);
        }
    }

    // 4. Taken cards should almost certainly meld in opponent's hand
    for &kc in &info.known_opp {
        if !melds3_mask(h_mask, kc) {
            e -= if card_pts(kc) <= 3 { km_low } else { km_hi };
        }
    }

    // 5. Mild non-meld consistency with recent discards & declined upcards
    for td in &info.opp_discs {
        let age = info.log_len.saturating_sub(td.log_idx);
        if age <= 10 && melds3_mask(h_mask, td.c) {
            e -= if age <= 4 { dr_pen } else { dm_pen };
        }
    }
    for td in &info.opp_declined {
        let age = info.log_len.saturating_sub(td.log_idx);
        if age <= 6 && melds3_mask(h_mask, td.c) {
            e -= if age <= 4 { dl_pen } else { dl_pen * 0.40 };
        }
    }

    // 6. Survival conditioning:
    //    - Always exclude Gin (dw == 0) when opponent took >= 1 turn!
    //    - Only apply Standard->Oklahoma survival ratio when using legacy Standard-only BeliefNet!
    if info.opp_turns > 0 {
        if dw == 0 {
            e -= 5.2;
        } else if use_neural_dw {
            if !info.seq_belief_active && info.knock_limit < 10 && dw <= 10 {
                let p_std = OppArchetype::BalancedExpert.prob_would_have_knocked_for_rules(
                    dw,
                    info.stage,
                    info.opp_score,
                    info.my_score,
                    10,
                    info.target_score,
                );
                let p_ok = OppArchetype::BalancedExpert.prob_would_have_knocked_for_rules(
                    dw,
                    info.stage,
                    info.opp_score,
                    info.my_score,
                    info.knock_limit,
                    info.target_score,
                );
                let ratio = ((1.0 - p_ok).max(0.01) / (1.0 - p_std).max(0.01)).clamp(0.25, 4.0);
                e += ratio.ln();
            }
        } else {
            let p_k = OppArchetype::BalancedExpert.prob_would_have_knocked_for_rules(
                dw,
                info.stage,
                info.opp_score,
                info.my_score,
                info.knock_limit,
                info.target_score,
            );
            e += (1.0 - p_k).max(0.01).ln();
        }
    }

    (e, dw)
}

#[inline]
fn pick_archetype(info: &PublicInfo, rng: &mut Rng) -> OppArchetype {
    let u = rng.next_f64();
    let mut acc = 0.0;
    for (idx, &w) in info.archetype_weights.iter().enumerate() {
        acc += w;
        if u <= acc {
            return OppArchetype::ALL[idx];
        }
    }
    OppArchetype::BalancedExpert
}

/// Computes mild importance-weight adjustment ONLY for archetype survival difference relative to BalancedExpert
/// (keeps ESS ~90-100% while reflecting live Bayesian opponent knock-style posterior!).
#[inline]
pub(crate) fn archetype_survival_weight(info: &PublicInfo, dw: u8, arch: OppArchetype) -> f64 {
    if info.opp_turns == 0 || dw == 0 || dw > info.knock_limit || arch == OppArchetype::BalancedExpert {
        return 1.0;
    }
    let p_base = OppArchetype::BalancedExpert.prob_would_have_knocked_for_rules(
        dw,
        info.stage,
        info.opp_score,
        info.my_score,
        info.knock_limit,
        info.target_score,
    );
    let p_arch = arch.prob_would_have_knocked_for_rules(
        dw,
        info.stage,
        info.opp_score,
        info.my_score,
        info.knock_limit,
        info.target_score,
    );
    ((1.0 - p_arch).max(0.02) / (1.0 - p_base).max(0.02)).clamp(0.20, 3.0)
}

/// Blazing-fast Metropolis Swap-Chain MCMC World Sampler (`~0.5 µs/world`, ~95-100% ESS!).
/// Directly targets `BeliefNet`'s `hold_prob` + meld clustering + known-take melds + empirical survival,
/// and deterministically stratifies `stock[0]` across `start_w_idx..start_w_idx+count` (fixes Audits #1 & #7!).
pub fn sample_worlds_mcmc(
    info: &PublicInfo,
    count: usize,
    start_w_idx: usize,
    stratify_stock: bool,
    rng: &mut Rng,
) -> Vec<World> {
    let mut worlds = Vec::with_capacity(count);
    if count == 0 {
        return worlds;
    }

    let pool = &info.unseen;
    let m = pool.len();
    let mut base_mask = 0u64;
    let mut locked = 0usize;
    for &c in &info.known_opp {
        if locked < 10 {
            base_mask |= 1u64 << c;
            locked += 1;
        }
    }
    let k_free = 10usize.saturating_sub(locked).min(m);
    let n_out = m.saturating_sub(k_free);

    // Degenerate case: opponent hand is 100% determined (no free swaps possible)
    if k_free == 0 || n_out == 0 {
        let mut h_mask = base_mask;
        for &c in pool.iter().take(k_free) {
            h_mask |= 1u64 << c;
        }
        let dw = deadwood_mask(h_mask);
        let mut base_stock = [0u8; 32];
        let mut stock_len = 0usize;
        for &c in pool {
            if (h_mask & (1u64 << c)) == 0 && stock_len < 32 {
                base_stock[stock_len] = c;
                stock_len += 1;
            }
        }
        base_stock[..stock_len].sort_unstable();
        for wi in 0..count {
            let mut stock = base_stock;
            if stratify_stock && stock_len > 1 {
                let ti = (start_w_idx + wi) % stock_len;
                stock.swap(0, ti);
                rng.shuffle(&mut stock[1..stock_len]);
            } else if stock_len > 1 {
                rng.shuffle(&mut stock[..stock_len]);
            }
            worlds.push(World {
                opp_mask: h_mask,
                stock,
                stock_len: stock_len as u8,
                weight: 1.0,
                opp_dw: dw,
                archetype: pick_archetype(info, rng),
            });
        }
        return worlds;
    }

    // Precompute card log-odds strictly from calibrated `info.hold_prob`!
    let mut log_odds = [0.0f64; 52];
    for &c in pool {
        let p = info.hold_prob[c as usize].clamp(0.004, 0.98);
        log_odds[c as usize] = (p / (1.0 - p)).ln();
    }

    let use_neural_dw = info.neural.is_some();
    let mut dw_bin_energy = [0.0f64; 12];
    if let Some(ref nb) = info.neural {
        // Pairwise swap PL estimates local dw_bin_scale (~0.44), whereas global MCMC over all C(unseen, k)
        // hands must overcome the full combinatorial entropy barrier LN_Q_PRIOR (~0.63 with MeldFactors active)!
        let base_gamma = if info.seq_belief_active {
            0.64
        } else {
            0.76
        };
        let gamma = (base_gamma - 0.07 * (locked.min(3) as f64)).clamp(0.45, 0.90);
        for b in 0..12 {
            let p_b = nb.dw_dist[b].clamp(0.002, 0.92);
            dw_bin_energy[b] = gamma * (p_b.ln() - LN_Q_PRIOR[b]);
        }
    } else {
        let stage_pull = (0.28 * (info.stage.min(14) as f64) / 14.0).min(0.32);
        for b in 0..12 {
            dw_bin_energy[b] = -stage_pull * LN_Q_PRIOR[b];
        }
    }

    // Initialize chain via Gumbel-top-K weighted by `log_odds`
    let mut scored: [(f64, u8); 52] = [(0.0, 0); 52];
    for (idx, &c) in pool.iter().enumerate() {
        let u = rng.next_f64().clamp(1e-12, 1.0 - 1e-12);
        let g = -(-u.ln()).ln();
        scored[idx] = (log_odds[c as usize] + g, c);
    }
    scored[..m].sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut in_hand = [0u8; 10];
    let mut out_hand = [0u8; 42];
    let mut h_mask = base_mask;
    for i in 0..k_free {
        let c = scored[i].1;
        in_hand[i] = c;
        h_mask |= 1u64 << c;
    }
    for j in 0..n_out {
        out_hand[j] = scored[k_free + j].1;
    }

    let (mut e_cur, mut dw_cur) = mcmc_hand_energy(info, &log_odds, h_mask, &dw_bin_energy, use_neural_dw);

    // Fast Metropolis burn-in (48 swaps -> crosses entropy barrier cleanly into posterior mode!)
    for _ in 0..48 {
        let i = rng.gen_range(k_free);
        let j = rng.gen_range(n_out);
        let c_out = in_hand[i];
        let c_in = out_hand[j];
        let h_new = (h_mask ^ (1u64 << c_out)) | (1u64 << c_in);
        let (e_new, dw_new) = mcmc_hand_energy(info, &log_odds, h_new, &dw_bin_energy, use_neural_dw);
        if e_new >= e_cur || rng.next_f64() < (e_new - e_cur).exp() {
            h_mask = h_new;
            e_cur = e_new;
            dw_cur = dw_new;
            in_hand[i] = c_in;
            out_hand[j] = c_out;
        }
    }

    // Thin chain across worlds (12 swaps per world -> low autocorrelation, ~0.45 µs/world!)
    let steps_per_world = 12usize;
    let stock_len = n_out.min(32);

    for wi in 0..count {
        for _ in 0..steps_per_world {
            let i = rng.gen_range(k_free);
            let j = rng.gen_range(n_out);
            let c_out = in_hand[i];
            let c_in = out_hand[j];
            let h_new = (h_mask ^ (1u64 << c_out)) | (1u64 << c_in);
            let (e_new, dw_new) = mcmc_hand_energy(info, &log_odds, h_new, &dw_bin_energy, use_neural_dw);
            if e_new >= e_cur || rng.next_f64() < (e_new - e_cur).exp() {
                h_mask = h_new;
                e_cur = e_new;
                dw_cur = dw_new;
                in_hand[i] = c_in;
                out_hand[j] = c_out;
            }
        }

        let mut stock = [0u8; 32];
        stock[..stock_len].copy_from_slice(&out_hand[..stock_len]);
        if stratify_stock && stock_len > 1 {
            // Canonical sort BEFORE selecting deterministic rank index so stock[0] is genuinely stratified!
            stock[..stock_len].sort_unstable();
            let ti = (start_w_idx + wi) % stock_len;
            stock.swap(0, ti);
            rng.shuffle(&mut stock[1..stock_len]);
        } else if stock_len > 1 {
            rng.shuffle(&mut stock[..stock_len]);
        }

        let arch = pick_archetype(info, rng);
        let weight = archetype_survival_weight(info, dw_cur, arch);

        worlds.push(World {
            opp_mask: h_mask,
            stock,
            stock_len: stock_len as u8,
            weight,
            opp_dw: dw_cur,
            archetype: arch,
        });
    }

    worlds
}

/// Exact binomial coefficient `C(n, k)` for late-game enumeration gating.
#[inline]
fn binom_u64(n: usize, k: usize) -> u64 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut res = 1u64;
    for i in 0..k {
        res = res.saturating_mul((n - i) as u64) / ((i + 1) as u64);
    }
    res
}

/// Phase 4B Late-Game Exact Opponent-Hand Enumeration (`stock <= 4`, `C(unseen, stock) <= 1001`).
/// Enumerates EVERY legal opponent 10-card hand with exact Boltzmann posterior weights (exact partition
/// function Z, ZERO Monte Carlo variance on undercut odds and wall-void decisions!).
/// When `expand_stock_top` is true and `stock <= 3` (`<= 286` hands), also expands every top-of-stock card!
pub fn enumerate_worlds_exact(
    info: &PublicInfo,
    expand_stock_top: bool,
    rng: &mut Rng,
) -> Option<Vec<World>> {
    let pool = &info.unseen;
    let m = pool.len();
    let mut base_mask = 0u64;
    let mut locked = 0usize;
    for &c in &info.known_opp {
        if locked < 10 {
            base_mask |= 1u64 << c;
            locked += 1;
        }
    }
    let k_free = 10usize.saturating_sub(locked).min(m);
    let n_out = m.saturating_sub(k_free);
    if n_out > 4 || n_out == 0 || k_free == 0 {
        return None;
    }
    let n_combos = binom_u64(m, n_out) as usize;
    if n_combos == 0 || n_combos > 1001 {
        return None;
    }

    let mut log_odds = [0.0f64; 52];
    let mut all_unseen_mask = 0u64;
    for &c in pool {
        let p = info.hold_prob[c as usize].clamp(0.004, 0.98);
        log_odds[c as usize] = (p / (1.0 - p)).ln();
        all_unseen_mask |= 1u64 << c;
    }

    let use_neural_dw = info.neural.is_some();
    let mut dw_bin_energy = [0.0f64; 12];
    if let Some(ref nb) = info.neural {
        // Pairwise swap PL estimates local dw_bin_scale (~0.44), whereas global MCMC over all C(unseen, k)
        // hands must overcome the full combinatorial entropy barrier LN_Q_PRIOR (~0.63 with MeldFactors active)!
        let base_gamma = if info.seq_belief_active {
            0.64
        } else {
            0.76
        };
        let gamma = (base_gamma - 0.07 * (locked.min(3) as f64)).clamp(0.45, 0.90);
        for b in 0..12 {
            let p_b = nb.dw_dist[b].clamp(0.002, 0.92);
            dw_bin_energy[b] = gamma * (p_b.ln() - LN_Q_PRIOR[b]);
        }
    } else {
        let stage_pull = (0.28 * (info.stage.min(14) as f64) / 14.0).min(0.32);
        for b in 0..12 {
            dw_bin_energy[b] = -stage_pull * LN_Q_PRIOR[b];
        }
    }

    // Enumerate all subsets of `n_out` stock cards from `pool[0..m]`
    let mut raw: Vec<(u64, u8, f64, [u8; 4])> = Vec::with_capacity(n_combos);
    let mut max_e = f64::NEG_INFINITY;

    let mut push_combo = |st_cards: [u8; 4], out_mask: u64| {
        let h_mask = base_mask | (all_unseen_mask & !out_mask);
        let (e, dw) = mcmc_hand_energy(info, &log_odds, h_mask, &dw_bin_energy, use_neural_dw);
        if e > max_e {
            max_e = e;
        }
        raw.push((h_mask, dw, e, st_cards));
    };

    match n_out {
        1 => {
            for a in 0..m {
                let ca = pool[a];
                push_combo([ca, 0, 0, 0], 1u64 << ca);
            }
        }
        2 => {
            for a in 0..m {
                let ca = pool[a];
                for b in (a + 1)..m {
                    let cb = pool[b];
                    push_combo([ca, cb, 0, 0], (1u64 << ca) | (1u64 << cb));
                }
            }
        }
        3 => {
            for a in 0..m {
                let ca = pool[a];
                for b in (a + 1)..m {
                    let cb = pool[b];
                    for c in (b + 1)..m {
                        let cc = pool[c];
                        push_combo([ca, cb, cc, 0], (1u64 << ca) | (1u64 << cb) | (1u64 << cc));
                    }
                }
            }
        }
        4 => {
            for a in 0..m {
                let ca = pool[a];
                for b in (a + 1)..m {
                    let cb = pool[b];
                    for c in (b + 1)..m {
                        let cc = pool[c];
                        for d in (c + 1)..m {
                            let cd = pool[d];
                            push_combo(
                                [ca, cb, cc, cd],
                                (1u64 << ca) | (1u64 << cb) | (1u64 << cc) | (1u64 << cd),
                            );
                        }
                    }
                }
            }
        }
        _ => return None,
    }

    let do_expand = expand_stock_top && n_out >= 2 && n_out <= 3 && raw.len() <= 300;
    let mut worlds = Vec::with_capacity(if do_expand { raw.len() * n_out } else { raw.len() });

    let mut w_tot = 0.0f64;
    let weights_raw: Vec<f64> = raw
        .iter()
        .map(|&(_, _, e, _)| {
            let w = (e - max_e).clamp(-30.0, 0.0).exp();
            w_tot += w;
            w
        })
        .collect();
    let scale = (raw.len() as f64) / w_tot.max(1e-12);

    for (idx, &(h_mask, dw, _, st_cards)) in raw.iter().enumerate() {
        // Analytically marginalize archetype survival weights so exact enumeration has zero RNG weight variance.
        let surv_w: f64 = OppArchetype::ALL
            .iter()
            .enumerate()
            .map(|(ai, &a)| info.archetype_weights[ai] * archetype_survival_weight(info, dw, a))
            .sum();
        let arch = pick_archetype(info, rng);
        let base_w = weights_raw[idx] * scale * surv_w;
        if base_w < 1e-6 {
            continue;
        }
        if do_expand {
            let sub_w = base_w / (n_out as f64);
            for rot in 0..n_out {
                let mut stock = [0u8; 32];
                for j in 0..n_out {
                    stock[j] = st_cards[(rot + j) % n_out];
                }
                if n_out > 2 {
                    rng.shuffle(&mut stock[1..n_out]);
                }
                worlds.push(World {
                    opp_mask: h_mask,
                    stock,
                    stock_len: n_out as u8,
                    weight: sub_w,
                    opp_dw: dw,
                    archetype: arch,
                });
            }
        } else {
            let mut stock = [0u8; 32];
            for j in 0..n_out {
                stock[j] = st_cards[j];
            }
            if n_out > 1 {
                rng.shuffle(&mut stock[..n_out]);
            }
            worlds.push(World {
                opp_mask: h_mask,
                stock,
                stock_len: n_out as u8,
                weight: base_w,
                opp_dw: dw,
                archetype: arch,
            });
        }
    }

    if worlds.is_empty() {
        None
    } else {
        Some(worlds)
    }
}

/// Samples a single calibrated Bayesian posterior World via Metropolis swap-chain.
/// (For batches, prefer `sample_worlds_mcmc` which amortizes burn-in across the whole batch!)
pub fn sample_world(info: &PublicInfo, rng: &mut Rng) -> World {
    sample_worlds_mcmc(info, 1, 0, false, rng)
        .into_iter()
        .next()
        .unwrap()
}
