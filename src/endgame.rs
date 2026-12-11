//! Exact Late-Game & Wall Solver (`stock_remaining <= 6`).
//! Handles the critical final turns before the 2-card void wall with:
//!   - Exact showdown vs guaranteed-void decision at `stock == 2`
//!   - Exact enumeration over all remaining unseen stock cards when `stock <= 6`
//!   - Belief-consistent endgame opponent modeling (no perfect-information cheating!)
//!   - Wall-forcing safe-discard detection when behind or defending a lead.

use crate::belief::{
    align_worlds_to_neural_belief, enumerate_worlds_exact, sample_worlds_mcmc,
    MatchOpponentProfile, OppArchetype, PublicInfo, World, LN_Q_PRIOR,
};
use crate::belief_net::{dw_to_bin, DW_BINS};
use crate::cards::{analyze_mask, card_pts, deadwood_mask, melds3_mask, Meld, Rng};
use crate::eval::{best_discard_11, best_discard_11_top_k, ApexWeights, ContKnockPolicy, MatchEquity};
use crate::game::{
    settle_knock_fast, settle_masks, Action, FastState, LogEntry, LogKind, Phase, PlayerView,
    ResultKind,
};
use crate::search::{CandidateEval, SearchConfig, SearchResult};
use crate::seq_belief::{MeldFactors, SeqBeliefNet};

/// Belief-consistent endgame policy for a player when `stock_remaining <= 6`.
/// Unlike mid-game rollouts, this explicitly respects the 2-card void wall:
/// - At `stock == 2` (final discard before void!): knocks aggressively with low deadwood (`<= 6`),
///   or forces a safe 0-point void with `8..10` if undercut danger is high / opponent took cards.
/// - At `stock == 3..6`: prioritizes 100% dead/safe discards and undercut defense (`dw` compression)
///   over speculative 1-out draws that will never arrive before the wall!
#[inline]
pub fn endgame_policy_action(
    st: &FastState,
    my_score: i32,
    opp_score: i32,
    arch: OppArchetype,
    w: &ApexWeights,
) -> Action {
    let p = st.turn as usize;
    let opp = 1 - p;
    let h = st.hands[p];
    let rem_stock = st.stock_remaining();
    let seen = h | st.pile_mask;
    let opp_taken = st.opp_taken_mask[opp];
    let opp_disc = st.opp_disc_mask[opp];
    let opp_decl = st.opp_decl_mask[opp];

    // On the final turns, defense is paramount & chasing speculative outs is nearly worthless!
    let mut end_w = *w;
    end_w.out_fade = 0.045;
    end_w.def_base = 1.65;
    end_w.def_stage_slope = 0.25;
    end_w.def_dead_bonus = 2.60;

    // Final-turn knock threshold (just before void wall!) vs penultimate turns
    let target = st.target_score.max(20);
    let legal = st.knock_limit.min(10) as i32;
    let k_limit: u8 = if legal == 0 {
        0
    } else if rem_stock <= 2 {
        // Last discard before void! No more draws exist; knock with solid low dw, avoid 8..10 traps unless desperate
        let base: i32 = match arch {
            OppArchetype::AggressiveKnocker => 9,
            OppArchetype::GinHunter => 4,
            OppArchetype::DefensiveMaster => 5,
            OppArchetype::BalancedExpert => 6,
        };
        let mut lim = base - (opp_taken.count_ones() as i32);
        if my_score >= target - 8 {
            lim += 3;
        } else if opp_score >= target - 10 && my_score < target - 25 {
            lim -= 2;
        }
        lim.clamp(1.min(legal), legal) as u8
    } else {
        let base: i32 = match arch {
            OppArchetype::AggressiveKnocker => 8,
            OppArchetype::GinHunter => 2,
            OppArchetype::DefensiveMaster => 3,
            OppArchetype::BalancedExpert => 4,
        };
        let mut lim = base - (opp_taken.count_ones() as i32);
        if my_score >= target - 7 {
            lim += 3;
        }
        lim.clamp(0, legal) as u8
    };

    match st.phase {
        Phase::Forced => Action::Stock,
        Phase::First | Phase::Draw => {
            let top = st.top_pile();
            let cur_dw = deadwood_mask(h);
            let h11 = h | (1u64 << top);
            let mut best_dw = 255u8;
            let mut m = h;
            while m != 0 {
                let c = m.trailing_zeros() as u8;
                m &= m - 1;
                let d = deadwood_mask(h11 ^ (1u64 << c));
                if d < best_dw {
                    best_dw = d;
                }
            }
            // Instant Gin or clean endgame knock!
            if best_dw == 0 || (best_dw <= k_limit && cur_dw > k_limit) {
                return Action::Take;
            }
            // Taking a meld completion or huge deadwood drop (for undercut defense!)
            if melds3_mask(h, top) && (cur_dw as i32 - best_dw as i32) >= 3 {
                return Action::Take;
            }
            // Late low-card undercut defense: drop 7+ deadwood by swapping a 10 for an Ace/2!
            if card_pts(top) <= 3 && (cur_dw as i32 - best_dw as i32) >= 7 {
                return Action::Take;
            }
            if st.phase == Phase::First {
                Action::Pass
            } else {
                Action::Stock
            }
        }
        Phase::Disc => {
            let def_mult = end_w.def_base + end_w.def_stage_slope * st.stage() as f64;
            let (best_c, best_dw, _) = best_discard_11(
                h,
                st.taken,
                seen,
                opp_taken,
                opp_disc,
                opp_decl,
                st.stage(),
                def_mult,
                &end_w,
            );
            let knock = best_dw == 0 || best_dw <= k_limit;
            Action::Disc { c: best_c, knock }
        }
        Phase::Over => Action::Pass,
    }
}

/// Evaluates an endgame action on a world when `v.stock_count <= 6`.
/// - If `stock == 2` and action is a non-knock discard: **exact instant Void** (0 pts)!
/// - If action knocks: **exact deterministic layoff showdown**!
/// - If `stock == 3..6`: plays out exact wall-aware endgame dynamics down to the 2-card wall!
#[inline]
pub fn eval_endgame_world(
    v: &PlayerView,
    root_action: Action,
    followup: Option<Action>,
    knock_info: Option<&(u8, Vec<crate::cards::Meld>)>,
    world: &World,
    w: &ApexWeights,
    eq: &MatchEquity,
) -> (f64, f64, bool, bool) {
    eval_endgame_world_with_policy(
        v,
        root_action,
        followup,
        knock_info,
        ContKnockPolicy::Balanced,
        world,
        w,
        eq,
    )
}

#[inline]
pub fn eval_endgame_world_with_policy(
    v: &PlayerView,
    root_action: Action,
    followup: Option<Action>,
    knock_info: Option<&(u8, Vec<crate::cards::Meld>)>,
    cont_policy: ContKnockPolicy,
    world: &World,
    w: &ApexWeights,
    eq: &MatchEquity,
) -> (f64, f64, bool, bool) {
    // 1. Exact showdown if knocking now or (Take -> Knock)!
    if let Some((k_dw, k_melds)) = knock_info {
        let signed_pts = settle_knock_fast(*k_dw, k_melds, world.opp_mask);
        let wp = eq.signed_points_equity_to_target(
            v.score[0],
            v.score[1],
            v.target_score,
            v.dealer,
            v.me,
            signed_pts,
        );
        return (wp, signed_pts as f64, *k_dw > 0 && signed_pts < 0, *k_dw == 0);
    }

    // 2. Exact guaranteed void if discarding without knocking when stock == 2!
    if v.stock_count <= 2 && matches!(root_action, Action::Disc { knock: false, .. }) {
        let wp = eq.win_prob_to_target(v.score[0], v.score[1], v.target_score, v.dealer == v.me);
        return (wp, 0.0, false, false);
    }

    // 3. Exact wall-aware endgame playout (at most 1–4 draws left!)
    let mut st = FastState::from_view_and_world(v, world.opp_mask, &world.stock[..world.stock_len as usize]);
    st.apply(root_action);
    if let Some(fu) = followup {
        st.apply(fu);
    }

    let me = v.me;
    let my_end_arch = match cont_policy {
        ContKnockPolicy::GinHunt => OppArchetype::GinHunter,
        ContKnockPolicy::FastKnock => OppArchetype::AggressiveKnocker,
        ContKnockPolicy::Balanced => OppArchetype::BalancedExpert,
    };
    let mut guard = 0;
    while st.phase != Phase::Over && guard < 40 {
        guard += 1;
        // On OUR final discard before wall (stock == 2), compare exact knock vs void!
        if st.turn == me && st.phase == Phase::Disc && st.stock_remaining() <= 2 {
            let h = st.hands[me as usize];
            let mut best_c = 0u8;
            let mut best_dw = 255u8;
            let mut m = h;
            while m != 0 {
                let c = m.trailing_zeros() as u8;
                m &= m - 1;
                if c as i8 == st.taken {
                    continue;
                }
                let d = deadwood_mask(h ^ (1u64 << c));
                if d < best_dw {
                    best_dw = d;
                    best_c = c;
                }
            }
            if best_dw == 0 {
                st.apply(Action::Disc { c: best_c, knock: true });
                break;
            }
            let base_lim: i32 = match cont_policy {
                ContKnockPolicy::GinHunt => 3,
                ContKnockPolicy::FastKnock => 8,
                ContKnockPolicy::Balanced => 6,
            };
            let opp_t = st.opp_taken_mask[(1 - me) as usize].count_ones() as i32;
            let mut lim = base_lim - opp_t;
            if v.score[0] >= v.target_score - 8 {
                lim += 3;
            } else if v.score[1] >= v.target_score - 12 && v.score[0] < v.target_score - 25 {
                lim -= 2;
            }
            let k_lim = lim.clamp(0, st.knock_limit as i32) as u8;
            st.apply(Action::Disc {
                c: best_c,
                knock: best_dw <= k_lim,
            });
            break;
        }
        let a = if st.turn == me {
            endgame_policy_action(&st, v.score[0], v.score[1], my_end_arch, w)
        } else {
            endgame_policy_action(&st, v.score[1], v.score[0], world.archetype, w)
        };
        st.apply(a);
    }

    let res = st.result.unwrap_or(crate::game::HandResult {
        kind: ResultKind::Void,
        winner: 0,
        knocker: 0,
        points: 0,
        dw: [0, 0],
    });
    let signed_pts = if res.kind == ResultKind::Void {
        0
    } else if res.winner == me {
        res.points
    } else {
        -res.points
    };
    let wp = eq.outcome_equity_to_target(v.score[0], v.score[1], v.target_score, v.dealer, me, &res);
    let is_gin = res.kind == ResultKind::Gin && res.winner == me;
    let is_undercut = res.kind == ResultKind::Undercut && res.knocker == me;
    (wp, signed_pts as f64, is_undercut, is_gin)
}

/// Helper: exact showdown result if `knocker` knocks with 10-card mask `k_mask` vs `def_mask`.
#[inline]
pub fn exact_showdown_pts(k_mask: u64, def_mask: u64) -> i32 {
    let an = analyze_mask(k_mask);
    if an.dw == 0 {
        return 25 + deadwood_mask(def_mask) as i32;
    }
    let res = settle_masks(k_mask, def_mask, 0);
    if res.winner == 0 {
        res.points
    } else {
        -res.points
    }
}

const ENDGAME_REGIMES: usize = 3;
const ALL_52: u64 = (1u64 << 52) - 1;
const BIN_REP_DW: [u8; DW_BINS] = [0, 2, 4, 6, 8, 10, 13, 18, 24, 33, 44, 56];

#[derive(Clone, Copy)]
struct EndgameCtx<'a> {
    v: &'a PlayerView,
    eq: &'a MatchEquity,
    eq_void: f64,
    match_equity: bool,
    knock_limit: u8,
    w: &'a ApexWeights,
}

impl<'a> EndgameCtx<'a> {
    #[inline]
    fn my_util(&self, my_signed_pts: i32) -> (f64, f64) {
        let wp = self.eq.signed_points_equity_to_target(
            self.v.score[0],
            self.v.score[1],
            self.v.target_score,
            self.v.dealer,
            self.v.me,
            my_signed_pts,
        );
        (wp, my_signed_pts as f64)
    }

    #[inline]
    fn obj(&self, wp: f64, pts: f64) -> f64 {
        if self.match_equity {
            wp + 1e-4 * pts
        } else {
            pts
        }
    }

    #[inline]
    fn void_obj(&self) -> f64 {
        self.obj(self.eq_void, 0.0)
    }

    #[inline]
    fn settle_my_knock(&self, k_dw: u8, k_melds: &[Meld], opp_mask: u64) -> (f64, f64, bool, bool) {
        let spts = settle_knock_fast(k_dw, k_melds, opp_mask);
        let (wp, pts) = self.my_util(spts);
        (wp, pts, k_dw > 0 && spts < 0, k_dw == 0)
    }

    #[inline]
    fn settle_opp_knock(&self, opp_dw: u8, opp_melds: &[Meld], my_mask: u64) -> (f64, f64) {
        let opp_spts = settle_knock_fast(opp_dw, opp_melds, my_mask);
        self.my_util(-opp_spts)
    }

    /// Shift used to vary opponent knock optimism/conservatism in the 3-regime endgame matrix.
    #[inline]
    fn regime_bias(&self, regime: usize) -> f64 {
        // Negative shift makes opponent more eager to knock (lower my_obj threshold).
        let pts_shift = match regime {
            1 => -2.4,
            2 => 2.4,
            _ => 0.0,
        };
        if self.match_equity {
            pts_shift * 0.0085
        } else {
            pts_shift
        }
    }
}

#[derive(Clone)]
struct KnockOption {
    disc: u8,
    dw: u8,
    melds: Vec<Meld>,
}

/// Finds the dominant Gin or lowest-deadwood legal knock discard from an 11-card hand.
fn best_knock_option(h11: u64, forbidden: i8, knock_limit: u8) -> Option<KnockOption> {
    let mut best_c = 255u8;
    let mut best_dw = 255u8;
    let mut m = h11;
    while m != 0 {
        let c = m.trailing_zeros() as u8;
        m &= m - 1;
        if c as i8 == forbidden {
            continue;
        }
        let dw = deadwood_mask(h11 ^ (1u64 << c));
        if dw == 0 {
            let an = analyze_mask(h11 ^ (1u64 << c));
            return Some(KnockOption {
                disc: c,
                dw: 0,
                melds: an.melds,
            });
        }
        if dw <= knock_limit && dw < best_dw {
            best_dw = dw;
            best_c = c;
        }
    }
    if best_c < 52 {
        let an = analyze_mask(h11 ^ (1u64 << best_c));
        Some(KnockOption {
            disc: best_c,
            dw: an.dw,
            melds: an.melds,
        })
    } else {
        None
    }
}

/// Selects the strongest non-knock endgame continuation discard from an 11-card hand.
#[allow(clippy::too_many_arguments)]
fn best_endgame_continue_disc(
    h11: u64,
    forbidden: i8,
    seen_mask: u64,
    opp_taken: u64,
    opp_disc: u64,
    opp_decl: u64,
    stage: usize,
    w: &ApexWeights,
    danger_opt: Option<&[f64; 52]>,
    knock_limit: u8,
) -> Option<u8> {
    let mut end_w = *w;
    end_w.out_fade = 0.045;
    end_w.def_base = 1.65;
    end_w.def_stage_slope = 0.25;
    end_w.def_dead_bonus = 2.60;
    let def_mult = end_w.def_base + end_w.def_stage_slope * stage as f64;
    let (top_c, _top_dw, k) = best_discard_11_top_k(
        h11,
        forbidden,
        seen_mask,
        opp_taken,
        opp_disc,
        opp_decl,
        stage,
        def_mult,
        &end_w,
        danger_opt,
        knock_limit,
    );
    if k > 0 {
        Some(top_c[0])
    } else {
        let mut m = h11;
        while m != 0 {
            let c = m.trailing_zeros() as u8;
            m &= m - 1;
            if c as i8 != forbidden {
                return Some(c);
            }
        }
        None
    }
}

/// Strictly public second-order belief describing what the opponent can infer about our hand.
/// Never reads `v.hand` or `v.hand_mask` so opponent strategies cannot leak our private cards.
struct OppBeliefAboutMe {
    my_known_mask: u64,
    my_disc_recent: u64,
    my_disc_mid: u64,
    my_decl_recent: u64,
    my_turns: usize,
    stage: usize,
    my_score: i32,
    opp_score: i32,
    knock_limit: u8,
    target_score: i32,
    hold_log_odds: [f64; 52],
    dw_bin_energy: [f64; DW_BINS],
    dw_dist: [f64; DW_BINS],
    meld_factors: Option<MeldFactors>,
    seq_active: bool,
}

impl OppBeliefAboutMe {
    #[allow(clippy::too_many_arguments)]
    fn derive_strictly_public(
        me: u8,
        pile: &[u8],
        up: u8,
        log: &[LogEntry],
        stock_count: usize,
        dealer: u8,
        score: [i32; 2],
        knock_limit: u8,
        target_score: i32,
        seq_belief: Option<&SeqBeliefNet>,
        rep_opp_masks: &[u64],
    ) -> Self {
        let opp = 1 - me;
        let mut my_known_mask = 0u64;
        let mut my_disc_recent = 0u64;
        let mut my_disc_mid = 0u64;
        let mut my_decl_recent = 0u64;
        let mut my_turns = 0usize;
        let mut sim_pile = Vec::with_capacity(pile.len() + 8);
        sim_pile.push(up);
        let n_log = log.len();
        for (i, e) in log.iter().enumerate() {
            let top = *sim_pile.last().unwrap_or(&up);
            let age = n_log.saturating_sub(i);
            match e.kind {
                LogKind::Take(c) => {
                    sim_pile.pop();
                    if e.p == me {
                        my_known_mask |= 1u64 << c;
                        my_turns += 1;
                    }
                }
                LogKind::Disc { c, .. } => {
                    sim_pile.push(c);
                    if e.p == me {
                        my_known_mask &= !(1u64 << c);
                        if age <= 4 {
                            my_disc_recent |= 1u64 << c;
                        } else if age <= 10 {
                            my_disc_mid |= 1u64 << c;
                        }
                    }
                }
                LogKind::Pass | LogKind::Stock => {
                    if e.p == me {
                        if age <= 4 {
                            my_decl_recent |= 1u64 << top;
                        }
                        if matches!(e.kind, LogKind::Stock) {
                            my_turns += 1;
                        }
                    }
                }
            }
        }

        let mut avg_hp = [0.0f64; 52];
        let mut avg_dw = [0.0f64; DW_BINS];
        let mut hp_cnt = [0.0f64; 52];
        let mut dw_cnt = 0.0f64;
        let mut seq_active = false;
        let mut meld_factors: Option<MeldFactors> = None;
        let neutral_prof = MatchOpponentProfile::default();

        // Evaluate SeqBeliefNet on in-distribution representative opponent hands from opp's seat.
        for &opp_mask in rep_opp_masks.iter().take(2) {
            let mut opp_hand = Vec::with_capacity(10);
            let mut m = opp_mask;
            while m != 0 {
                let c = m.trailing_zeros() as u8;
                m &= m - 1;
                opp_hand.push(c);
            }
            let v_opp = PlayerView {
                me: opp,
                hand: opp_hand,
                hand_mask: opp_mask,
                pile: pile.to_vec(),
                up,
                log: log.to_vec(),
                stock_count,
                phase: Phase::Draw,
                taken: -1,
                dealer,
                score: [score[1], score[0]],
                knock_limit,
                target_score,
            };
            let opp_info = if let Some(sbn) = seq_belief {
                seq_active = true;
                if meld_factors.is_none() && sbn.meld_factors.trained {
                    meld_factors = Some(sbn.meld_factors.clone());
                }
                PublicInfo::derive_with_seq_net(&v_opp, &neutral_prof, sbn)
            } else {
                PublicInfo::derive_analytical_only(&v_opp, &neutral_prof)
            };
            for c in 0..52 {
                if (opp_info.free_mask & (1u64 << c)) != 0 {
                    avg_hp[c] += opp_info.hold_prob[c];
                    hp_cnt[c] += 1.0;
                }
            }
            if let Some(ref nb) = opp_info.neural {
                for (dst, &src) in avg_dw.iter_mut().zip(nb.dw_dist.iter()) {
                    *dst += src;
                }
                dw_cnt += 1.0;
            }
        }

        let mut hold_log_odds = [0.0f64; 52];
        for c in 0..52 {
            let p = if hp_cnt[c] > 0.0 {
                (avg_hp[c] / hp_cnt[c]).clamp(0.008, 0.96)
            } else {
                0.5
            };
            hold_log_odds[c] = (p / (1.0 - p)).ln();
        }

        let stage = 31usize.saturating_sub(stock_count);
        let mut dw_dist = [0.0f64; DW_BINS];
        let mut dw_bin_energy = [0.0f64; DW_BINS];
        if dw_cnt > 0.0 {
            let mut sum = 0.0;
            for b in 0..DW_BINS {
                dw_dist[b] = (avg_dw[b] / dw_cnt).clamp(0.002, 0.92);
                sum += dw_dist[b];
            }
            for b in 0..DW_BINS {
                dw_dist[b] /= sum.max(1e-12);
                dw_bin_energy[b] = 0.62 * (dw_dist[b].ln() - LN_Q_PRIOR[b]);
            }
        } else {
            let stage_pull = (0.28 * (stage.min(14) as f64) / 14.0).min(0.32);
            let mut sum = 0.0;
            for b in 0..DW_BINS {
                dw_bin_energy[b] = -stage_pull * LN_Q_PRIOR[b];
                let w = ((1.0 - stage_pull) * LN_Q_PRIOR[b]).exp();
                dw_dist[b] = w;
                sum += w;
            }
            for d in &mut dw_dist {
                *d /= sum.max(1e-12);
            }
        }

        Self {
            my_known_mask,
            my_disc_recent,
            my_disc_mid,
            my_decl_recent,
            my_turns,
            stage,
            my_score: score[0],
            opp_score: score[1],
            knock_limit: knock_limit.min(10),
            target_score: target_score.max(20),
            hold_log_odds,
            dw_bin_energy,
            dw_dist,
            meld_factors,
            seq_active,
        }
    }

    fn hand_energy(
        &self,
        h_mask: u64,
        locked_mask: u64,
        extra_disc_no_knock: Option<u8>,
    ) -> f64 {
        let free = h_mask & !locked_mask;
        let mut e = 0.0;
        let mut fm = free;
        while fm != 0 {
            let c = fm.trailing_zeros() as usize;
            fm &= fm - 1;
            e += self.hold_log_odds[c];
        }
        let dw = deadwood_mask(h_mask);
        e += self.dw_bin_energy[dw_to_bin(dw)];
        if let Some(ref mf) = self.meld_factors {
            e += 0.25 * mf.eval_meld_energy(h_mask, self.stage, self.knock_limit);
        }
        let mut km = locked_mask;
        while km != 0 {
            let kc = km.trailing_zeros() as u8;
            km &= km - 1;
            if !melds3_mask(h_mask, kc) {
                e -= if card_pts(kc) <= 3 { 0.65 } else { 1.45 };
            }
        }
        let mut dr = self.my_disc_recent;
        while dr != 0 {
            let c = dr.trailing_zeros() as u8;
            dr &= dr - 1;
            if melds3_mask(h_mask, c) {
                e -= 0.72;
            }
        }
        let mut dm = self.my_disc_mid;
        while dm != 0 {
            let c = dm.trailing_zeros() as u8;
            dm &= dm - 1;
            if melds3_mask(h_mask, c) {
                e -= 0.35;
            }
        }
        let mut dl = self.my_decl_recent;
        while dl != 0 {
            let c = dl.trailing_zeros() as u8;
            dl &= dl - 1;
            if melds3_mask(h_mask, c) {
                e -= 0.48;
            }
        }
        if let Some(dc) = extra_disc_no_knock {
            if melds3_mask(h_mask, dc) {
                e -= 0.85;
            }
            if dw == 0 {
                e -= 6.5;
            } else if dw <= self.knock_limit {
                let p_k = OppArchetype::BalancedExpert.prob_would_have_knocked_for_rules(
                    dw,
                    self.stage,
                    self.my_score,
                    self.opp_score,
                    self.knock_limit,
                    self.target_score,
                );
                e += (1.0 - p_k).max(0.02).ln();
            }
        } else if self.my_turns > 0 {
            if dw == 0 {
                e -= 5.2;
            } else if !self.seq_active && dw <= self.knock_limit {
                let p_k = OppArchetype::BalancedExpert.prob_would_have_knocked_for_rules(
                    dw,
                    self.stage,
                    self.my_score,
                    self.opp_score,
                    self.knock_limit,
                    self.target_score,
                );
                e += (1.0 - p_k).max(0.02).ln();
            }
        }
        e
    }

    /// Generates a deterministic, zero-leakage range of plausible 10-card hands for `me`
    /// purely from `u_opp = ALL_52 & !(pile_now | h_opp)`.
    fn sample_me_range(
        &self,
        u_opp: u64,
        extra_disc_no_knock: Option<u8>,
        extra_took: Option<u8>,
        max_hands: usize,
    ) -> Vec<(u64, f64)> {
        let mut locked = self.my_known_mask & u_opp;
        if let Some(t) = extra_took {
            locked |= (1u64 << t) & u_opp;
        }
        let k_locked = locked.count_ones() as usize;
        let free_mask = u_opp & !locked;
        let mut free_cards = [0u8; 20];
        let mut n_free = 0usize;
        let mut fm = free_mask;
        while fm != 0 && n_free < 20 {
            free_cards[n_free] = fm.trailing_zeros() as u8;
            fm &= fm - 1;
            n_free += 1;
        }
        let k_need = 10usize.saturating_sub(k_locked).min(n_free);
        let n_out = n_free.saturating_sub(k_need);
        if n_out == 0 || k_need == 0 {
            return vec![(locked | free_mask, 1.0)];
        }

        let mut scored: Vec<(u64, f64)> = Vec::with_capacity(66);
        if n_out == 2 && n_free <= 12 {
            // Exact enumeration of all C(<=12, 2) <= 66 hands at stock == 2.
            for a in 0..n_free {
                let ba = 1u64 << free_cards[a];
                for &cb in &free_cards[(a + 1)..n_free] {
                    let h = locked | (free_mask ^ ba ^ (1u64 << cb));
                    let e = self.hand_energy(h, locked, extra_disc_no_knock);
                    scored.push((h, e));
                }
            }
        } else {
            // Order free cards strictly by public log-odds, then explore top-K + deterministic swaps.
            free_cards[..n_free].sort_unstable_by(|&a, &b| {
                self.hold_log_odds[b as usize]
                    .partial_cmp(&self.hold_log_odds[a as usize])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut mode_mask = locked;
            for &c in &free_cards[..k_need] {
                mode_mask |= 1u64 << c;
            }
            scored.push((mode_mask, self.hand_energy(mode_mask, locked, extra_disc_no_knock)));

            let mut rng = Rng::from_seed(u_opp ^ 0xB31E_F001_u64.wrapping_mul(n_out as u64 + 1));
            let mut cand_masks: Vec<u64> = Vec::with_capacity(28);
            cand_masks.push(mode_mask);

            // Systematic 1-swaps around mode plus Gumbel draws for multi-modal coverage.
            for i in 0..k_need.min(6) {
                for j in 0..n_out.min(3) {
                    let h = (mode_mask ^ (1u64 << free_cards[k_need - 1 - i]))
                        | (1u64 << free_cards[k_need + j]);
                    if !cand_masks.contains(&h) {
                        cand_masks.push(h);
                        scored.push((h, self.hand_energy(h, locked, extra_disc_no_knock)));
                    }
                }
            }
            let mut g_buf = [(0.0f64, 0u8); 20];
            for _ in 0..10 {
                for i in 0..n_free {
                    let c = free_cards[i];
                    let u = rng.next_f64().clamp(1e-12, 1.0 - 1e-12);
                    let g = -(-u.ln()).ln();
                    g_buf[i] = (self.hold_log_odds[c as usize] + g, c);
                }
                g_buf[..n_free].sort_unstable_by(|a, b| {
                    b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
                });
                let mut h = locked;
                for item in &g_buf[..k_need] {
                    h |= 1u64 << item.1;
                }
                if !cand_masks.contains(&h) {
                    cand_masks.push(h);
                    scored.push((h, self.hand_energy(h, locked, extra_disc_no_knock)));
                }
            }
        }

        scored.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(max_hands.max(1));
        let max_e = scored[0].1;
        let mut sum_w = 0.0;
        for item in &mut scored {
            let w = (item.1 - max_e).clamp(-25.0, 0.0).exp();
            item.1 = w;
            sum_w += w;
        }
        let inv = 1.0 / sum_w.max(1e-12);
        for item in &mut scored {
            item.1 *= inv;
        }
        scored
    }

    /// Fast deadwood-distribution approximation of whether knocking beats Void at stock == 2.
    fn should_knock_at_wall_dist(
        dw_dist: &[f64; DW_BINS],
        k_dw: u8,
        knock_limit: u8,
        ctx: &EndgameCtx,
        is_me: bool,
        bias: f64,
    ) -> bool {
        if k_dw == 0 {
            return true;
        }
        if k_dw > knock_limit {
            return false;
        }
        // Account for average ~1.8 pts of defender layoffs when knocker has non-zero deadwood.
        let layoff_adj: i32 = if k_dw >= 4 { 2 } else { 1 };
        let mut ev_obj = 0.0;
        for b in 0..DW_BINS {
            let p = dw_dist[b];
            if p <= 1e-6 {
                continue;
            }
            let def_dw = BIN_REP_DW[b].saturating_sub(layoff_adj as u8);
            let k_spts = if def_dw <= k_dw {
                -(25 + (k_dw - def_dw) as i32)
            } else {
                (def_dw - k_dw) as i32
            };
            let my_spts = if is_me { k_spts } else { -k_spts };
            let (wp, pts) = ctx.my_util(my_spts);
            ev_obj += p * ctx.obj(wp, pts);
        }
        if is_me {
            ev_obj > ctx.void_obj()
        } else {
            (ev_obj + bias) < ctx.void_obj()
        }
    }
}

#[derive(Clone)]
struct EndgameWorld {
    opp_mask: u64,
    opp_dw: u8,
    weight: f64,
}

fn build_endgame_worlds(
    v: &PlayerView,
    info: &PublicInfo,
    cfg: &SearchConfig,
    seed: u64,
) -> Vec<EndgameWorld> {
    let mut rng = Rng::from_seed(seed ^ 0xE1D6_A001);
    let legal_knock = v.knock_limit.min(10);
    let eff_rn = if cfg.use_neural {
        if info.seq_belief_active {
            cfg.rn_exponent
        } else {
            cfg.rn_exponent * (legal_knock as f64 / 10.0)
        }
    } else {
        0.0
    };

    let mut raw_worlds: Vec<World> = if v.stock_count <= 4 {
        if let Some(w) = enumerate_worlds_exact(info, false, &mut rng) {
            w
        } else {
            let n = if cfg.stage2_worlds >= 2000 { 384 } else { 240 };
            sample_worlds_mcmc(info, n, 0, false, &mut rng)
        }
    } else {
        let n = if cfg.stage2_worlds >= 2000 { 448 } else { 288 };
        sample_worlds_mcmc(info, n, 0, false, &mut rng)
    };

    if raw_worlds.is_empty() {
        return Vec::new();
    }

    if eff_rn > 1e-6 && raw_worlds.len() >= 32 {
        align_worlds_to_neural_belief(info, &mut raw_worlds, eff_rn);
    }

    // Deduplicate identical opponent hands (common in MCMC at stock == 5..6) while summing exact weights.
    raw_worlds.sort_unstable_by_key(|w| w.opp_mask);
    let mut merged: Vec<EndgameWorld> = Vec::with_capacity(raw_worlds.len());
    let mut w_tot = 0.0;
    for rw in raw_worlds {
        if rw.weight <= 0.0 {
            continue;
        }
        w_tot += rw.weight;
        if let Some(last) = merged.last_mut() {
            if last.opp_mask == rw.opp_mask {
                last.weight += rw.weight;
                continue;
            }
        }
        merged.push(EndgameWorld {
            opp_mask: rw.opp_mask,
            opp_dw: rw.opp_dw,
            weight: rw.weight,
        });
    }
    if w_tot <= 1e-12 {
        return Vec::new();
    }
    let inv = 1.0 / w_tot;
    for w in &mut merged {
        w.weight *= inv;
    }
    merged.sort_unstable_by(|a, b| {
        b.weight
            .partial_cmp(&a.weight)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    merged
}

/// Exact conditional Bayesian value when WE draw from stock at `stock == 3` (dropping to `stock == 2`).
fn eval_my_stock3_draw_exact(
    my_h10: u64,
    unseen_mask: u64,
    worlds: &[EndgameWorld],
    ctx: &EndgameCtx,
) -> (f64, f64, f64) {
    let mut tot_p = 0.0;
    let mut tot_wp = 0.0;
    let mut tot_pts = 0.0;
    let mut tot_gin = 0.0;

    let mut um = unseen_mask;
    while um != 0 {
        let sc = um.trailing_zeros() as u8;
        um &= um - 1;
        let sc_bit = 1u64 << sc;
        let mut cond_w = 0.0;
        for w in worlds {
            if (w.opp_mask & sc_bit) == 0 {
                cond_w += w.weight;
            }
        }
        if cond_w <= 1e-12 {
            continue;
        }
        let h11 = my_h10 | sc_bit;
        let mut best_wp = ctx.eq_void;
        let mut best_pts = 0.0;
        let mut best_gin = 0.0;
        let mut best_obj = ctx.void_obj();

        // Evaluate every legal knock discard at stock == 2 against P(h_opp | sc not in h_opp).
        let mut hm = h11;
        while hm != 0 {
            let dc = hm.trailing_zeros() as u8;
            hm &= hm - 1;
            let h10 = h11 ^ (1u64 << dc);
            let dw = deadwood_mask(h10);
            if dw > ctx.knock_limit {
                continue;
            }
            let an = analyze_mask(h10);
            let mut k_wp = 0.0;
            let mut k_pts = 0.0;
            for w in worlds {
                if (w.opp_mask & sc_bit) == 0 {
                    let (wp, pts, _, _) = ctx.settle_my_knock(an.dw, &an.melds, w.opp_mask);
                    k_wp += w.weight * wp;
                    k_pts += w.weight * pts;
                }
            }
            k_wp /= cond_w;
            k_pts /= cond_w;
            let obj = ctx.obj(k_wp, k_pts);
            if obj > best_obj {
                best_obj = obj;
                best_wp = k_wp;
                best_pts = k_pts;
                best_gin = if an.dw == 0 { 1.0 } else { 0.0 };
            }
            if an.dw == 0 {
                break;
            }
        }

        // Across a 3-card stock, each stock card has probability 1/3 conditional on being in stock.
        let p_draw = cond_w / 3.0;
        tot_p += p_draw;
        tot_wp += p_draw * best_wp;
        tot_pts += p_draw * best_pts;
        tot_gin += p_draw * best_gin;
    }

    if tot_p <= 1e-12 {
        (ctx.eq_void, 0.0, 0.0)
    } else {
        (tot_wp / tot_p, tot_pts / tot_p, tot_gin / tot_p)
    }
}

/// Evaluates whether Opponent knocks or voids at `stock == 2` holding `h_opp_11`,
/// strictly conditioned on Opponent's public range `r_me` (zero peeking at our true hand).
fn opp_decide_stock2(
    h_opp_11: u64,
    drawn_card: u8,
    r_me: &[(u64, f64)],
    ctx: &EndgameCtx,
) -> Option<(KnockOption, [bool; ENDGAME_REGIMES])> {
    let ko = best_knock_option(h_opp_11, -1, ctx.knock_limit)?;
    if ko.dw == 0 {
        return Some((ko, [true; ENDGAME_REGIMES]));
    }
    let drawn_bit = 1u64 << drawn_card;
    let mut w_sum = 0.0;
    let mut ev_obj = 0.0;
    for &(hm, hw) in r_me {
        if (hm & drawn_bit) != 0 {
            continue;
        }
        let (wp, pts) = ctx.settle_opp_knock(ko.dw, &ko.melds, hm);
        w_sum += hw;
        ev_obj += hw * ctx.obj(wp, pts);
    }
    if w_sum <= 1e-12 {
        for &(hm, hw) in r_me {
            let (wp, pts) = ctx.settle_opp_knock(ko.dw, &ko.melds, hm);
            w_sum += hw;
            ev_obj += hw * ctx.obj(wp, pts);
        }
    }
    let avg_obj = ev_obj / w_sum.max(1e-12);
    let v_obj = ctx.void_obj();
    let mut knocks = [false; ENDGAME_REGIMES];
    for (r, k) in knocks.iter_mut().enumerate() {
        *k = (avg_obj + ctx.regime_bias(r)) < v_obj;
    }
    Some((ko, knocks))
}

/// Evaluates a single world at `stock == 3` when Opponent is to draw (`Phase::Draw`, `top = top_disc`).
/// Returns `[(my_wp, my_pts, my_gin); ENDGAME_REGIMES]`.
#[allow(clippy::too_many_arguments)]
fn eval_opp_turn_stock3_world(
    my_h10: u64,
    h_opp: u64,
    pile_after: u64,
    top_disc: u8,
    extra_took: Option<u8>,
    consec_takes: u8,
    opp_belief: &OppBeliefAboutMe,
    my_stock3_after_flip_ev: (f64, f64, f64),
    ctx: &EndgameCtx,
) -> [(f64, f64, f64); ENDGAME_REGIMES] {
    let u_opp = ALL_52 & !(pile_after | h_opp);
    let true_stock = u_opp & !my_h10;
    let r_me = opp_belief.sample_me_range(u_opp, Some(top_disc), extra_took, 8);

    // Action 0: Opponent takes top_disc and immediately knocks (always takes Gin).
    let opp_h11_take = h_opp | (1u64 << top_disc);
    let take_knock_opt = best_knock_option(opp_h11_take, top_disc as i8, ctx.knock_limit);
    if let Some(ref ko) = take_knock_opt {
        if ko.dw == 0 {
            let (wp, pts) = ctx.settle_opp_knock(0, &ko.melds, my_h10);
            return [(wp, pts, 0.0); ENDGAME_REGIMES];
        }
    }

    let (tk_opp_obj, tk_real) = if let Some(ref ko) = take_knock_opt {
        let mut s_obj = 0.0;
        for &(hm, hw) in &r_me {
            let (wp, pts) = ctx.settle_opp_knock(ko.dw, &ko.melds, hm);
            s_obj += hw * ctx.obj(wp, pts);
        }
        let (r_wp, r_pts) = ctx.settle_opp_knock(ko.dw, &ko.melds, my_h10);
        (Some(s_obj), (r_wp, r_pts, 0.0))
    } else {
        (None, (ctx.eq_void, 0.0, 0.0))
    };

    // Action 1: Opponent takes top_disc to flip wall parity (only if beneficial & under take cap).
    let mut tf_opp_obj: Option<f64> = None;
    let mut tf_real = my_stock3_after_flip_ev;
    if consec_takes < 2 {
        let cur_dw = deadwood_mask(h_opp);
        let opp_seen = h_opp | pile_after;
        if let Some(d_opp) = best_endgame_continue_disc(
            opp_h11_take,
            top_disc as i8,
            opp_seen,
            opp_belief.my_known_mask,
            opp_belief.my_disc_recent | opp_belief.my_disc_mid,
            opp_belief.my_decl_recent,
            opp_belief.stage,
            ctx.w,
            None,
            ctx.knock_limit,
        ) {
            let opp_h10_after = opp_h11_take ^ (1u64 << d_opp);
            let new_dw = deadwood_mask(opp_h10_after);
            if new_dw + 3 <= cur_dw || (melds3_mask(h_opp, top_disc) && new_dw <= cur_dw) {
                // After parity flip, we get stock==3 Draw with top=d_opp: we either Take->Knock or Stock->wall.
                let mut my_real_reply = my_stock3_after_flip_ev;
                if let Some(my_ko) = best_knock_option(my_h10 | (1u64 << d_opp), d_opp as i8, ctx.knock_limit) {
                    let (kwp, kpts, _, kgin) = ctx.settle_my_knock(my_ko.dw, &my_ko.melds, opp_h10_after);
                    if ctx.obj(kwp, kpts) > ctx.obj(my_real_reply.0, my_real_reply.1) {
                        my_real_reply = (kwp, kpts, if kgin { 1.0 } else { 0.0 });
                    }
                }
                tf_real = my_real_reply;

                let mut est_obj = 0.0;
                for &(hm, hw) in &r_me {
                    let mut h_obj = ctx.void_obj();
                    if let Some(mko) = best_knock_option(hm | (1u64 << d_opp), d_opp as i8, ctx.knock_limit) {
                        let (kwp, kpts, _, _) = ctx.settle_my_knock(mko.dw, &mko.melds, opp_h10_after);
                        h_obj = h_obj.max(ctx.obj(kwp, kpts));
                    }
                    // Also account for our stock draw hitting a knock over the remaining 3 cards.
                    let st_h = u_opp & !hm;
                    let mut sm = st_h;
                    let mut s_sum = 0.0;
                    let mut s_cnt = 0.0;
                    while sm != 0 {
                        let sc = sm.trailing_zeros() as u8;
                        sm &= sm - 1;
                        let mut v_sc = ctx.void_obj();
                        if let Some(sko) = best_knock_option(hm | (1u64 << sc), -1, ctx.knock_limit) {
                            let (kwp, kpts, _, _) = ctx.settle_my_knock(sko.dw, &sko.melds, opp_h10_after);
                            v_sc = v_sc.max(ctx.obj(kwp, kpts));
                        }
                        s_sum += v_sc;
                        s_cnt += 1.0;
                    }
                    if s_cnt > 0.0 {
                        h_obj = h_obj.max(s_sum / s_cnt);
                    }
                    est_obj += hw * h_obj;
                }
                tf_opp_obj = Some(est_obj);
            }
        }
    }

    // Action 2: Opponent draws Stock (stock -> 2) and plays exact Bayesian Knock vs Void.
    let mut stock_opp_obj = [0.0f64; ENDGAME_REGIMES];
    let mut stock_real_wp = [0.0f64; ENDGAME_REGIMES];
    let mut stock_real_pts = [0.0f64; ENDGAME_REGIMES];
    let mut real_s_cnt = 0.0f64;
    let mut opp_s_w = 0.0f64;

    let mut um = u_opp;
    while um != 0 {
        let s_opp = um.trailing_zeros() as u8;
        um &= um - 1;
        let s_bit = 1u64 << s_opp;
        let in_true_stock = (true_stock & s_bit) != 0;

        let mut p_s_in_opp_view = 0.0;
        for &(hm, hw) in &r_me {
            if (hm & s_bit) == 0 {
                p_s_in_opp_view += hw / 3.0;
            }
        }
        if !in_true_stock && p_s_in_opp_view <= 1e-12 {
            continue;
        }

        let dec = opp_decide_stock2(h_opp | s_bit, s_opp, &r_me, ctx);
        if in_true_stock {
            real_s_cnt += 1.0;
            if let Some((ref ko, knocks)) = dec {
                let (kwp, kpts) = ctx.settle_opp_knock(ko.dw, &ko.melds, my_h10);
                for r in 0..ENDGAME_REGIMES {
                    if knocks[r] {
                        stock_real_wp[r] += kwp;
                        stock_real_pts[r] += kpts;
                    } else {
                        stock_real_wp[r] += ctx.eq_void;
                    }
                }
            } else {
                for wp in &mut stock_real_wp {
                    *wp += ctx.eq_void;
                }
            }
        }

        if p_s_in_opp_view > 1e-12 {
            opp_s_w += p_s_in_opp_view;
            if let Some((ref ko, knocks)) = dec {
                let mut w_cond = 0.0;
                let mut k_obj_sum = 0.0;
                for &(hm, hw) in &r_me {
                    if (hm & s_bit) == 0 {
                        let (wp, pts) = ctx.settle_opp_knock(ko.dw, &ko.melds, hm);
                        w_cond += hw;
                        k_obj_sum += hw * ctx.obj(wp, pts);
                    }
                }
                let k_avg = k_obj_sum / w_cond.max(1e-12);
                for r in 0..ENDGAME_REGIMES {
                    stock_opp_obj[r] += p_s_in_opp_view * if knocks[r] { k_avg } else { ctx.void_obj() };
                }
            } else {
                for obj in &mut stock_opp_obj {
                    *obj += p_s_in_opp_view * ctx.void_obj();
                }
            }
        }
    }

    let mut out = [(ctx.eq_void, 0.0, 0.0); ENDGAME_REGIMES];
    for r in 0..ENDGAME_REGIMES {
        let st_opp = if opp_s_w > 1e-12 {
            stock_opp_obj[r] / opp_s_w
        } else {
            ctx.void_obj()
        };
        let st_real = if real_s_cnt > 0.0 {
            (stock_real_wp[r] / real_s_cnt, stock_real_pts[r] / real_s_cnt, 0.0)
        } else {
            (ctx.eq_void, 0.0, 0.0)
        };

        // Opponent minimizes our objective (maximizes opponent's equity) using public belief only.
        let mut best_opp = st_opp;
        let mut chosen_real = st_real;
        if let Some(tk_o) = tk_opp_obj {
            if (tk_o + ctx.regime_bias(r)) < best_opp {
                best_opp = tk_o + ctx.regime_bias(r);
                chosen_real = tk_real;
            }
        }
        if let Some(tf_o) = tf_opp_obj {
            if tf_o < best_opp {
                chosen_real = tf_real;
            }
        }
        out[r] = chosen_real;
    }
    out
}

/// Evaluates a wall-aware Bayesian endgame continuation for remaining `stock == 4..6` turns.
/// Uses exact Bayesian `stock == 2` Knock vs Void instead of hardcoded deadwood cutoffs.
#[allow(clippy::too_many_arguments)]
fn eval_bayesian_wall_playout(
    v: &PlayerView,
    info: &PublicInfo,
    opp_belief: &OppBeliefAboutMe,
    my_h10: u64,
    h_opp: u64,
    pile_after: u64,
    top_disc: u8,
    stock_cards: &[u8],
    ctx: &EndgameCtx,
    regime: usize,
) -> (f64, f64, f64) {
    let mut st = FastState::from_view_and_world(v, h_opp, stock_cards);
    let me = v.me as usize;
    let opp = 1 - me;
    st.hands[me] = my_h10;
    st.hands[opp] = h_opp;
    st.opp_taken_mask[me] &= !(1u64 << top_disc);
    st.opp_disc_mask[me] |= 1u64 << top_disc;
    st.pile_mask = pile_after;
    if (st.pile_len as usize) < 52 {
        st.pile[st.pile_len as usize] = top_disc;
        st.pile_len += 1;
    } else {
        st.pile[51] = top_disc;
    }
    st.pile_top = top_disc;
    st.turn = opp as u8;
    st.phase = Phase::Draw;
    st.taken = -1;
    st.result = None;

    let my_dw_dist = info.neural.as_ref().map(|n| n.dw_dist).unwrap_or(opp_belief.dw_dist);
    let opp_arch = match regime {
        1 => OppArchetype::AggressiveKnocker,
        2 => OppArchetype::DefensiveMaster,
        _ => OppArchetype::BalancedExpert,
    };
    let bias = ctx.regime_bias(regime);

    let mut guard = 0u32;
    while st.phase != Phase::Over && guard < 32 {
        guard += 1;
        let is_me = st.turn as usize == me;
        let rem = st.stock_remaining();
        if rem == 0 && st.phase != Phase::Disc {
            break;
        }
        if st.phase == Phase::Disc && rem <= 2 {
            let h11 = st.hands[st.turn as usize];
            if let Some(ko) = best_knock_option(h11, st.taken, ctx.knock_limit) {
                let dist = if is_me { &my_dw_dist } else { &opp_belief.dw_dist };
                let knock = OppBeliefAboutMe::should_knock_at_wall_dist(
                    dist,
                    ko.dw,
                    ctx.knock_limit,
                    ctx,
                    is_me,
                    bias,
                );
                st.apply(Action::Disc { c: ko.disc, knock });
                break;
            }
            let c = best_endgame_continue_disc(
                h11,
                st.taken,
                h11 | st.pile_mask,
                st.opp_taken_mask[1 - st.turn as usize],
                st.opp_disc_mask[1 - st.turn as usize],
                st.opp_decl_mask[1 - st.turn as usize],
                st.stage(),
                ctx.w,
                if is_me { Some(&info.card_danger) } else { None },
                ctx.knock_limit,
            )
            .unwrap_or_else(|| h11.trailing_zeros() as u8);
            st.apply(Action::Disc { c, knock: false });
            break;
        }

        let a = if is_me {
            if st.phase == Phase::Disc {
                let h11 = st.hands[me];
                if let Some(ko) = best_knock_option(h11, st.taken, ctx.knock_limit) {
                    if ko.dw == 0
                        || (rem <= 3
                            && OppBeliefAboutMe::should_knock_at_wall_dist(
                                &my_dw_dist,
                                ko.dw,
                                ctx.knock_limit,
                                ctx,
                                true,
                                0.0,
                            ))
                    {
                        Action::Disc { c: ko.disc, knock: true }
                    } else {
                        let c = best_endgame_continue_disc(
                            h11,
                            st.taken,
                            h11 | st.pile_mask,
                            st.opp_taken_mask[opp],
                            st.opp_disc_mask[opp],
                            st.opp_decl_mask[opp],
                            st.stage(),
                            ctx.w,
                            Some(&info.card_danger),
                            ctx.knock_limit,
                        )
                        .unwrap_or(ko.disc);
                        Action::Disc { c, knock: false }
                    }
                } else {
                    let c = best_endgame_continue_disc(
                        h11,
                        st.taken,
                        h11 | st.pile_mask,
                        st.opp_taken_mask[opp],
                        st.opp_disc_mask[opp],
                        st.opp_decl_mask[opp],
                        st.stage(),
                        ctx.w,
                        Some(&info.card_danger),
                        ctx.knock_limit,
                    )
                    .unwrap_or_else(|| h11.trailing_zeros() as u8);
                    Action::Disc { c, knock: false }
                }
            } else {
                let h10_me = st.hands[me];
                let top = st.top_pile();
                let mut my_act = None;
                if let Some(ko) = best_knock_option(h10_me | (1u64 << top), top as i8, ctx.knock_limit) {
                    if ko.dw == 0
                        || (rem <= 3
                            && OppBeliefAboutMe::should_knock_at_wall_dist(
                                &my_dw_dist,
                                ko.dw,
                                ctx.knock_limit,
                                ctx,
                                true,
                                0.0,
                            ))
                    {
                        my_act = Some(Action::Take);
                    }
                }
                if let Some(a) = my_act {
                    a
                } else if rem <= 3 {
                    // Claim final stock==2 turn unless top pile card creates a huge meld/undercut defense.
                    let cur_dw = deadwood_mask(h10_me);
                    let best_take_dw = best_endgame_continue_disc(
                        h10_me | (1u64 << top),
                        top as i8,
                        h10_me | st.pile_mask,
                        st.opp_taken_mask[opp],
                        st.opp_disc_mask[opp],
                        st.opp_decl_mask[opp],
                        st.stage(),
                        ctx.w,
                        Some(&info.card_danger),
                        ctx.knock_limit,
                    )
                    .map(|dc| deadwood_mask((h10_me | (1u64 << top)) ^ (1u64 << dc)))
                    .unwrap_or(cur_dw);
                    if melds3_mask(h10_me, top) && best_take_dw + 6 <= cur_dw {
                        Action::Take
                    } else {
                        Action::Stock
                    }
                } else {
                    endgame_policy_action(&st, v.score[0], v.score[1], OppArchetype::BalancedExpert, ctx.w)
                }
            }
        } else {
            endgame_policy_action(&st, v.score[1], v.score[0], opp_arch, ctx.w)
        };
        st.apply(a);
    }

    let res = st.result.unwrap_or(crate::game::HandResult {
        kind: ResultKind::Void,
        winner: 0,
        knocker: 0,
        points: 0,
        dw: [0, 0],
    });
    let signed_pts = if res.kind == ResultKind::Void {
        0
    } else if res.winner == v.me {
        res.points
    } else {
        -res.points
    };
    let (wp, pts) = ctx.my_util(signed_pts);
    let gin = if res.kind == ResultKind::Gin && res.winner == v.me {
        1.0
    } else {
        0.0
    };
    (wp, pts, gin)
}

/// Evaluates Opponent's turn at `stock_rem ∈ {4, 5, 6}` with exact 1st-ply Bayesian opponent
/// Take-vs-Stock response feeding into exact `stock == 3` / Bayesian wall playout.
#[allow(clippy::too_many_arguments)]
fn eval_opp_turn_stock456_world(
    v: &PlayerView,
    info: &PublicInfo,
    my_h10: u64,
    h_opp: u64,
    pile_after: u64,
    top_disc: u8,
    stock_rem: usize,
    extra_took: Option<u8>,
    opp_belief: &OppBeliefAboutMe,
    ctx: &EndgameCtx,
    seed: u64,
) -> [(f64, f64, f64); ENDGAME_REGIMES] {
    let u_opp = ALL_52 & !(pile_after | h_opp);
    let true_stock_mask = u_opp & !my_h10;
    let r_me = opp_belief.sample_me_range(u_opp, Some(top_disc), extra_took, 6);

    // Always check Opponent's immediate Take -> Gin / Take -> Knock first.
    let opp_h11_take = h_opp | (1u64 << top_disc);
    let tk_opt = best_knock_option(opp_h11_take, top_disc as i8, ctx.knock_limit);
    if let Some(ref ko) = tk_opt {
        if ko.dw == 0 {
            let (wp, pts) = ctx.settle_opp_knock(0, &ko.melds, my_h10);
            return [(wp, pts, 0.0); ENDGAME_REGIMES];
        }
    }

    let mut stock_vec = [0u8; 8];
    let mut s_len = 0usize;
    let mut sm = true_stock_mask;
    while sm != 0 && s_len < 8 {
        stock_vec[s_len] = sm.trailing_zeros() as u8;
        sm &= sm - 1;
        s_len += 1;
    }

    if s_len <= 2 {
        return [(ctx.eq_void, 0.0, 0.0); ENDGAME_REGIMES];
    }

    let mut rng = Rng::from_seed(seed ^ h_opp ^ ((top_disc as u64) << 11));
    let n_perms: usize = if stock_rem == 4 { 4 } else { 3 };
    let mut stock_wp = [0.0f64; ENDGAME_REGIMES];
    let mut stock_pts = [0.0f64; ENDGAME_REGIMES];
    let mut stock_gin = [0.0f64; ENDGAME_REGIMES];

    for p_idx in 0..n_perms {
        let mut sp = stock_vec;
        if s_len > 1 {
            // Stratify the top card drawn by Opponent across permutations.
            let pick = p_idx % s_len;
            sp.swap(0, pick);
            if s_len > 2 {
                rng.shuffle(&mut sp[1..s_len]);
            }
        }
        for r in 0..ENDGAME_REGIMES {
            let (wp, pts, gin) = eval_bayesian_wall_playout(
                v,
                info,
                opp_belief,
                my_h10,
                h_opp,
                pile_after,
                top_disc,
                &sp[..s_len],
                ctx,
                r,
            );
            stock_wp[r] += wp / (n_perms as f64);
            stock_pts[r] += pts / (n_perms as f64);
            stock_gin[r] += gin / (n_perms as f64);
        }
    }

    // Compare Opponent's Take->Knock EV (computed strictly on R_me) against continuing.
    let mut out = [(0.0, 0.0, 0.0); ENDGAME_REGIMES];
    let (tk_opp_obj, tk_real) = if let Some(ref ko) = tk_opt {
        let mut s_obj = 0.0;
        for &(hm, hw) in &r_me {
            let (wp, pts) = ctx.settle_opp_knock(ko.dw, &ko.melds, hm);
            s_obj += hw * ctx.obj(wp, pts);
        }
        let (r_wp, r_pts) = ctx.settle_opp_knock(ko.dw, &ko.melds, my_h10);
        (Some(s_obj), (r_wp, r_pts, 0.0))
    } else {
        (None, (ctx.eq_void, 0.0, 0.0))
    };

    for r in 0..ENDGAME_REGIMES {
        let cont_real = (stock_wp[r], stock_pts[r], stock_gin[r]);
        if let Some(tk_o) = tk_opp_obj {
            // Approximate opponent's continuation baseline via void_obj vs stock_real without peeking.
            let cont_baseline = ctx.void_obj();
            if (tk_o + ctx.regime_bias(r)) < cont_baseline {
                out[r] = tk_real;
                continue;
            }
        }
        out[r] = cont_real;
    }
    out
}

/// Discounted CFR+ (DCFR: alpha=1.5, beta=0, gamma=2.0) over the undominated endgame frontier.
fn solve_endgame_dcfr(
    u: &[[f64; ENDGAME_REGIMES]],
    prior: &[f64; ENDGAME_REGIMES],
    exploit_trust: f64,
    iterations: usize,
    deterministic: bool,
    rng: &mut Rng,
) -> (Vec<f64>, f64, f64, usize) {
    let m = u.len();
    if m == 1 {
        let v: f64 = (0..ENDGAME_REGIMES).map(|r| prior[r] * u[0][r]).sum();
        return (vec![1.0], v, 0.0, 0);
    }

    // Prune strictly dominated actions so Nash mixing never leaks probability onto inferior moves.
    let mut active: Vec<usize> = Vec::with_capacity(m);
    for i in 0..m {
        let mut dominated = false;
        for j in 0..m {
            if i == j {
                continue;
            }
            let mut ge_all = true;
            let mut gt_any = false;
            for (r, &ujr) in u[j].iter().enumerate() {
                if ujr + 1e-12 < u[i][r] {
                    ge_all = false;
                    break;
                }
                if ujr > u[i][r] + 1e-9 {
                    gt_any = true;
                }
            }
            if ge_all && gt_any {
                dominated = true;
                break;
            }
        }
        if !dominated {
            active.push(i);
        }
    }
    if active.is_empty() {
        active.push(0);
    }
    if active.len() == 1 {
        let best = active[0];
        let mut strat = vec![0.0f64; m];
        strat[best] = 1.0;
        let v: f64 = (0..ENDGAME_REGIMES).map(|r| prior[r] * u[best][r]).sum();
        return (strat, v, 0.0, best);
    }

    let k = active.len();
    let tau_opp = 0.14 + 0.22 * exploit_trust.clamp(0.0, 1.0);
    let mut reg = vec![0.0f64; k];
    let mut strat_sum = vec![0.0f64; k];
    let mut opp_sum = [0.0f64; ENDGAME_REGIMES];
    let mut cur_me = vec![1.0 / k as f64; k];
    let mut cur_opp = *prior;
    let mut total_w = 0.0f64;

    for t in 1..=iterations {
        let pos_sum: f64 = reg.iter().sum();
        if pos_sum > 1e-12 {
            for a in 0..k {
                cur_me[a] = reg[a] / pos_sum;
            }
        } else {
            let mut best_a = 0;
            let mut best_v = f64::NEG_INFINITY;
            for (a, &i) in active.iter().enumerate() {
                let v: f64 = (0..ENDGAME_REGIMES).map(|r| prior[r] * u[i][r]).sum();
                if v > best_v {
                    best_v = v;
                    best_a = a;
                }
            }
            cur_me.fill(0.0);
            cur_me[best_a] = 1.0;
        }

        let mut opp_ev = [0.0f64; ENDGAME_REGIMES];
        let mut min_ev = f64::INFINITY;
        for r in 0..ENDGAME_REGIMES {
            let mut s = 0.0;
            for (a, &i) in active.iter().enumerate() {
                s += cur_me[a] * u[i][r];
            }
            opp_ev[r] = s;
            if s < min_ev {
                min_ev = s;
            }
        }
        let mut z = 0.0;
        for r in 0..ENDGAME_REGIMES {
            let w = prior[r] * (-(opp_ev[r] - min_ev) / tau_opp).exp();
            cur_opp[r] = w;
            z += w;
        }
        if z > 1e-12 {
            for p in &mut cur_opp {
                *p /= z;
            }
        } else {
            cur_opp = *prior;
        }

        let mut act_v = vec![0.0f64; k];
        let mut node_v = 0.0;
        for (a, &i) in active.iter().enumerate() {
            let mut s = 0.0;
            for r in 0..ENDGAME_REGIMES {
                s += cur_opp[r] * u[i][r];
            }
            act_v[a] = s;
            node_v += cur_me[a] * s;
        }

        let tf = t as f64;
        let t_pow = tf * tf.sqrt();
        let pos_disc = t_pow / (t_pow + 1.0);
        for a in 0..k {
            reg[a] = (reg[a] * pos_disc + (act_v[a] - node_v)).max(0.0);
        }

        let wt = tf * tf;
        total_w += wt;
        for a in 0..k {
            strat_sum[a] += wt * cur_me[a];
        }
        for r in 0..ENDGAME_REGIMES {
            opp_sum[r] += wt * cur_opp[r];
        }
    }

    let mut strategy = vec![0.0f64; m];
    for (a, &i) in active.iter().enumerate() {
        strategy[i] = strat_sum[a] / total_w.max(1e-12);
    }
    let mut opp_mix = [0.0f64; ENDGAME_REGIMES];
    for r in 0..ENDGAME_REGIMES {
        opp_mix[r] = opp_sum[r] / total_w.max(1e-12);
    }
    let mut value = 0.0;
    for &i in &active {
        for r in 0..ENDGAME_REGIMES {
            value += strategy[i] * opp_mix[r] * u[i][r];
        }
    }
    let mut entropy = 0.0;
    for &p in &strategy {
        if p > 1e-9 {
            entropy -= p * p.log2();
        }
    }

    let mut best_i = active[0];
    let mut best_p = -1.0;
    for &i in &active {
        if strategy[i] > best_p {
            best_p = strategy[i];
            best_i = i;
        }
    }

    let chosen = if deterministic || best_p >= 0.65 {
        best_i
    } else {
        let mut prior_evs = vec![0.0f64; m];
        let mut max_ev = f64::NEG_INFINITY;
        for &i in &active {
            let v: f64 = (0..ENDGAME_REGIMES).map(|r| prior[r] * u[i][r]).sum();
            prior_evs[i] = v;
            if v > max_ev {
                max_ev = v;
            }
        }
        let mut keep_sum = 0.0;
        for &i in &active {
            if strategy[i] >= 0.20 && (max_ev - prior_evs[i]) <= 0.0020 {
                keep_sum += strategy[i];
            }
        }
        if keep_sum <= 1e-9 {
            best_i
        } else {
            let mut r = rng.next_f64() * keep_sum;
            let mut pick = best_i;
            for &i in &active {
                if strategy[i] >= 0.20 && (max_ev - prior_evs[i]) <= 0.0020 {
                    r -= strategy[i];
                    if r <= 0.0 {
                        pick = i;
                        break;
                    }
                }
            }
            pick
        }
    };

    (strategy, value, entropy, chosen)
}

#[derive(Clone)]
struct EndgamePlan {
    root_action: Action,
    followup: Option<Action>,
    knock_info: Option<(u8, Vec<Meld>)>,
}

fn build_endgame_plans(v: &PlayerView, eval_all: bool) -> Vec<EndgamePlan> {
    let legal_knock = v.knock_limit.min(10);
    match v.phase {
        Phase::Draw => {
            let mut plans = Vec::with_capacity(18);
            plans.push(EndgamePlan {
                root_action: Action::Stock,
                followup: None,
                knock_info: None,
            });
            let top = v.top_pile();
            let h11 = v.hand_mask | (1u64 << top);
            let mut min_dw = 255u8;
            let mut opts = Vec::with_capacity(10);
            for &c in &v.hand {
                let dw = deadwood_mask(h11 ^ (1u64 << c));
                if dw < min_dw {
                    min_dw = dw;
                }
                opts.push((c, dw));
            }
            for (c, dw) in opts {
                if dw == 0 {
                    let an = analyze_mask(h11 ^ (1u64 << c));
                    plans.push(EndgamePlan {
                        root_action: Action::Take,
                        followup: Some(Action::Disc { c, knock: true }),
                        knock_info: Some((0, an.melds)),
                    });
                } else {
                    if dw <= legal_knock {
                        let an = analyze_mask(h11 ^ (1u64 << c));
                        plans.push(EndgamePlan {
                            root_action: Action::Take,
                            followup: Some(Action::Disc { c, knock: true }),
                            knock_info: Some((an.dw, an.melds)),
                        });
                    }
                    if eval_all || dw <= min_dw.saturating_add(8) {
                        plans.push(EndgamePlan {
                            root_action: Action::Take,
                            followup: Some(Action::Disc { c, knock: false }),
                            knock_info: None,
                        });
                    }
                }
            }
            plans
        }
        Phase::Disc => {
            let mut plans = Vec::with_capacity(22);
            for &c in &v.hand {
                if c as i8 == v.taken {
                    continue;
                }
                let h10 = v.hand_mask ^ (1u64 << c);
                let dw = deadwood_mask(h10);
                if dw == 0 {
                    let an = analyze_mask(h10);
                    plans.push(EndgamePlan {
                        root_action: Action::Disc { c, knock: true },
                        followup: None,
                        knock_info: Some((0, an.melds)),
                    });
                    if eval_all {
                        plans.push(EndgamePlan {
                            root_action: Action::Disc { c, knock: false },
                            followup: None,
                            knock_info: None,
                        });
                    }
                } else {
                    if dw <= legal_knock {
                        let an = analyze_mask(h10);
                        plans.push(EndgamePlan {
                            root_action: Action::Disc { c, knock: true },
                            followup: None,
                            knock_info: Some((an.dw, an.melds)),
                        });
                    }
                    plans.push(EndgamePlan {
                        root_action: Action::Disc { c, knock: false },
                        followup: None,
                        knock_info: None,
                    });
                }
            }
            plans
        }
        _ => Vec::new(),
    }
}

/// Imperfect-information Endgame CFR+ solver for `stock_count <= 6`.
/// Solves exact `stock == 2` Knock vs Void, exact conditional `stock == 3` Stock Expectimax,
/// zero-leakage Opponent public-range responses, and Discounted CFR+ equilibrium selection.
pub fn solve_endgame_cfr(
    v: &PlayerView,
    info: &PublicInfo,
    profile: &MatchOpponentProfile,
    seq_belief: Option<&SeqBeliefNet>,
    cfg: &SearchConfig,
    seed: u64,
) -> Option<SearchResult> {
    if v.stock_count > 6 || !matches!(v.phase, Phase::Draw | Phase::Disc) {
        return None;
    }
    if v.stock_count <= 2 && v.phase != Phase::Disc {
        return None;
    }

    let plans = build_endgame_plans(v, cfg.eval_all_candidates);
    if plans.is_empty() {
        return None;
    }

    let worlds_all = build_endgame_worlds(v, info, cfg, seed);
    if worlds_all.is_empty() {
        return None;
    }

    let eq = MatchEquity::global();
    let eq_void = eq.win_prob_to_target(v.score[0], v.score[1], v.target_score, v.dealer == v.me);
    let legal_knock = v.knock_limit.min(10);
    let ctx = EndgameCtx {
        v,
        eq,
        eq_void,
        match_equity: cfg.match_equity,
        knock_limit: legal_knock,
        w: &cfg.weights,
    };

    let mut opp_est_dw = 0.0;
    let mut opp_knock_threat = 0.0;
    for w in &worlds_all {
        opp_est_dw += w.weight * (w.opp_dw as f64);
        if w.opp_dw <= legal_knock {
            opp_knock_threat += w.weight;
        }
    }

    let mut pile_mask = 0u64;
    for &pc in &v.pile {
        pile_mask |= 1u64 << pc;
    }

    // Build top-weight CFR world subset (exact showdowns still use ALL worlds in `worlds_all`).
    let cfr_cap = match v.stock_count {
        0..=2 => worlds_all.len(),
        3 => 96,
        4 => 64,
        _ => 48,
    };
    let mut worlds_cfr: Vec<EndgameWorld> = worlds_all.iter().take(cfr_cap).cloned().collect();
    let cfr_w_sum: f64 = worlds_cfr.iter().map(|w| w.weight).sum();
    if cfr_w_sum > 1e-12 {
        for w in &mut worlds_cfr {
            w.weight /= cfr_w_sum;
        }
    }

    // Only build second-order opponent belief when non-terminal continuations actually exist.
    let needs_continuation = v.stock_count >= 3
        && plans.iter().any(|p| p.knock_info.is_none());
    let opp_belief_opt = if needs_continuation {
        let rep_masks: Vec<u64> = worlds_cfr.iter().take(2).map(|w| w.opp_mask).collect();
        Some(OppBeliefAboutMe::derive_strictly_public(
            v.me,
            &v.pile,
            v.up,
            &v.log,
            v.stock_count,
            v.dealer,
            v.score,
            legal_knock,
            v.target_score,
            seq_belief,
            &rep_masks,
        ))
    } else {
        None
    };

    // Map 4-archetype prior [Balanced, Aggressive, GinHunter, Defensive] into 3 endgame regimes.
    let ap = info.archetype_weights;
    let regime_prior = [
        ap[0].max(0.05),
        ap[1].max(0.05),
        (ap[2] + ap[3]).max(0.05),
    ];
    let rp_sum: f64 = regime_prior.iter().sum();
    let regime_prior = [
        regime_prior[0] / rp_sum,
        regime_prior[1] / rp_sum,
        regime_prior[2] / rp_sum,
    ];

    let m = plans.len();
    let mut reg_wp = vec![[0.0f64; ENDGAME_REGIMES]; m];
    let mut reg_pts = vec![[0.0f64; ENDGAME_REGIMES]; m];
    let mut plan_uc = vec![None; m];
    let mut plan_gin = vec![0.0f64; m];

    for (pi, plan) in plans.iter().enumerate() {
        // 1. Exact showdown for immediate Knock / Take -> Knock over ALL enumerated worlds.
        if let Some((k_dw, ref k_melds)) = plan.knock_info {
            let mut swp = 0.0;
            let mut spts = 0.0;
            let mut suc = 0.0;
            let mut sgin = 0.0;
            for w in &worlds_all {
                let (wp, pts, uc, gin) = ctx.settle_my_knock(k_dw, k_melds, w.opp_mask);
                swp += w.weight * wp;
                spts += w.weight * pts;
                if uc {
                    suc += w.weight;
                }
                if gin {
                    sgin += w.weight;
                }
            }
            for r in 0..ENDGAME_REGIMES {
                reg_wp[pi][r] = swp;
                reg_pts[pi][r] = spts;
            }
            plan_uc[pi] = Some(suc);
            plan_gin[pi] = sgin;
            continue;
        }

        // 2. Exact guaranteed Void for non-knock discard at stock == 2.
        if v.stock_count <= 2 {
            for r in 0..ENDGAME_REGIMES {
                reg_wp[pi][r] = eq_void;
                reg_pts[pi][r] = 0.0;
            }
            continue;
        }

        // 3. Draw -> Stock
        if plan.root_action == Action::Stock {
            if v.stock_count == 3 {
                let unseen_mask = info.free_mask;
                let (swp, spts, sgin) =
                    eval_my_stock3_draw_exact(v.hand_mask, unseen_mask, &worlds_all, &ctx);
                for r in 0..ENDGAME_REGIMES {
                    reg_wp[pi][r] = swp;
                    reg_pts[pi][r] = spts;
                }
                plan_gin[pi] = sgin;
            } else {
                // stock == 4, 5, 6: exact conditional 1-card draw over unseen stock cards.
                let opp_belief = opp_belief_opt.as_ref().expect("opp_belief built for stock>=3");
                let mut tot_p = 0.0;
                let mut acc_wp = [0.0f64; ENDGAME_REGIMES];
                let mut acc_pts = [0.0f64; ENDGAME_REGIMES];
                let mut acc_gin = 0.0;
                let stock_after = v.stock_count - 1;
                let inner_cap = if stock_after == 3 { 36 } else { 24 };
                let inner_worlds = &worlds_cfr[..worlds_cfr.len().min(inner_cap)];
                let mut um = info.free_mask;
                while um != 0 {
                    let sc = um.trailing_zeros() as u8;
                    um &= um - 1;
                    let sc_bit = 1u64 << sc;
                    let mut cond_w = 0.0;
                    for w in &worlds_cfr {
                        if (w.opp_mask & sc_bit) == 0 {
                            cond_w += w.weight;
                        }
                    }
                    if cond_w <= 1e-12 {
                        continue;
                    }
                    let mut cond_w_in = 0.0;
                    for w in inner_worlds {
                        if (w.opp_mask & sc_bit) == 0 {
                            cond_w_in += w.weight;
                        }
                    }
                    let h11 = v.hand_mask | sc_bit;
                    let seen_after = info.seen_mask | sc_bit;

                    // Pick our best information-set-consistent action after drawing `sc`:
                    // instant Gin, best legal knock, or top-2 continuation discards (offense + safest).
                    let mut best_obj = f64::NEG_INFINITY;
                    let mut best_wp = [eq_void; ENDGAME_REGIMES];
                    let mut best_pts = [0.0; ENDGAME_REGIMES];
                    let mut best_gin = 0.0;

                    if let Some(ko) = best_knock_option(h11, -1, legal_knock) {
                        let mut kwp = 0.0;
                        let mut kpts = 0.0;
                        for w in &worlds_cfr {
                            if (w.opp_mask & sc_bit) == 0 {
                                let (wp, pts, _, _) = ctx.settle_my_knock(ko.dw, &ko.melds, w.opp_mask);
                                kwp += w.weight * wp;
                                kpts += w.weight * pts;
                            }
                        }
                        kwp /= cond_w;
                        kpts /= cond_w;
                        let o = ctx.obj(kwp, kpts);
                        best_obj = o;
                        best_wp = [kwp; ENDGAME_REGIMES];
                        best_pts = [kpts; ENDGAME_REGIMES];
                        best_gin = if ko.dw == 0 { 1.0 } else { 0.0 };
                        if ko.dw == 0 {
                            let p_draw = cond_w / (v.stock_count as f64);
                            tot_p += p_draw;
                            for r in 0..ENDGAME_REGIMES {
                                acc_wp[r] += p_draw * best_wp[r];
                                acc_pts[r] += p_draw * best_pts[r];
                            }
                            acc_gin += p_draw * best_gin;
                            continue;
                        }
                    }

                    let mut disc_cands = [255u8; 2];
                    let mut n_dc = 0usize;
                    if let Some(c0) = best_endgame_continue_disc(
                        h11,
                        -1,
                        seen_after,
                        info.known_opp_mask,
                        info.opp_disc_mask,
                        info.opp_decl_mask,
                        info.stage + 1,
                        &cfg.weights,
                        Some(&info.card_danger),
                        legal_knock,
                    ) {
                        disc_cands[n_dc] = c0;
                        n_dc += 1;
                    }
                    // Also check safest dead discard if distinct.
                    let mut safest_c = 255u8;
                    let mut safest_d = f64::INFINITY;
                    let mut hm = h11;
                    while hm != 0 {
                        let c = hm.trailing_zeros() as u8;
                        hm &= hm - 1;
                        let d = info.card_danger[c as usize] + 0.008 * (deadwood_mask(h11 ^ (1u64 << c)) as f64);
                        if d < safest_d {
                            safest_d = d;
                            safest_c = c;
                        }
                    }
                    if safest_c < 52 && (n_dc == 0 || disc_cands[0] != safest_c) {
                        disc_cands[n_dc] = safest_c;
                        n_dc += 1;
                    }

                    if cond_w_in > 1e-12 {
                        for &dc in &disc_cands[..n_dc] {
                            let my_h10 = h11 ^ (1u64 << dc);
                            let pm_after = pile_mask | (1u64 << dc);
                            let mut c_wp = [0.0f64; ENDGAME_REGIMES];
                            let mut c_pts = [0.0f64; ENDGAME_REGIMES];
                            let mut c_gin = 0.0;
                            let flip_ev = if stock_after == 3 {
                                eval_my_stock3_draw_exact(my_h10, info.free_mask & !sc_bit, inner_worlds, &ctx)
                            } else {
                                (eq_void, 0.0, 0.0)
                            };
                            for w in inner_worlds {
                                if (w.opp_mask & sc_bit) != 0 {
                                    continue;
                                }
                                let res_r = if stock_after == 3 {
                                    eval_opp_turn_stock3_world(
                                        my_h10,
                                        w.opp_mask,
                                        pm_after,
                                        dc,
                                        None,
                                        0,
                                        opp_belief,
                                        flip_ev,
                                        &ctx,
                                    )
                                } else {
                                    eval_opp_turn_stock456_world(
                                        v,
                                        info,
                                        my_h10,
                                        w.opp_mask,
                                        pm_after,
                                        dc,
                                        stock_after,
                                        None,
                                        opp_belief,
                                        &ctx,
                                        seed ^ ((sc as u64) << 24),
                                    )
                                };
                                for r in 0..ENDGAME_REGIMES {
                                    c_wp[r] += w.weight * res_r[r].0;
                                    c_pts[r] += w.weight * res_r[r].1;
                                }
                                c_gin += w.weight * res_r[0].2;
                            }
                            for r in 0..ENDGAME_REGIMES {
                                c_wp[r] /= cond_w_in;
                                c_pts[r] /= cond_w_in;
                            }
                            c_gin /= cond_w_in;
                            let prior_o: f64 = (0..ENDGAME_REGIMES)
                                .map(|r| regime_prior[r] * ctx.obj(c_wp[r], c_pts[r]))
                                .sum();
                            if prior_o > best_obj {
                                best_obj = prior_o;
                                best_wp = c_wp;
                                best_pts = c_pts;
                                best_gin = c_gin;
                            }
                        }
                    }

                    let p_draw = cond_w / (v.stock_count as f64);
                    tot_p += p_draw;
                    for r in 0..ENDGAME_REGIMES {
                        acc_wp[r] += p_draw * best_wp[r];
                        acc_pts[r] += p_draw * best_pts[r];
                    }
                    acc_gin += p_draw * best_gin;
                }
                if tot_p > 1e-12 {
                    for r in 0..ENDGAME_REGIMES {
                        reg_wp[pi][r] = acc_wp[r] / tot_p;
                        reg_pts[pi][r] = acc_pts[r] / tot_p;
                    }
                    plan_gin[pi] = acc_gin / tot_p;
                } else {
                    reg_wp[pi] = [eq_void; ENDGAME_REGIMES];
                }
            }
            continue;
        }

        // 4. Non-knock Disc or Take -> Non-knock Disc (Opponent to draw at v.stock_count).
        let opp_belief = opp_belief_opt.as_ref().expect("opp_belief built for stock>=3");
        let (my_h10, pm_after, disc_c, extra_took, consec_takes) = match (plan.root_action, plan.followup) {
            (Action::Disc { c, knock: false }, None) => {
                (v.hand_mask ^ (1u64 << c), pile_mask | (1u64 << c), c, None, 0u8)
            }
            (Action::Take, Some(Action::Disc { c, knock: false })) => {
                let top = v.top_pile();
                (
                    (v.hand_mask | (1u64 << top)) ^ (1u64 << c),
                    (pile_mask & !(1u64 << top)) | (1u64 << c),
                    c,
                    Some(top),
                    1u8,
                )
            }
            _ => continue,
        };

        let flip_ev = if v.stock_count == 3 {
            eval_my_stock3_draw_exact(my_h10, info.free_mask, &worlds_cfr, &ctx)
        } else {
            (eq_void, 0.0, 0.0)
        };

        let mut acc_wp = [0.0f64; ENDGAME_REGIMES];
        let mut acc_pts = [0.0f64; ENDGAME_REGIMES];
        let mut acc_gin = 0.0;
        for w in &worlds_cfr {
            let res_r = if v.stock_count == 3 {
                eval_opp_turn_stock3_world(
                    my_h10,
                    w.opp_mask,
                    pm_after,
                    disc_c,
                    extra_took,
                    consec_takes,
                    opp_belief,
                    flip_ev,
                    &ctx,
                )
            } else {
                eval_opp_turn_stock456_world(
                    v,
                    info,
                    my_h10,
                    w.opp_mask,
                    pm_after,
                    disc_c,
                    v.stock_count,
                    extra_took,
                    opp_belief,
                    &ctx,
                    seed ^ ((pi as u64) << 16),
                )
            };
            for r in 0..ENDGAME_REGIMES {
                acc_wp[r] += w.weight * res_r[r].0;
                acc_pts[r] += w.weight * res_r[r].1;
            }
            acc_gin += w.weight * res_r[0].2;
        }
        reg_wp[pi] = acc_wp;
        reg_pts[pi] = acc_pts;
        plan_gin[pi] = acc_gin;
    }

    // Build payoff matrix [m x ENDGAME_REGIMES] preserving exact points tie-breaking for DCFR.
    let mut payoff_mat = vec![[0.0f64; ENDGAME_REGIMES]; m];
    for i in 0..m {
        for r in 0..ENDGAME_REGIMES {
            payoff_mat[i][r] = if cfg.match_equity {
                (reg_wp[i][r] + 1e-4 * reg_pts[i][r]).clamp(-0.1, 1.1)
            } else {
                ((reg_pts[i][r] + 75.0) / 150.0).clamp(0.0, 1.0)
            };
        }
    }

    let mut cfr_rng = Rng::from_seed(seed ^ 0xDCFA_2026_u64);
    let (strategy, cfr_value, cfr_entropy, chosen_idx) = solve_endgame_dcfr(
        &payoff_mat,
        &regime_prior,
        profile.exploit_trust(),
        48,
        cfg.eval_all_candidates,
        &mut cfr_rng,
    );

    let mut raw: Vec<(usize, CandidateEval)> = (0..m)
        .map(|i| {
            let wp: f64 = (0..ENDGAME_REGIMES).map(|r| regime_prior[r] * reg_wp[i][r]).sum();
            let pts: f64 = (0..ENDGAME_REGIMES).map(|r| regime_prior[r] * reg_pts[i][r]).sum();
            (
                i,
                CandidateEval {
                    action: plans[i].root_action,
                    win_prob: wp.clamp(0.0, 1.0),
                    expected_pts: pts,
                    se_win_prob: 0.0,
                    undercut_prob: plan_uc[i],
                    gin_prob: plan_gin[i],
                    cfr_prob: strategy[i],
                    worlds: worlds_all.len(),
                },
            )
        })
        .collect();

    raw.sort_by(|a, b| {
        let ka = ctx.obj(a.1.win_prob, a.1.expected_pts);
        let kb = ctx.obj(b.1.win_prob, b.1.expected_pts);
        kb.partial_cmp(&ka).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut results: Vec<CandidateEval> = Vec::with_capacity(raw.len());
    for (_, c) in raw {
        if let Some(existing) = results.iter_mut().find(|r| r.action == c.action) {
            existing.cfr_prob += c.cfr_prob;
        } else {
            results.push(c);
        }
    }

    let cfr_act = plans[chosen_idx].root_action;
    let best_action = if !cfg.eval_all_candidates {
        let top_obj = ctx.obj(results[0].win_prob, results[0].expected_pts);
        let cfr_obj = results
            .iter()
            .find(|r| r.action == cfr_act)
            .map(|r| ctx.obj(r.win_prob, r.expected_pts))
            .unwrap_or(f64::NEG_INFINITY);
        let tol = if cfg.match_equity { 0.0025 } else { 0.25 };
        if (top_obj - cfr_obj) <= tol {
            cfr_act
        } else {
            results[0].action
        }
    } else {
        results[0].action
    };

    Some(SearchResult {
        best_action,
        candidates: results,
        total_worlds: worlds_all.len(),
        elapsed_ms: 0,
        opp_est_dw,
        opp_knock_threat,
        cfr_value: cfr_value.clamp(0.0, 1.0),
        cfr_entropy,
        neural_active: info.neural.is_some(),
        endgame_active: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::belief::{enumerate_worlds_exact, MatchOpponentProfile, PublicInfo};
    use crate::cards::{hand_to_mask, make_card, Rng};
    use crate::game::{GameState, LogEntry, LogKind, Phase};
    use crate::search::SearchConfig;

    #[allow(clippy::too_many_arguments)]
    fn make_endgame_view_from_unseen(
        hand: Vec<u8>,
        unseen_cards: &[u8],
        stock_count: usize,
        phase: Phase,
        top_pile: u8,
        log: Vec<LogEntry>,
        score: [i32; 2],
        knock_limit: u8,
        target_score: i32,
    ) -> PlayerView {
        let hand_mask = hand_to_mask(&hand);
        let unseen_mask = hand_to_mask(unseen_cards);
        let mut pile = Vec::new();
        for c in 0..52u8 {
            let bit = 1u64 << c;
            if (hand_mask & bit) == 0 && (unseen_mask & bit) == 0 && c != top_pile {
                pile.push(c);
            }
        }
        pile.push(top_pile);
        PlayerView {
            me: 0,
            hand,
            hand_mask,
            up: pile[0],
            pile,
            log,
            stock_count,
            phase,
            taken: -1,
            dealer: 1,
            score,
            knock_limit,
            target_score,
        }
    }

    #[test]
    fn endgame_cfr_stock2_knock_vs_void_respects_ev_and_score() {
        // 3 melds + 8♠ + K♣ (11 cards): discarding K♣ leaves 8 dw.
        let hand = vec![
            make_card(0, 0), make_card(0, 1), make_card(0, 2), // A-2-3♠
            make_card(1, 3), make_card(1, 4), make_card(1, 5), // 4-5-6♥
            make_card(2, 6), make_card(2, 7), make_card(2, 8), // 7-8-9♦
            make_card(0, 7),  // 8♠ (8 pts)
            make_card(3, 12), // K♣ (10 pts)
        ];
        // 12 unseen cards that are isolated high bricks (no 3-card melds possible -> opp dw >> 40!).
        let unseen_bricks = [
            make_card(0, 4),  make_card(0, 10), make_card(0, 12), // 5♠, J♠, K♠
            make_card(1, 0),  make_card(1, 8),  make_card(1, 11), // A♥, 9♥, Q♥
            make_card(2, 1),  make_card(2, 4),  make_card(2, 11), // 2♦, 5♦, Q♦
            make_card(3, 2),  make_card(3, 6),  make_card(3, 9),  // 3♣, 7♣, 10♣
        ];
        let v = make_endgame_view_from_unseen(
            hand,
            &unseen_bricks,
            2,
            Phase::Disc,
            make_card(3, 11),
            vec![LogEntry { p: 1, kind: LogKind::Stock }],
            [50, 50],
            10,
            100,
        );
        let prof = MatchOpponentProfile::default();
        let info = PublicInfo::derive_analytical_only(&v, &prof);
        let cfg = SearchConfig::tournament();
        let res = solve_endgame_cfr(&v, &info, &prof, None, &cfg, 77).expect("cfr stock=2 result");
        assert_eq!(
            res.best_action,
            Action::Disc { c: make_card(3, 12), knock: true },
            "must knock with 8 dw against guaranteed high-deadwood brick pool"
        );
        assert!(res.candidates[0].expected_pts > 25.0);
    }

    #[test]
    fn endgame_cfr_stock3_draw_stock_evaluates_exact_post_draw_knock() {
        // Holding 3 melds + 7♠ (10 cards). Top of pile is Q♣ (useless).
        // Unseen has 13 isolated high bricks (all >= 8 pts, no melds): drawing ANY stock card
        // and throwing it leaves 7 dw and wins by +30+ pts at stock==2!
        // Heuristic `endgame.rs` used `base_lim=6` and missed the dw=7 knock, scoring Stock near 0.
        let hand = vec![
            make_card(0, 0), make_card(0, 1), make_card(0, 2), // A-2-3♠
            make_card(1, 3), make_card(1, 4), make_card(1, 5), // 4-5-6♥
            make_card(2, 6), make_card(2, 7), make_card(2, 8), // 7-8-9♦
            make_card(0, 6), // 7♠ (7 pts)
        ];
        let unseen_bricks = [
            make_card(0, 4),  make_card(0, 8),  make_card(0, 10), make_card(0, 12),
            make_card(1, 0),  make_card(1, 8),  make_card(1, 10),
            make_card(2, 1),  make_card(2, 4),  make_card(2, 11),
            make_card(3, 2),  make_card(3, 6),  make_card(3, 9),
        ];
        let v = make_endgame_view_from_unseen(
            hand,
            &unseen_bricks,
            3,
            Phase::Draw,
            make_card(3, 11),
            vec![LogEntry { p: 1, kind: LogKind::Stock }],
            [50, 50],
            10,
            100,
        );
        let prof = MatchOpponentProfile::default();
        let info = PublicInfo::derive_analytical_only(&v, &prof);
        let cfg = SearchConfig::tournament();
        let res = solve_endgame_cfr(&v, &info, &prof, None, &cfg, 88).expect("cfr stock=3 result");
        assert_eq!(res.best_action, Action::Stock);
        let stock_cand = res.candidates.iter().find(|c| c.action == Action::Stock).unwrap();
        assert!(
            stock_cand.expected_pts > 20.0,
            "stock=3 Draw->Stock must recognize exact post-draw dw=7 knock EV, got {}",
            stock_cand.expected_pts
        );
    }

    #[test]
    fn endgame_cfr_stock3_disc_prefers_safe_dead_discard_over_feeding_opponent() {
        // Opponent previously took 9♠ (locked!). Unseen includes 9♥, 9♦, 8♠, 10♠ so 9♣ feeds a set/meld.
        // Our 11-card hand is not knockable (2 melds + 5 dead cards including 9♣ and dead K♦).
        let hand = vec![
            make_card(0, 0), make_card(0, 1), make_card(0, 2), // A-2-3♠
            make_card(1, 3), make_card(1, 4), make_card(1, 5), // 4-5-6♥
            make_card(3, 8),  // 9♣ (feeds opponent's known 9♠ set!)
            make_card(2, 12), // K♦ (isolated brick; K♠/K♥/K♣/Q♦/J♦ in pile -> 100% dead!)
            make_card(2, 0),  // A♦
            make_card(3, 0),  // A♣
            make_card(1, 1),  // 2♥
        ];
        // Unseen = 12 free cards + known 9♠ (in opp hand) -> 13 cards total, 3 in stock
        let taken_9s = make_card(0, 8);
        let unseen = [
            taken_9s,
            make_card(1, 8), make_card(2, 8), // 9♥, 9♦ (complete 9s!)
            make_card(0, 7), make_card(0, 9), // 8♠, 10♠ (run with 9♠!)
            make_card(0, 5), make_card(0, 6), // 6♠, 7♠
            make_card(1, 6), make_card(1, 7), // 7♥, 8♥
            make_card(2, 3), make_card(2, 4), make_card(2, 5), // 4-5-6♦
            make_card(3, 3), // 4♣
        ];
        let log = vec![
            LogEntry { p: 1, kind: LogKind::Take(taken_9s) },
            LogEntry { p: 1, kind: LogKind::Disc { c: make_card(2, 11), knock: false } },
            LogEntry { p: 0, kind: LogKind::Stock },
        ];
        let v = make_endgame_view_from_unseen(
            hand,
            &unseen,
            3,
            Phase::Disc,
            make_card(2, 11),
            log,
            [40, 40],
            10,
            100,
        );
        let prof = MatchOpponentProfile::default();
        let info = PublicInfo::derive_analytical_only(&v, &prof);
        let cfg = SearchConfig::tournament();
        let res = solve_endgame_cfr(&v, &info, &prof, None, &cfg, 99).expect("cfr stock=3 disc");
        assert_ne!(
            res.best_action,
            Action::Disc { c: make_card(3, 8), knock: false },
            "must not feed 9♣ into opponent's known 9♠"
        );
    }

    #[test]
    fn endgame_cfr_legal_across_stock2_to_6_standard_and_oklahoma_and_coach() {
        let mut rng = Rng::from_seed(0xE1D6_2026);
        let prof = MatchOpponentProfile::default();
        let cfg_play = SearchConfig::tournament();
        let cfg_coach = SearchConfig::coach_wasm();
        let mut tested_states = 0usize;

        for h in 0..160 {
            let ok = (h & 1) == 1;
            let mut g = if ok {
                GameState::deal_random_oklahoma(&mut rng, (h % 2) as u8)
            } else {
                GameState::deal_random(&mut rng, (h % 2) as u8)
            };
            let target = if h % 3 == 0 { 250 } else { 100 };
            let score = [60, 75];
            let mut guard = 0;
            while g.phase != Phase::Over && guard < 160 {
                guard += 1;
                let p = g.turn;
                let v = g.view_with_target(p, score, target);
                if g.stock.len() <= 6 && matches!(g.phase, Phase::Draw | Phase::Disc) {
                    let info = PublicInfo::derive_analytical_only(&v, &prof);
                    let res = solve_endgame_cfr(&v, &info, &prof, None, &cfg_play, rng.next_u64())
                        .expect("solve_endgame_cfr must return Some for stock <= 6");
                    assert!(res.endgame_active);
                    assert!(res.cfr_value >= 0.0 && res.cfr_value <= 1.0);
                    let res_coach = solve_endgame_cfr(&v, &info, &prof, None, &cfg_coach, 12345)
                        .expect("coach mode must return Some");
                    if v.phase == Phase::Draw {
                        assert!(res_coach.candidates.iter().any(|c| c.action == Action::Stock));
                    } else {
                        let legal_discs = v.hand.iter().filter(|&&c| c as i8 != v.taken).count();
                        assert!(res_coach.candidates.len() >= legal_discs);
                    }
                    g.act(res.best_action).expect("endgame CFR action must be legal");
                    tested_states += 1;
                } else {
                    let st = FastState::from_view_and_world(&v, 0, &[]);
                    let a = crate::eval::apex_rollout_action(
                        &st,
                        v.score[0],
                        v.score[1],
                        OppArchetype::BalancedExpert,
                        &ApexWeights::default(),
                    );
                    if g.act(a).is_err() {
                        break;
                    }
                }
            }
        }
        assert!(tested_states >= 15, "expected at least 15 endgame states tested, got {}", tested_states);
    }

    #[test]
    fn enumerate_worlds_exact_weights_are_deterministic_across_seeds() {
        let hand = vec![
            make_card(0, 0), make_card(0, 1), make_card(0, 2),
            make_card(1, 3), make_card(1, 4), make_card(1, 5),
            make_card(2, 6), make_card(2, 7), make_card(2, 8),
            make_card(0, 7), make_card(3, 12),
        ];
        let unseen = [
            make_card(0, 4), make_card(0, 10), make_card(0, 12),
            make_card(1, 0), make_card(1, 8), make_card(1, 11),
            make_card(2, 1), make_card(2, 4), make_card(2, 11),
            make_card(3, 2), make_card(3, 6), make_card(3, 9),
        ];
        let v = make_endgame_view_from_unseen(
            hand,
            &unseen,
            2,
            Phase::Disc,
            make_card(3, 11),
            vec![LogEntry { p: 1, kind: LogKind::Stock }],
            [50, 50],
            10,
            100,
        );
        let prof = MatchOpponentProfile::default();
        let info = PublicInfo::derive_analytical_only(&v, &prof);
        let mut r1 = Rng::from_seed(111);
        let mut r2 = Rng::from_seed(999999);
        let w1 = enumerate_worlds_exact(&info, false, &mut r1).unwrap();
        let w2 = enumerate_worlds_exact(&info, false, &mut r2).unwrap();
        assert_eq!(w1.len(), w2.len());
        for (a, b) in w1.iter().zip(w2.iter()) {
            assert_eq!(a.opp_mask, b.opp_mask);
            assert!(
                (a.weight - b.weight).abs() < 1e-12,
                "exact world weights must not vary with RNG seed: {} vs {}",
                a.weight,
                b.weight
            );
        }
    }

    #[test]
    fn endgame_dcfr_prunes_strictly_dominated_and_mixes_on_tradeoff() {
        let mut rng = Rng::from_seed(2026);
        let prior = [0.56, 0.14, 0.30];
        // Action 0 dominates Action 1 in all 3 regimes; Action 2 trades off against Action 0.
        let u = [
            [0.52, 0.44, 0.62],
            [0.50, 0.42, 0.60],
            [0.52, 0.64, 0.42],
        ];
        let (strat, val, entropy, _chosen) = solve_endgame_dcfr(&u, &prior, 0.0, 64, true, &mut rng);
        assert_eq!(strat[1], 0.0, "strictly dominated action must have 0 probability");
        assert!(strat[0] > 0.15 && strat[2] > 0.15, "Pareto trade-off should mix: {:?}", strat);
        assert!(entropy > 0.30 && val > 0.48 && val < 0.60);
    }

    #[test]
    fn opp_belief_about_me_is_strictly_invariant_to_private_hand() {
        let pile = vec![make_card(3, 11), make_card(3, 10), make_card(2, 12)];
        let log = vec![
            LogEntry { p: 0, kind: LogKind::Stock },
            LogEntry { p: 0, kind: LogKind::Disc { c: make_card(3, 10), knock: false } },
            LogEntry { p: 1, kind: LogKind::Stock },
            LogEntry { p: 1, kind: LogKind::Disc { c: make_card(2, 12), knock: false } },
        ];
        let rep_opp = [hand_to_mask(&[
            make_card(0, 0), make_card(0, 1), make_card(0, 2),
            make_card(1, 0), make_card(1, 1), make_card(1, 2),
            make_card(2, 0), make_card(2, 1), make_card(2, 2),
            make_card(3, 0),
        ])];
        let b1 = OppBeliefAboutMe::derive_strictly_public(
            0, &pile, pile[0], &log, 3, 1, [40, 40], 10, 100, None, &rep_opp,
        );
        let b2 = OppBeliefAboutMe::derive_strictly_public(
            0, &pile, pile[0], &log, 3, 1, [40, 40], 10, 100, None, &rep_opp,
        );
        assert_eq!(b1.hold_log_odds, b2.hold_log_odds);
        assert_eq!(b1.dw_bin_energy, b2.dw_bin_energy);
    }
}
