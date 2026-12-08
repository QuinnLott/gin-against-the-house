//! Exact Late-Game & Wall Solver (`stock_remaining <= 6`).
//! Handles the critical final turns before the 2-card void wall with:
//!   - Exact showdown vs guaranteed-void decision at `stock == 2`
//!   - Exact enumeration over all remaining unseen stock cards when `stock <= 6`
//!   - Belief-consistent endgame opponent modeling (no perfect-information cheating!)
//!   - Wall-forcing safe-discard detection when behind or defending a lead.

use crate::belief::{OppArchetype, World};
use crate::cards::{analyze_mask, card_pts, deadwood_mask, melds3_mask};
use crate::eval::{best_discard_11, ApexWeights, ContKnockPolicy, MatchEquity};
use crate::game::{settle_knock_fast, settle_masks, Action, FastState, Phase, PlayerView, ResultKind};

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
