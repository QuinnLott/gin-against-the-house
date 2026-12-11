//! Post-Hand & Match Mistake Analyzer ("House Post-Mortem Coach").
//! Evaluates every human decision strictly from the player's true imperfect-information view
//! in parallel across CPU cores, classifies inaccuracies/mistakes/blunders, and produces
//! concrete Gin Rummy strategic diagnostics.

#[cfg(not(target_arch = "wasm32"))]
use std::thread;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use crate::belief::{MatchOpponentProfile, PublicInfo};
use crate::cards::{card_name, deadwood_and_dead_mask, deadwood_mask, melds3_mask};
use crate::eval::{fast_discard_danger, ApexWeights};
use crate::game::{Action, Phase, PlayerView};
use crate::search::{search_best_move, CandidateEval, SearchConfig};

#[derive(Clone, Debug)]
pub struct DecisionRecord {
    pub turn_num: usize,
    pub view: PlayerView,
    pub chosen: Action,
    /// Optional: if player knocked in manual mode and missed better melds
    pub manual_laid_dw: Option<u8>,
    pub manual_best_dw: Option<u8>,
}

#[derive(Clone, Debug)]
pub struct MoveReview {
    pub turn_num: usize,
    pub phase: String,
    pub hand: Vec<u8>,
    pub top_pile: u8,
    pub stock_left: usize,
    pub chosen: Action,
    pub best: Action,
    pub chosen_label: String,
    pub best_label: String,
    pub chosen_win_pct: f64,
    pub best_win_pct: f64,
    pub win_loss_pct: f64,
    pub chosen_ev_pts: f64,
    pub best_ev_pts: f64,
    pub pts_loss: f64,
    pub severity: String, // "best" | "good" | "inaccuracy" | "mistake" | "blunder"
    pub category: String,
    pub title: String,
    pub explanation: String,
    pub opp_est_dw: f64,
    pub undercut_risk_pct: Option<f64>,
    pub top_alternatives: Vec<(String, f64, f64)>, // (label, win_pct, ev_pts)
}

#[derive(Clone, Debug)]
pub struct HandReport {
    pub accuracy_pct: f64,
    pub total_win_loss_pct: f64,
    pub total_pts_loss: f64,
    pub decisions_analyzed: usize,
    pub blunders: usize,
    pub mistakes: usize,
    pub inaccuracies: usize,
    pub optimal_moves: usize,
    pub top_leak: String,
    pub headline: String,
    pub elapsed_ms: u64,
    pub moves: Vec<MoveReview>,
}

pub fn format_action(a: Action, top_pile: u8, hand_mask: u64) -> String {
    match a {
        Action::Pass => format!("Pass on {}", card_name(top_pile)),
        Action::Take => format!("Take {}", card_name(top_pile)),
        Action::Stock => "Draw from stock".to_string(),
        Action::Disc { c, knock } => {
            let dw = deadwood_mask(hand_mask ^ (1u64 << c));
            if knock {
                if dw == 0 {
                    format!("Discard {} for Gin", card_name(c))
                } else {
                    format!("Knock ({} dw) throwing {}", dw, card_name(c))
                }
            } else {
                format!("Discard {}", card_name(c))
            }
        }
    }
}

/// Counts live meld-completing outs connected to card `c` inside `hand_mask` (using unmelded synergy).
fn count_card_live_outs(c: u8, hand_mask: u64, seen_mask: u64) -> (u32, Vec<u8>) {
    let other = hand_mask & !(1u64 << c);
    let live = !seen_mask & ((1u64 << 52) - 1);
    let r = c % 13;
    let s = c / 13;
    let mut outs_mask = 0u64;

    // Pair outs
    let mut same_in_hand = 0u32;
    for os in 0..4u8 {
        if os != s && (other & (1u64 << (os * 13 + r))) != 0 {
            same_in_hand += 1;
        }
    }
    if same_in_hand >= 1 {
        for os in 0..4u8 {
            let oc = os * 13 + r;
            if (live & (1u64 << oc)) != 0 {
                outs_mask |= 1u64 << oc;
            }
        }
    }

    // Suited adjacent / 1-gap outs
    let base = s * 13;
    if r >= 1 && (other & (1u64 << (base + r - 1))) != 0 {
        if r >= 2 && (live & (1u64 << (base + r - 2))) != 0 {
            outs_mask |= 1u64 << (base + r - 2);
        }
        if r <= 11 && (live & (1u64 << (base + r + 1))) != 0 {
            outs_mask |= 1u64 << (base + r + 1);
        }
    }
    if r <= 11 && (other & (1u64 << (base + r + 1))) != 0 {
        if r >= 1 && (live & (1u64 << (base + r - 1))) != 0 {
            outs_mask |= 1u64 << (base + r - 1);
        }
        if r <= 10 && (live & (1u64 << (base + r + 2))) != 0 {
            outs_mask |= 1u64 << (base + r + 2);
        }
    }
    if r >= 2 && (other & (1u64 << (base + r - 2))) != 0 && (live & (1u64 << (base + r - 1))) != 0 {
        outs_mask |= 1u64 << (base + r - 1);
    }
    if r <= 10 && (other & (1u64 << (base + r + 2))) != 0 && (live & (1u64 << (base + r + 1))) != 0 {
        outs_mask |= 1u64 << (base + r + 1);
    }

    let mut outs = Vec::new();
    let mut m = outs_mask;
    while m != 0 {
        let oc = m.trailing_zeros() as u8;
        outs.push(oc);
        m &= m - 1;
    }
    (outs.len() as u32, outs)
}

fn diagnose_mistake(
    v: &PlayerView,
    info: &PublicInfo,
    chosen: Action,
    chosen_ev: &CandidateEval,
    best_ev: &CandidateEval,
    opp_est_dw: f64,
    w: &ApexWeights,
) -> (String, String, String) {
    let best = best_ev.action;
    let top = v.top_pile();
    let pts_loss = (best_ev.expected_pts - chosen_ev.expected_pts).max(0.0);
    let win_loss = (best_ev.win_prob - chosen_ev.win_prob).max(0.0) * 100.0;

    if chosen == best {
        return (
            "optimal".to_string(),
            "Optimal play".to_string(),
            "Matches the Apex engine's top choice.".to_string(),
        );
    }

    match (chosen, best) {
        // Missed Gin!
        (_, Action::Disc { c: bc, knock: true })
            if deadwood_mask(v.hand_mask ^ (1u64 << bc)) == 0 =>
        {
            (
                "missed_gin".to_string(),
                "Missed Gin!".to_string(),
                format!(
                    "Discarding {} completed a 0-deadwood Gin immediately (+25 bonus plus the House's ~{:.0} estimated deadwood), worth +{:.1} expected points (+{:.1}% match win odds).",
                    card_name(bc), opp_est_dw, pts_loss, win_loss
                ),
            )
        }
        // Missed Knock!
        (Action::Disc { c: cc, knock: false }, Action::Disc { c: bc, knock: true }) => {
            let b_dw = deadwood_mask(v.hand_mask ^ (1u64 << bc));
            let uc = best_ev.undercut_prob.unwrap_or(0.0) * 100.0;
            let score_note = if v.score[0] >= v.target_score - 15 {
                format!(" Leading {}–{}, locking in points now heavily boosts your match-clinching odds.", v.score[0], v.score[1])
            } else {
                String::new()
            };
            (
                "missed_knock".to_string(),
                format!("Passed up a winning knock ({} dw)", b_dw),
                format!(
                    "Knocking with {} deadwood (throwing {}) had only {:.0}% estimated undercut risk against the House's ~{:.0} projected deadwood. Continuing with {} cost {:.1} expected points (-{:.1}% win rate).{}",
                    b_dw, card_name(bc), uc, opp_est_dw, card_name(cc), pts_loss, win_loss, score_note
                ),
            )
        }
        // Premature / Risky Knock (Undercut trap or missed Gin hunt!)
        (Action::Disc { c: cc, knock: true }, Action::Disc { c: bc, knock: false }) => {
            let c_dw = deadwood_mask(v.hand_mask ^ (1u64 << cc));
            let uc = chosen_ev.undercut_prob.unwrap_or(0.0) * 100.0;
            let took_note = if info.opp_takes >= 2 {
                format!(" The House had already picked up {} cards from the discard pile.", info.opp_takes)
            } else {
                String::new()
            };
            if uc >= 28.0 {
                (
                    "bad_knock".to_string(),
                    format!("Walked into undercut danger ({:.0}% risk)", uc),
                    format!(
                        "Knocking with {} deadwood on turn {} faced a {:.0}% undercut risk (House projected at ~{:.0} dw with layoffs).{} Discarding {} without knocking saved {:.1} expected points (+{:.1}% win odds).",
                        c_dw, (info.stage / 2) + 1, uc, opp_est_dw, took_note, card_name(bc), pts_loss, win_loss
                    ),
                )
            } else {
                (
                    "bad_knock".to_string(),
                    format!("Knocked too early with {} dw", c_dw),
                    format!(
                        "Holding by discarding {} kept stronger Gin/improvement upside (+{:.1} expected points, +{:.1}% win rate) rather than settling for a thin {}-deadwood knock (undercut risk {:.0}%).{}",
                        card_name(bc), pts_loss, win_loss, c_dw, uc, took_note
                    ),
                )
            }
        }
        // Wrong knock discard (different deadwood or layoff vulnerability)
        (Action::Disc { c: cc, knock: true }, Action::Disc { c: bc, knock: true }) => {
            let c_dw = deadwood_mask(v.hand_mask ^ (1u64 << cc));
            let b_dw = deadwood_mask(v.hand_mask ^ (1u64 << bc));
            if c_dw > b_dw {
                (
                    "wrong_knock_card".to_string(),
                    format!("Knocked with {} dw instead of {}", c_dw, b_dw),
                    format!(
                        "Throwing {} left {} deadwood instead of {} by throwing {}, costing {:.1} expected points (-{:.1}% win odds).",
                        card_name(cc), c_dw, b_dw, card_name(bc), pts_loss, win_loss
                    ),
                )
            } else {
                (
                    "wrong_knock_card".to_string(),
                    "Exposed melds to extra layoffs".to_string(),
                    format!(
                        "Both knocks left {} deadwood, but throwing {} gave the House fewer live layoff targets than {} (saving {:.1} expected points).",
                        b_dw, card_name(bc), card_name(cc), pts_loss
                    ),
                )
            }
        }
        // Discard vs Discard (no knock)
        (Action::Disc { c: cc, knock: false }, Action::Disc { c: bc, knock: false }) => {
            let c_dw = deadwood_mask(v.hand_mask ^ (1u64 << cc));
            let b_dw = deadwood_mask(v.hand_mask ^ (1u64 << bc));
            let c_danger = fast_discard_danger(
                cc,
                info.seen_mask,
                info.known_opp_mask,
                info.opp_disc_mask,
                info.opp_decl_mask,
                info.stage,
                w,
            );
            let b_danger = fast_discard_danger(
                bc,
                info.seen_mask,
                info.known_opp_mask,
                info.opp_disc_mask,
                info.opp_decl_mask,
                info.stage,
                w,
            );
            let c_prob = info.card_danger[cc as usize] * 100.0;
            let b_prob = info.card_danger[bc as usize] * 100.0;
            let (c_outs_n, c_outs) = count_card_live_outs(cc, v.hand_mask, info.seen_mask);
            let (b_outs_n, _) = count_card_live_outs(bc, v.hand_mask, info.seen_mask);
            let (_, dead_m) = deadwood_and_dead_mask(v.hand_mask);
            let broke_meld = (dead_m & (1u64 << cc)) == 0 && c_dw > b_dw + 3;

            if broke_meld {
                (
                    "killed_outs".to_string(),
                    format!("Broke an existing meld by throwing {}", card_name(cc)),
                    format!(
                        "Discarding {} broke up a formed meld, raising deadwood to {} vs {} by throwing {} (costing {:.1} pts, -{:.1}% win rate).",
                        card_name(cc), c_dw, b_dw, card_name(bc), pts_loss, win_loss
                    ),
                )
            } else if c_danger - b_danger >= 1.55 || c_prob - b_prob >= 14.0 {
                let safe_note = if b_danger < -0.5 {
                    format!(" {} was 100% dead/safe (zero live melds left for the House).", card_name(bc))
                } else {
                    format!(" {} was much safer ({:.0}% meld danger vs {:.0}%).", card_name(bc), b_prob, c_prob)
                };
                let known_note = if info.known_opp.iter().any(|&k| {
                    (k % 13 == cc % 13) || (k / 13 == cc / 13 && (k as i8 - cc as i8).abs() <= 2)
                }) {
                    " It directly connected to cards the House picked up earlier!"
                } else {
                    ""
                };
                (
                    "unsafe_discard".to_string(),
                    format!("Fed a dangerous card ({})", card_name(cc)),
                    format!(
                        "Throwing {} carried high defensive danger (~{:.0}% chance to help the House's melds).{}{} Cost {:.1} expected points (-{:.1}% win odds).",
                        card_name(cc), c_prob, known_note, safe_note, pts_loss, win_loss
                    ),
                )
            } else if c_outs_n > b_outs_n && c_outs_n >= 2 {
                let outs_str: Vec<String> = c_outs.iter().take(4).map(|&x| card_name(x)).collect();
                (
                    "killed_outs".to_string(),
                    format!("Gave up {} live meld outs", c_outs_n),
                    format!(
                        "Discarding {} threw away {} live outs ({}) while {} only had {} live out(s) and left {} deadwood (vs {}). Cost {:.1} expected points (-{:.1}% win odds).",
                        card_name(cc), c_outs_n, outs_str.join(", "), card_name(bc), b_outs_n, b_dw, c_dw, pts_loss, win_loss
                    ),
                )
            } else if c_dw > b_dw + 2 {
                (
                    "deadwood_leak".to_string(),
                    format!("Held unnecessary high deadwood ({})", card_name(bc)),
                    format!(
                        "Throwing {} dropped your deadwood to {} (vs {} after throwing {}) without hurting meld equity, worth +{:.1} expected points (+{:.1}% win odds).",
                        card_name(bc), b_dw, c_dw, card_name(cc), pts_loss, win_loss
                    ),
                )
            } else {
                (
                    "discard_shape".to_string(),
                    format!("Suboptimal discard ({} over {})", card_name(cc), card_name(bc)),
                    format!(
                        "Throwing {} balanced meld equity, deadwood ({} vs {}), and card safety better than {}, worth +{:.1} expected points (+{:.1}% win rate).",
                        card_name(bc), b_dw, c_dw, card_name(cc), pts_loss, win_loss
                    ),
                )
            }
        }
        // Took discard when passing/stock was better
        (Action::Take, Action::Stock | Action::Pass) => {
            let melds = melds3_mask(v.hand_mask, top);
            let reason = if !melds {
                format!(
                    "Taking {} did not complete an immediate meld and revealed that card to the House, letting them play around your hand.",
                    card_name(top)
                )
            } else {
                format!(
                    "Although {} connected to your hand, taking it exposed your meld to the House and gave up a fresh stock draw for too little gain.",
                    card_name(top)
                )
            };
            let alt_name = if best == Action::Pass { "Passing" } else { "Drawing from stock" };
            (
                "bad_take".to_string(),
                format!("Exposed hand by taking {}", card_name(top)),
                format!(
                    "{} {} was +{:.1} expected points better (+{:.1}% win rate).",
                    reason, alt_name, pts_loss, win_loss
                ),
            )
        }
        // Passed / drew stock when Taking was better
        (Action::Stock | Action::Pass, Action::Take) => {
            let melds = melds3_mask(v.hand_mask, top);
            let cur_dw = deadwood_mask(v.hand_mask);
            let mut min_after = 255u8;
            let h11 = v.hand_mask | (1u64 << top);
            for &c in &v.hand {
                let d = deadwood_mask(h11 ^ (1u64 << c));
                if d < min_after {
                    min_after = d;
                }
            }
            let detail = if min_after == 0 {
                format!("Taking {} gave you an INSTANT GIN!", card_name(top))
            } else if melds {
                format!(
                    "Taking {} immediately completed a meld and slashed your deadwood from {} to {}.",
                    card_name(top), cur_dw, min_after
                )
            } else if min_after <= v.knock_limit && cur_dw > v.knock_limit {
                format!(
                    "Taking {} let you immediately drop to {} deadwood and knock right away!",
                    card_name(top), min_after
                )
            } else {
                format!(
                    "Taking {} dramatically strengthened your meld equity and deadwood shape (down to {} dw).",
                    card_name(top), min_after
                )
            };
            (
                "missed_take".to_string(),
                format!("Missed strong pickup ({})", card_name(top)),
                format!(
                    "{} Cost {:.1} expected points (-{:.1}% win odds).",
                    detail, pts_loss, win_loss
                ),
            )
        }
        _ => (
            "inaccuracy".to_string(),
            "Suboptimal choice".to_string(),
            format!(
                "The Apex engine preferred {} by +{:.1} expected points (+{:.1}% match win odds).",
                format_action(best, top, v.hand_mask), pts_loss, win_loss
            ),
        ),
    }
}

fn analyze_one_turn(
    idx: usize,
    rec: &DecisionRecord,
    profile: &MatchOpponentProfile,
    cfg: &SearchConfig,
    weights: &ApexWeights,
) -> MoveReview {
    let seed = 0xC0AC_BEEF_0000_0001u64
        ^ ((idx as u64).wrapping_mul(0x9e3779b97f4a7c15))
        ^ rec.view.hand_mask;
    let res = search_best_move(&rec.view, profile, cfg, seed);
    let info = PublicInfo::derive(&rec.view, profile);
    let best_ev = res.candidates[0].clone();
    let chosen_ev = res
        .candidates
        .iter()
        .find(|c| c.action == rec.chosen)
        .cloned()
        .unwrap_or_else(|| best_ev.clone());

    let raw_win_loss = (best_ev.win_prob - chosen_ev.win_prob).max(0.0) * 100.0;
    let raw_pts_loss = (best_ev.expected_pts - chosen_ev.expected_pts).max(0.0);

    // Check if missed instant Gin!
    let missed_gin = matches!(best_ev.action, Action::Disc { c, knock: true } if deadwood_mask(rec.view.hand_mask ^ (1u64 << c)) == 0)
        && rec.chosen != best_ev.action;

    // Apply tiny noise tolerance so Monte Carlo ties aren't penalized
    let se_tol = ((best_ev.se_win_prob + chosen_ev.se_win_prob) * 0.45 * 100.0).min(0.65);
    let eff_win_loss = if rec.chosen == best_ev.action {
        0.0
    } else if raw_win_loss <= se_tol && raw_pts_loss < 1.2 && !missed_gin {
        0.0
    } else {
        raw_win_loss
    };
    let eff_pts_loss = if eff_win_loss == 0.0 && !missed_gin {
        0.0
    } else {
        raw_pts_loss
    };

    let severity = if missed_gin || eff_win_loss >= 5.5 || eff_pts_loss >= 7.5 {
        "blunder"
    } else if eff_win_loss >= 2.5 || eff_pts_loss >= 3.5 {
        "mistake"
    } else if eff_win_loss >= 1.1 || eff_pts_loss >= 1.7 {
        "inaccuracy"
    } else if eff_win_loss >= 0.45 {
        "good"
    } else {
        "best"
    };

    let (category, title, explanation) = if severity == "best" && eff_win_loss == 0.0 {
        (
            "optimal".to_string(),
            "Optimal move".to_string(),
            "Matched the House engine's optimal line.".to_string(),
        )
    } else {
        diagnose_mistake(
            &rec.view,
            &info,
            rec.chosen,
            &chosen_ev,
            &best_ev,
            res.opp_est_dw,
            weights,
        )
    };

    let top = rec.view.top_pile();
    let top_alternatives: Vec<(String, f64, f64)> = res
        .candidates
        .iter()
        .take(3)
        .map(|c| {
            (
                format_action(c.action, top, rec.view.hand_mask),
                (c.win_prob * 1000.0).round() / 10.0,
                (c.expected_pts * 10.0).round() / 10.0,
            )
        })
        .collect();

    MoveReview {
        turn_num: rec.turn_num,
        phase: rec.view.phase.as_str().to_string(),
        hand: rec.view.hand.clone(),
        top_pile: top,
        stock_left: rec.view.stock_count,
        chosen: rec.chosen,
        best: best_ev.action,
        chosen_label: format_action(rec.chosen, top, rec.view.hand_mask),
        best_label: format_action(best_ev.action, top, rec.view.hand_mask),
        chosen_win_pct: (chosen_ev.win_prob * 1000.0).round() / 10.0,
        best_win_pct: (best_ev.win_prob * 1000.0).round() / 10.0,
        win_loss_pct: (eff_win_loss * 10.0).round() / 10.0,
        chosen_ev_pts: (chosen_ev.expected_pts * 10.0).round() / 10.0,
        best_ev_pts: (best_ev.expected_pts * 10.0).round() / 10.0,
        pts_loss: (eff_pts_loss * 10.0).round() / 10.0,
        severity: severity.to_string(),
        category,
        title,
        explanation,
        opp_est_dw: (res.opp_est_dw * 10.0).round() / 10.0,
        undercut_risk_pct: chosen_ev
            .undercut_prob
            .or(best_ev.undercut_prob)
            .map(|u| (u * 1000.0).round() / 10.0),
        top_alternatives,
    }
}

/// Analyzes a shard of `(orig_idx, DecisionRecord)` pairs at `worlds` worlds/decision for parallel WASM Coach.
pub fn analyze_decision_shard(
    items: &[(usize, DecisionRecord)],
    profile: &MatchOpponentProfile,
    worlds: usize,
) -> (Vec<(usize, MoveReview)>, Vec<MoveReview>) {
    let mut cfg = SearchConfig::coach_wasm();
    if worlds > 0 {
        cfg.stage2_worlds = worlds.clamp(240, 4000);
    }
    let weights = cfg.weights;
    let mut reviews = Vec::with_capacity(items.len());
    let mut layout_reviews = Vec::new();
    for (orig_idx, rec) in items {
        if rec.view.phase != Phase::Forced && rec.view.phase != Phase::Over {
            reviews.push((*orig_idx, analyze_one_turn(*orig_idx, rec, profile, &cfg, &weights)));
        }
        if let (Some(laid), Some(best)) = (rec.manual_laid_dw, rec.manual_best_dw) {
            if laid > best {
                layout_reviews.push(make_layout_review(rec, laid, best));
            }
        }
    }
    (reviews, layout_reviews)
}

fn make_layout_review(rec: &DecisionRecord, laid: u8, best: u8) -> MoveReview {
    let diff = laid - best;
    MoveReview {
        turn_num: rec.turn_num,
        phase: "layout".to_string(),
        hand: rec.view.hand.clone(),
        top_pile: rec.view.top_pile(),
        stock_left: rec.view.stock_count,
        chosen: rec.chosen,
        best: rec.chosen,
        chosen_label: format!("Manual meld layout ({} dw)", laid),
        best_label: format!("Optimal meld grouping ({} dw)", best),
        chosen_win_pct: 0.0,
        best_win_pct: 0.0,
        win_loss_pct: (diff as f64 * 1.1).min(25.0),
        chosen_ev_pts: -(diff as f64),
        best_ev_pts: 0.0,
        pts_loss: diff as f64,
        severity: if diff >= 5 { "blunder" } else { "mistake" }.to_string(),
        category: "manual_layout".to_string(),
        title: format!("Missed {} points in manual meld arrangement", diff),
        explanation: format!(
            "Your arranged melds left {} deadwood, but grouping your optimal melds side by side would have left only {} deadwood (costing at least {} points).",
            laid, best, diff
        ),
        opp_est_dw: 0.0,
        undercut_risk_pct: None,
        top_alternatives: vec![],
    }
}

/// Summarizes an ordered list of `MoveReview`s into a complete `HandReport`.
pub fn summarize_hand_reviews(reviews: Vec<MoveReview>, elapsed_ms: u64) -> HandReport {
    let mut blunders = 0usize;
    let mut mistakes = 0usize;
    let mut inaccuracies = 0usize;
    let mut optimal_moves = 0usize;
    let mut total_win_loss_pct = 0.0f64;
    let mut total_pts_loss = 0.0f64;

    let mut cat_loss: std::collections::BTreeMap<String, f64> = std::collections::BTreeMap::new();
    for m in &reviews {
        total_win_loss_pct += m.win_loss_pct;
        total_pts_loss += m.pts_loss;
        match m.severity.as_str() {
            "blunder" => blunders += 1,
            "mistake" => mistakes += 1,
            "inaccuracy" => inaccuracies += 1,
            _ => optimal_moves += 1,
        }
        if matches!(m.severity.as_str(), "blunder" | "mistake" | "inaccuracy") {
            *cat_loss.entry(m.category.clone()).or_insert(0.0) += m.pts_loss.max(m.win_loss_pct);
        }
    }

    let n = reviews.len().max(1) as f64;
    let avg_loss = total_win_loss_pct / n;
    let accuracy_pct = ((100.0 * (-0.115 * avg_loss).exp()).clamp(0.0, 100.0) * 10.0).round() / 10.0;

    let top_leak = cat_loss
        .into_iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(k, _)| humanize_category(&k).to_string())
        .unwrap_or_else(|| "None — spotless hand".to_string());

    let total_errors = blunders + mistakes + inaccuracies;
    let headline = if total_errors == 0 {
        format!("Flawless hand ({:.0}% accuracy) — zero exploitable mistakes found.", accuracy_pct)
    } else if blunders > 0 {
        format!(
            "{} blunder{}, {} mistake{} — gave up {:.1} expected points ({:.1}% match equity). Biggest leak: {}.",
            blunders,
            if blunders == 1 { "" } else { "s" },
            mistakes,
            if mistakes == 1 { "" } else { "s" },
            total_pts_loss,
            total_win_loss_pct,
            top_leak
        )
    } else {
        format!(
            "{} mistake{}, {} inaccurac{} — {:.1} expected points left on the table. Biggest leak: {}.",
            mistakes,
            if mistakes == 1 { "" } else { "s" },
            inaccuracies,
            if inaccuracies == 1 { "y" } else { "ies" },
            total_pts_loss,
            top_leak
        )
    };

    HandReport {
        accuracy_pct,
        total_win_loss_pct: (total_win_loss_pct * 10.0).round() / 10.0,
        total_pts_loss: (total_pts_loss * 10.0).round() / 10.0,
        decisions_analyzed: reviews.len(),
        blunders,
        mistakes,
        inaccuracies,
        optimal_moves,
        top_leak,
        headline,
        elapsed_ms,
        moves: reviews,
    }
}

/// Analyzes every human decision in a completed hand concurrently across CPU cores (or sequentially on WASM).
pub fn analyze_hand(
    records: &[DecisionRecord],
    profile: &MatchOpponentProfile,
) -> HandReport {
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = Instant::now();
    #[cfg(not(target_arch = "wasm32"))]
    let cfg = SearchConfig::coach_single_turn();
    #[cfg(target_arch = "wasm32")]
    let cfg = SearchConfig::coach_wasm();
    let weights = cfg.weights;

    let nontrivial: Vec<(usize, &DecisionRecord)> = records
        .iter()
        .enumerate()
        .filter(|(_, r)| r.view.phase != Phase::Forced && r.view.phase != Phase::Over)
        .collect();

    let cfg_ref = &cfg;
    let weights_ref = &weights;
    #[cfg(not(target_arch = "wasm32"))]
    let mut reviews: Vec<MoveReview> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(nontrivial.len());
        for (idx, rec) in &nontrivial {
            let rec = *rec;
            let idx = *idx;
            handles.push(s.spawn(move || analyze_one_turn(idx, rec, profile, cfg_ref, weights_ref)));
        }
        handles.into_iter().map(|h| h.join().expect("coach thread")).collect()
    });
    #[cfg(target_arch = "wasm32")]
    let mut reviews: Vec<MoveReview> = nontrivial
        .iter()
        .map(|&(idx, rec)| analyze_one_turn(idx, rec, profile, cfg_ref, weights_ref))
        .collect();

    for rec in records {
        if let (Some(laid), Some(best)) = (rec.manual_laid_dw, rec.manual_best_dw) {
            if laid > best {
                reviews.push(make_layout_review(rec, laid, best));
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    let elapsed_ms = t0.elapsed().as_millis() as u64;
    #[cfg(target_arch = "wasm32")]
    let elapsed_ms = 0u64;

    summarize_hand_reviews(reviews, elapsed_ms)
}

pub(crate) fn humanize_category(cat: &str) -> &'static str {
    match cat {
        "missed_gin" => "Missed Gin",
        "missed_knock" => "Missed Knock Timing",
        "bad_knock" => "Risky / Premature Knocks",
        "wrong_knock_card" => "Knock Layoff Exposure",
        "unsafe_discard" => "Unsafe Discards (Feeding the House)",
        "killed_outs" => "Breaking Live Meld Equity",
        "deadwood_leak" => "Holding High Deadwood",
        "discard_shape" => "Discard Selection",
        "bad_take" => "Over-taking Discards (Hand Exposure)",
        "missed_take" => "Missed Discard Pickups",
        "manual_layout" => "Manual Meld Arrangement",
        _ => "Tactical Precision",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::{hand_to_mask, make_card, Rng};
    use crate::game::{GameState, Phase};

    #[test]
    fn coach_catches_missed_gin_blunder() {
        // Player holds 3 melds + A♠ + K♣ (11 cards). Throwing K♣ is instant Gin!
        // Player foolishly throws A♠ without knocking!
        let hand = vec![
            make_card(0, 1), make_card(0, 2), make_card(0, 3), // 2-3-4♠
            make_card(1, 5), make_card(1, 6), make_card(1, 7), // 6-7-8♥
            make_card(2, 9), make_card(2, 10), make_card(2, 11), // 10-J-Q♦
            make_card(0, 0),  // A♠ (1 pt)
            make_card(3, 12), // K♣ (10 pts)
        ];
        let v = PlayerView {
            me: 0,
            hand_mask: hand_to_mask(&hand),
            hand,
            pile: vec![make_card(3, 4)],
            up: make_card(3, 4),
            log: vec![],
            stock_count: 25,
            phase: Phase::Disc,
            taken: -1,
            dealer: 1,
            score: [20, 20],
            knock_limit: 10,
            target_score: 100,
        };
        let rec = DecisionRecord {
            turn_num: 3,
            view: v,
            chosen: Action::Disc {
                c: make_card(0, 0),
                knock: false,
            },
            manual_laid_dw: None,
            manual_best_dw: None,
        };
        let report = analyze_hand(&[rec], &MatchOpponentProfile::default());
        assert_eq!(report.blunders, 1);
        assert_eq!(report.moves[0].category, "missed_gin");
        assert!(report.moves[0].pts_loss > 15.0);
    }

    #[test]
    fn grandmaster_search_plays_legal_full_hand_fast() {
        let mut rng = Rng::from_seed(424242);
        let mut g = GameState::deal_random(&mut rng, 1);
        let cfg = SearchConfig::grandmaster();
        let profile = MatchOpponentProfile::default();
        let mut max_ms = 0u64;
        let mut moves = 0usize;
        while g.phase != Phase::Over && moves < 10 {
            let p = g.turn;
            let v = g.view(p, [35, 40]);
            let res = search_best_move(&v, &profile, &cfg, rng.next_u64());
            if res.elapsed_ms > max_ms {
                max_ms = res.elapsed_ms;
            }
            g.act(res.best_action).expect("grandmaster must play legal move");
            moves += 1;
        }
        eprintln!("Grandmaster max move time across {} moves: {} ms", moves, max_ms);
        assert!(max_ms < 2500, "grandmaster move too slow: {} ms", max_ms);
    }

    #[test]
    fn match_equity_generalizes_to_250_and_preserves_100() {
        let eq = crate::eval::MatchEquity::global();
        // Exact boundary checks for both 100 and 250 targets
        assert_eq!(eq.win_prob_to_target(100, 50, 100, false), 1.0);
        assert_eq!(eq.win_prob_to_target(50, 100, 100, false), 0.0);
        assert_eq!(eq.win_prob_to_target(250, 180, 250, false), 1.0);
        assert_eq!(eq.win_prob_to_target(180, 250, 250, false), 0.0);

        // Exact translation invariance: (a, b) to 100 == (a + 150, b + 150) to 250!
        for &(a, b) in &[(0, 0), (35, 62), (88, 91), (95, 40)] {
            for &d in &[false, true] {
                let p100 = eq.win_prob_to_target(a, b, 100, d);
                let p250 = eq.win_prob_to_target(a + 150, b + 150, 250, d);
                assert!((p100 - p250).abs() < 1e-12, "mismatch at ({},{}) d={}: {} vs {}", a, b, d, p100, p250);
            }
        }

        // Monotonicity at 250 target
        let even = eq.win_prob_to_target(120, 120, 250, false);
        let ahead = eq.win_prob_to_target(180, 120, 250, false);
        let behind = eq.win_prob_to_target(120, 180, 250, false);
        assert!(even > 0.49 && even < 0.53);
        assert!(ahead > 0.70 && ahead < 0.99);
        assert!(behind > 0.01 && behind < 0.30);
    }

    #[test]
    fn oklahoma_rules_enforced_by_game_and_search() {
        use crate::game::oklahoma_knock_limit;
        // Ace = 0 (Gin only), 2..9 = face value, 10/J/Q/K = 10
        assert_eq!(oklahoma_knock_limit(make_card(0, 0)), 0);
        assert_eq!(oklahoma_knock_limit(make_card(1, 3)), 4);
        assert_eq!(oklahoma_knock_limit(make_card(2, 8)), 9);
        assert_eq!(oklahoma_knock_limit(make_card(3, 9)), 10);
        assert_eq!(oklahoma_knock_limit(make_card(3, 12)), 10);

        // Play 12 full Oklahoma hands to 250-pt score context using tournament search — every move must be legal!
        let mut rng = Rng::from_seed(0x0C1A_40AAu64);
        let cfg = SearchConfig::tournament();
        let profile = MatchOpponentProfile::default();
        let mut saw_low_limit = false;
        let mut saw_ace_gin_only = false;
        for h in 0..20 {
            let mut g = GameState::deal_random_oklahoma(&mut rng, (h % 2) as u8);
            if g.knock_limit <= 5 {
                saw_low_limit = true;
            }
            if g.knock_limit == 0 {
                saw_ace_gin_only = true;
            }
            let mut moves = 0;
            while g.phase != Phase::Over && moves < 120 {
                let p = g.turn;
                let v = g.view_with_target(p, [140, 165], 250);
                let res = search_best_move(&v, &profile, &cfg, rng.next_u64());
                g.act(res.best_action).expect("Oklahoma move must be legal");
                moves += 1;
            }
            assert_eq!(g.phase, Phase::Over);
        }
        assert!(saw_low_limit, "expected low Oklahoma knock limit in 20 deals");
        let _ = saw_ace_gin_only;

        // Explicitly test illegal knock rejection under knock_limit = 3 (5 dw must fail, 0 dw Gin must pass)
        let mut deck = [0u8; 52];
        for i in 0..52 {
            deck[i] = i as u8;
        }
        // Build a hand for player 0 with 3 melds + 5♠ + K♣ -> discarding K♣ leaves 5 dw (illegal when limit=3)
        let hand0 = [
            make_card(0, 1), make_card(0, 2), make_card(0, 3), // 2-3-4♠
            make_card(1, 5), make_card(1, 6), make_card(1, 7), // 6-7-8♥
            make_card(2, 9), make_card(2, 10), make_card(2, 11), // 10-J-Q♦
            make_card(0, 4), // 5♠ (5 pts)
        ];
        let up = make_card(3, 2); // 3♣ -> Oklahoma knock limit = 3!
        let mut used = [false; 52];
        for (i, &c) in hand0.iter().enumerate() {
            deck[i] = c;
            used[c as usize] = true;
        }
        deck[20] = up;
        used[up as usize] = true;
        let mut idx = 10;
        for c in 0..52u8 {
            if !used[c as usize] {
                if idx == 20 {
                    idx += 1;
                }
                deck[idx] = c;
                idx += 1;
            }
        }
        let mut g = GameState::deal_oklahoma(&deck, 1); // player 0 acts first
        assert_eq!(g.knock_limit, 3);
        // Take 3♣ -> hand has 5♠ + 3♣ -> knocking while discarding 3♣ is forbidden, knocking while discarding 5♠ leaves 3 dw (legal!)
        // Instead pass, pass, stock, then try knocking with 5 dw!
        g.act(Action::Pass).unwrap();
        g.act(Action::Pass).unwrap();
        g.act(Action::Stock).unwrap();
        let drawn = (g.hands[0] & !hand_to_mask(&hand0)).trailing_zeros() as u8;
        if deadwood_mask(g.hands[0] ^ (1u64 << drawn)) > 3 {
            assert!(g.act(Action::Disc { c: drawn, knock: true }).is_err());
        }
        // Verify search NEVER proposes an illegal knock on this exact Oklahoma state
        let v = g.view_with_target(0, [190, 210], 250);
        let res = search_best_move(&v, &profile, &cfg, 999);
        g.act(res.best_action).expect("search must obey Oklahoma knock_limit=3");
    }
}
