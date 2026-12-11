//! Shared zero-dependency JSON API handlers used by both the native HTTP server
//! (`gin-server`) and the client-side browser WebAssembly engine (`wasm.rs`).

use crate::belief::MatchOpponentProfile;
use crate::cards::{hand_to_mask, Rng};
use crate::coach::{
    analyze_decision_shard, analyze_hand, humanize_category, DecisionRecord, HandReport, MoveReview,
};
use crate::game::{Action, LogEntry, LogKind, Phase, PlayerView};
use crate::json::Json;
use crate::legacy_bot::original_house_move;
use crate::search::{search_best_move, SearchConfig, SearchResult};

pub fn parse_action(j: &Json) -> Result<Action, String> {
    let t = j.get("t").and_then(|v| v.as_str()).ok_or("missing action.t")?;
    match t {
        "pass" => Ok(Action::Pass),
        "take" => Ok(Action::Take),
        "stock" => Ok(Action::Stock),
        "disc" => {
            let c = j.get("c").and_then(|v| v.as_i64()).ok_or("missing disc.c")? as u8;
            let knock = j.get("knock").and_then(|v| v.as_bool()).unwrap_or(false);
            Ok(Action::Disc { c, knock })
        }
        _ => Err(format!("unknown action type '{}'", t)),
    }
}

pub fn action_to_json(a: Action) -> Json {
    match a {
        Action::Pass => Json::obj(vec![("t", Json::Str("pass".to_string()))]),
        Action::Take => Json::obj(vec![("t", Json::Str("take".to_string()))]),
        Action::Stock => Json::obj(vec![("t", Json::Str("stock".to_string()))]),
        Action::Disc { c, knock } => Json::obj(vec![
            ("t", Json::Str("disc".to_string())),
            ("c", Json::Num(c as f64)),
            ("knock", Json::Bool(knock)),
        ]),
    }
}

pub fn parse_view(j: &Json) -> Result<PlayerView, String> {
    let me = j.get("me").and_then(|v| v.as_i64()).ok_or("missing view.me")? as u8;
    let hand_arr = j.get("hand").and_then(|v| v.as_arr()).ok_or("missing view.hand")?;
    let mut hand = Vec::with_capacity(hand_arr.len());
    for x in hand_arr {
        hand.push(x.as_i64().ok_or("bad card in hand")? as u8);
    }
    let pile_arr = j.get("pile").and_then(|v| v.as_arr()).ok_or("missing view.pile")?;
    let mut pile = Vec::with_capacity(pile_arr.len());
    for x in pile_arr {
        pile.push(x.as_i64().ok_or("bad card in pile")? as u8);
    }
    let up = j.get("up").and_then(|v| v.as_i64()).ok_or("missing view.up")? as u8;
    let stock_count = j
        .get("stockCount")
        .and_then(|v| v.as_i64())
        .ok_or("missing view.stockCount")? as usize;
    let phase_s = j.get("phase").and_then(|v| v.as_str()).ok_or("missing view.phase")?;
    let phase = Phase::from_str(phase_s).ok_or_else(|| format!("bad phase '{}'", phase_s))?;
    let taken = j.get("taken").and_then(|v| v.as_i64()).unwrap_or(-1) as i8;
    let dealer = j.get("dealer").and_then(|v| v.as_i64()).unwrap_or(1) as u8;

    let mut score = [0i32; 2];
    if let Some(sc) = j.get("score").and_then(|v| v.as_arr()) {
        if sc.len() >= 2 {
            score[0] = sc[0].as_i64().unwrap_or(0) as i32;
            score[1] = sc[1].as_i64().unwrap_or(0) as i32;
        }
    }
    let knock_limit = j
        .get("knockLimit")
        .and_then(|v| v.as_i64())
        .unwrap_or(10)
        .clamp(0, 10) as u8;
    let target_score = j
        .get("targetScore")
        .and_then(|v| v.as_i64())
        .unwrap_or(100)
        .clamp(20, 250) as i32;

    let log_arr = j.get("log").and_then(|v| v.as_arr()).ok_or("missing view.log")?;
    let mut log = Vec::with_capacity(log_arr.len());
    for entry in log_arr {
        let p = entry.get("p").and_then(|v| v.as_i64()).ok_or("missing log.p")? as u8;
        let t = entry.get("t").and_then(|v| v.as_str()).ok_or("missing log.t")?;
        let kind = match t {
            "pass" => LogKind::Pass,
            "stock" => LogKind::Stock,
            "take" => {
                let c = entry.get("c").and_then(|v| v.as_i64()).ok_or("missing take.c")? as u8;
                LogKind::Take(c)
            }
            "disc" => {
                let c = entry.get("c").and_then(|v| v.as_i64()).ok_or("missing disc.c")? as u8;
                let knock = entry.get("knock").and_then(|v| v.as_bool()).unwrap_or(false);
                LogKind::Disc { c, knock }
            }
            _ => return Err(format!("bad log type '{}'", t)),
        };
        log.push(LogEntry { p, kind });
    }

    let hand_mask = hand_to_mask(&hand);
    Ok(PlayerView {
        me,
        hand,
        hand_mask,
        pile,
        up,
        log,
        stock_count,
        phase,
        taken,
        dealer,
        score,
        knock_limit,
        target_score,
    })
}

pub fn parse_profile(j: Option<&Json>) -> MatchOpponentProfile {
    let mut p = MatchOpponentProfile::default();
    if let Some(obj) = j {
        p.hands_observed = obj.get("handsObserved").and_then(|v| v.as_i64()).unwrap_or(0) as u32;
        p.total_opp_knocks = obj.get("totalOppKnocks").and_then(|v| v.as_i64()).unwrap_or(0) as u32;
        p.sum_opp_knock_dw = obj.get("sumOppKnockDw").and_then(|v| v.as_i64()).unwrap_or(0) as u32;
        p.total_opp_gins = obj.get("totalOppGins").and_then(|v| v.as_i64()).unwrap_or(0) as u32;
        p.total_opp_takes = obj.get("totalOppTakes").and_then(|v| v.as_i64()).unwrap_or(0) as u32;
        p.total_opp_turns = obj.get("totalOppTurns").and_then(|v| v.as_i64()).unwrap_or(0) as u32;
    }
    p
}

pub fn move_review_to_json(m: &MoveReview) -> Json {
    let alts: Vec<Json> = m
        .top_alternatives
        .iter()
        .map(|(lbl, wp, pts)| {
            Json::obj(vec![
                ("label", Json::Str(lbl.clone())),
                ("winPct", Json::Num(*wp)),
                ("evPts", Json::Num(*pts)),
            ])
        })
        .collect();
    let hand_json: Vec<Json> = m.hand.iter().map(|&c| Json::Num(c as f64)).collect();
    let uc_json = match m.undercut_risk_pct {
        Some(v) => Json::Num(v),
        None => Json::Null,
    };
    Json::obj(vec![
        ("turn", Json::Num(m.turn_num as f64)),
        ("phase", Json::Str(m.phase.clone())),
        ("hand", Json::Arr(hand_json)),
        ("topPile", Json::Num(m.top_pile as f64)),
        ("stockLeft", Json::Num(m.stock_left as f64)),
        ("chosenLabel", Json::Str(m.chosen_label.clone())),
        ("bestLabel", Json::Str(m.best_label.clone())),
        ("chosenWinPct", Json::Num(m.chosen_win_pct)),
        ("bestWinPct", Json::Num(m.best_win_pct)),
        ("winLossPct", Json::Num(m.win_loss_pct)),
        ("chosenEvPts", Json::Num(m.chosen_ev_pts)),
        ("bestEvPts", Json::Num(m.best_ev_pts)),
        ("ptsLoss", Json::Num(m.pts_loss)),
        ("severity", Json::Str(m.severity.clone())),
        ("category", Json::Str(m.category.clone())),
        ("title", Json::Str(m.title.clone())),
        ("explanation", Json::Str(m.explanation.clone())),
        ("oppEstDw", Json::Num(m.opp_est_dw)),
        ("undercutRiskPct", uc_json),
        ("alternatives", Json::Arr(alts)),
    ])
}

pub fn report_to_json(r: &HandReport) -> Json {
    let moves_json: Vec<Json> = r.moves.iter().map(move_review_to_json).collect();

    Json::obj(vec![
        ("accuracyPct", Json::Num(r.accuracy_pct)),
        ("totalWinLossPct", Json::Num(r.total_win_loss_pct)),
        ("totalPtsLoss", Json::Num(r.total_pts_loss)),
        ("decisionsAnalyzed", Json::Num(r.decisions_analyzed as f64)),
        ("blunders", Json::Num(r.blunders as f64)),
        ("mistakes", Json::Num(r.mistakes as f64)),
        ("inaccuracies", Json::Num(r.inaccuracies as f64)),
        ("optimalMoves", Json::Num(r.optimal_moves as f64)),
        ("topLeak", Json::Str(r.top_leak.clone())),
        ("headline", Json::Str(r.headline.clone())),
        ("elapsedMs", Json::Num(r.elapsed_ms as f64)),
        ("moves", Json::Arr(moves_json)),
    ])
}

pub fn search_result_to_move_json(res: &SearchResult, cores: usize, is_wasm: bool) -> Json {
    let top = res.candidates.first();
    let win_pct = top.map(|c| (c.win_prob * 1000.0).round() / 10.0).unwrap_or(50.0);
    let ev_pts = top.map(|c| (c.expected_pts * 10.0).round() / 10.0).unwrap_or(0.0);

    let engine_label = if is_wasm {
        if res.neural_active {
            "Apex Tier-4.5 Endgame CFR+ + Two-Tower (WASM SIMD128)"
        } else {
            "Apex House (WASM)"
        }
    } else if res.neural_active {
        "Apex Tier-4.5 Endgame CFR+ + Two-Tower Grandmaster"
    } else {
        "Apex House Grandmaster"
    };

    Json::obj(vec![
        ("action", action_to_json(res.best_action)),
        (
            "meta",
            Json::obj(vec![
                ("engine", Json::Str(engine_label.to_string())),
                ("worlds", Json::Num(res.total_worlds as f64)),
                ("elapsedMs", Json::Num(res.elapsed_ms as f64)),
                ("winProb", Json::Num(win_pct)),
                ("expectedPts", Json::Num(ev_pts)),
                ("oppEstDw", Json::Num((res.opp_est_dw * 10.0).round() / 10.0)),
                (
                    "oppKnockThreat",
                    Json::Num((res.opp_knock_threat * 1000.0).round() / 10.0),
                ),
                ("neuralActive", Json::Bool(res.neural_active)),
                ("endgameActive", Json::Bool(res.endgame_active)),
                ("cfrEntropy", Json::Num((res.cfr_entropy * 100.0).round() / 100.0)),
                ("cores", Json::Num(cores as f64)),
            ]),
        ),
    ])
}

pub fn handle_move_json(body: &str, seed: u64, cores: usize, is_wasm: bool) -> Result<String, String> {
    let j = Json::parse(body)?;
    let view_j = j.get("view").unwrap_or(&j);
    let view = parse_view(view_j)?;
    let profile = parse_profile(j.get("profile"));
    let mode = j.get("mode").and_then(|v| v.as_str()).unwrap_or("apex");

    if mode == "original" {
        #[cfg(not(target_arch = "wasm32"))]
        let t0 = std::time::Instant::now();
        let mut rng = Rng::from_seed(seed);
        let act = original_house_move(&view, &mut rng);
        #[cfg(not(target_arch = "wasm32"))]
        let elapsed_ms = t0.elapsed().as_millis() as f64;
        #[cfg(target_arch = "wasm32")]
        let elapsed_ms = 0.0;
        let resp = Json::obj(vec![
            ("action", action_to_json(act)),
            (
                "meta",
                Json::obj(vec![
                    ("engine", Json::Str("Original House (makeBot)".to_string())),
                    ("worlds", Json::Num(320.0)),
                    ("elapsedMs", Json::Num(elapsed_ms)),
                    ("cores", Json::Num(1.0)),
                ]),
            ),
        ]);
        return Ok(resp.stringify());
    }

    let cfg = if is_wasm {
        SearchConfig::wasm_live()
    } else {
        SearchConfig::grandmaster()
    };
    let res = search_best_move(&view, &profile, &cfg, seed);
    Ok(search_result_to_move_json(&res, cores, is_wasm).stringify())
}

pub fn parse_move_request(body: &str) -> Result<(PlayerView, MatchOpponentProfile, String), String> {
    let j = Json::parse(body)?;
    let view_j = j.get("view").unwrap_or(&j);
    let view = parse_view(view_j)?;
    let profile = parse_profile(j.get("profile"));
    let mode = j
        .get("mode")
        .and_then(|v| v.as_str())
        .unwrap_or("apex")
        .to_string();
    Ok((view, profile, mode))
}

pub fn handle_analyze_shard_json(body: &str, worlds: usize) -> Result<String, String> {
    let j = Json::parse(body)?;
    let decs_arr = j
        .get("decisions")
        .and_then(|v| v.as_arr())
        .ok_or("missing decisions array")?;
    let idxs_arr = j.get("indices").and_then(|v| v.as_arr());
    let profile = parse_profile(j.get("profile"));

    let mut items = Vec::with_capacity(decs_arr.len());
    for (pos, d) in decs_arr.iter().enumerate() {
        let orig_idx = idxs_arr
            .and_then(|a| a.get(pos))
            .and_then(|v| v.as_i64())
            .unwrap_or(pos as i64) as usize;
        let turn_num = d
            .get("turn")
            .and_then(|v| v.as_i64())
            .unwrap_or((orig_idx + 1) as i64) as usize;
        let view_j = d.get("view").ok_or("missing decision.view")?;
        let view = parse_view(view_j)?;
        let chosen_j = d.get("chosen").ok_or("missing decision.chosen")?;
        let chosen = parse_action(chosen_j)?;
        let manual_laid_dw = d
            .get("manualLaidDw")
            .and_then(|v| v.as_i64())
            .map(|x| x as u8);
        let manual_best_dw = d
            .get("manualBestDw")
            .and_then(|v| v.as_i64())
            .map(|x| x as u8);
        items.push((
            orig_idx,
            DecisionRecord {
                turn_num,
                view,
                chosen,
                manual_laid_dw,
                manual_best_dw,
            },
        ));
    }

    let (reviews, layout_reviews) = analyze_decision_shard(&items, &profile, worlds);
    let moves_json: Vec<Json> = reviews
        .iter()
        .map(|(orig_idx, m)| {
            Json::obj(vec![
                ("origIdx", Json::Num(*orig_idx as f64)),
                ("review", move_review_to_json(m)),
            ])
        })
        .collect();
    let layout_json: Vec<Json> = layout_reviews.iter().map(move_review_to_json).collect();
    Ok(Json::obj(vec![
        ("moves", Json::Arr(moves_json)),
        ("layoutMoves", Json::Arr(layout_json)),
    ])
    .stringify())
}

pub fn handle_merge_coach_reports_json(body: &str) -> Result<String, String> {
    let j = Json::parse(body)?;
    let moves_arr = j
        .get("moves")
        .and_then(|v| v.as_arr())
        .ok_or("missing moves array")?;

    let mut blunders = 0usize;
    let mut mistakes = 0usize;
    let mut inaccuracies = 0usize;
    let mut optimal_moves = 0usize;
    let mut total_win_loss_pct = 0.0f64;
    let mut total_pts_loss = 0.0f64;
    let mut cat_loss: std::collections::BTreeMap<String, f64> = std::collections::BTreeMap::new();

    for m in moves_arr {
        let wl = m.get("winLossPct").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let pl = m.get("ptsLoss").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let sev = m.get("severity").and_then(|v| v.as_str()).unwrap_or("best");
        let cat = m.get("category").and_then(|v| v.as_str()).unwrap_or("optimal");
        total_win_loss_pct += wl;
        total_pts_loss += pl;
        match sev {
            "blunder" => blunders += 1,
            "mistake" => mistakes += 1,
            "inaccuracy" => inaccuracies += 1,
            _ => optimal_moves += 1,
        }
        if matches!(sev, "blunder" | "mistake" | "inaccuracy") {
            *cat_loss.entry(cat.to_string()).or_insert(0.0) += pl.max(wl);
        }
    }

    let n = moves_arr.len().max(1) as f64;
    let avg_loss = total_win_loss_pct / n;
    let accuracy_pct =
        ((100.0 * (-0.115 * avg_loss).exp()).clamp(0.0, 100.0) * 10.0).round() / 10.0;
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

    Ok(Json::obj(vec![
        ("accuracyPct", Json::Num(accuracy_pct)),
        ("totalWinLossPct", Json::Num((total_win_loss_pct * 10.0).round() / 10.0)),
        ("totalPtsLoss", Json::Num((total_pts_loss * 10.0).round() / 10.0)),
        ("decisionsAnalyzed", Json::Num(moves_arr.len() as f64)),
        ("blunders", Json::Num(blunders as f64)),
        ("mistakes", Json::Num(mistakes as f64)),
        ("inaccuracies", Json::Num(inaccuracies as f64)),
        ("optimalMoves", Json::Num(optimal_moves as f64)),
        ("topLeak", Json::Str(top_leak)),
        ("headline", Json::Str(headline)),
        ("elapsedMs", Json::Num(0.0)),
        ("moves", Json::Arr(moves_arr.to_vec())),
    ])
    .stringify())
}

pub fn handle_analyze_hand_json(body: &str) -> Result<String, String> {
    let j = Json::parse(body)?;
    let decs_arr = j
        .get("decisions")
        .and_then(|v| v.as_arr())
        .ok_or("missing decisions array")?;
    let profile = parse_profile(j.get("profile"));

    let mut records = Vec::with_capacity(decs_arr.len());
    for (idx, d) in decs_arr.iter().enumerate() {
        let turn_num = d.get("turn").and_then(|v| v.as_i64()).unwrap_or((idx + 1) as i64) as usize;
        let view_j = d.get("view").ok_or("missing decision.view")?;
        let view = parse_view(view_j)?;
        let chosen_j = d.get("chosen").ok_or("missing decision.chosen")?;
        let chosen = parse_action(chosen_j)?;
        let manual_laid_dw = d
            .get("manualLaidDw")
            .and_then(|v| v.as_i64())
            .map(|x| x as u8);
        let manual_best_dw = d
            .get("manualBestDw")
            .and_then(|v| v.as_i64())
            .map(|x| x as u8);
        records.push(DecisionRecord {
            turn_num,
            view,
            chosen,
            manual_laid_dw,
            manual_best_dw,
        });
    }

    let report = analyze_hand(&records, &profile);
    Ok(report_to_json(&report).stringify())
}
