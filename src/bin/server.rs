//! Zero-dependency multi-threaded HTTP/1.1 localhost web server for Gin Against the House.
//! Serves public/ static assets + /api/move (18-core Apex Grandmaster) + /api/analyze-hand (Post-Hand Mistake Coach).

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use std::sync::Arc;
use gin_house::belief::MatchOpponentProfile;
use gin_house::belief_net::{get_global_belief_ensemble, set_global_belief_ensemble};
use gin_house::cards::{hand_to_mask, Rng};
use gin_house::coach::{analyze_hand, DecisionRecord, HandReport};
use gin_house::game::{Action, LogEntry, LogKind, Phase, PlayerView};
use gin_house::json::Json;
use gin_house::legacy_bot::original_house_move;
use gin_house::nn::Mlp;
use gin_house::search::{search_best_move, SearchConfig};
use gin_house::seq_belief::{get_global_seq_belief_net, load_global_seq_belief_net};
use gin_house::two_tower_value::{get_global_two_tower_net, load_global_two_tower_net};
use gin_house::value_net::{get_global_value_ensemble, set_global_value_ensemble};

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

fn make_seed() -> u64 {
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x12345678);
    let c = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    t ^ c.wrapping_mul(0x9e3779b97f4a7c15)
}

fn parse_action(j: &Json) -> Result<Action, String> {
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

fn action_to_json(a: Action) -> Json {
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

fn parse_view(j: &Json) -> Result<PlayerView, String> {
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

fn parse_profile(j: Option<&Json>) -> MatchOpponentProfile {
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

fn report_to_json(r: &HandReport) -> Json {
    let moves_json: Vec<Json> = r
        .moves
        .iter()
        .map(|m| {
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
        })
        .collect();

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

fn handle_api_move(body: &str) -> Result<String, String> {
    let j = Json::parse(body)?;
    let view_j = j.get("view").unwrap_or(&j);
    let view = parse_view(view_j)?;
    let profile = parse_profile(j.get("profile"));
    let mode = j.get("mode").and_then(|v| v.as_str()).unwrap_or("apex");
    let cores = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);

    if mode == "original" {
        let t0 = std::time::Instant::now();
        let mut rng = Rng::from_seed(make_seed());
        let act = original_house_move(&view, &mut rng);
        let resp = Json::obj(vec![
            ("action", action_to_json(act)),
            (
                "meta",
                Json::obj(vec![
                    ("engine", Json::Str("Original House (makeBot)".to_string())),
                    ("worlds", Json::Num(320.0)),
                    ("elapsedMs", Json::Num(t0.elapsed().as_millis() as f64)),
                    ("cores", Json::Num(1.0)),
                ]),
            ),
        ]);
        return Ok(resp.stringify());
    }

    let cfg = SearchConfig::grandmaster();
    let res = search_best_move(&view, &profile, &cfg, make_seed());
    let top = res.candidates.first();
    let win_pct = top.map(|c| (c.win_prob * 1000.0).round() / 10.0).unwrap_or(50.0);
    let ev_pts = top.map(|c| (c.expected_pts * 10.0).round() / 10.0).unwrap_or(0.0);

    let engine_label = if res.neural_active {
        "Apex Tier-4 Causal SeqBelief + Two-Tower Grandmaster"
    } else {
        "Apex House Grandmaster"
    };
    let resp = Json::obj(vec![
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
    ]);
    Ok(resp.stringify())
}

fn handle_api_analyze_hand(body: &str) -> Result<String, String> {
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

fn send_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8], cache: &str) {
    let header = format!(
        "HTTP/1.1 {}\r\n\
         Content-Type: {}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type\r\n\
         Connection: close\r\n\r\n",
        status,
        content_type,
        body.len(),
        cache
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn mime_for(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "svg" => "image/svg+xml",
        "js" => "application/javascript; charset=utf-8",
        "wasm" => "application/wasm",
        "bin" => "application/octet-stream",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "png" => "image/png",
        "ico" => "image/x-icon",
        _ => "application/octet-stream",
    }
}

fn handle_client(mut stream: TcpStream, public_dir: &Path) {
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0];
    let raw_path = parts[1].split('?').next().unwrap_or("/");

    let mut headers: BTreeMap<String, String> = BTreeMap::new();
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    if method == "OPTIONS" {
        send_response(&mut stream, "204 No Content", "text/plain", b"", "no-cache");
        return;
    }

    let content_len: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
        .min(8 * 1024 * 1024);

    let mut body = vec![0u8; content_len];
    if content_len > 0 && reader.read_exact(&mut body).is_err() {
        send_response(
            &mut stream,
            "400 Bad Request",
            "application/json",
            br#"{"error":"truncated request body"}"#,
            "no-cache",
        );
        return;
    }
    let body_str = String::from_utf8_lossy(&body);

    match (method, raw_path) {
        ("GET", "/api/health") => {
            let cores = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
            let seq_b = get_global_seq_belief_net();
            let b_nets = get_global_belief_ensemble();
            let tt_v = get_global_two_tower_net();
            let v_nets = get_global_value_ensemble();
            let has_belief = seq_b.is_some() || !b_nets.is_empty();
            let has_value = tt_v.is_some() || !v_nets.is_empty();
            let b_params: usize = if let Some(ref sb) = seq_b {
                sb.param_count()
            } else {
                b_nets.iter().map(|m| m.param_count()).sum()
            };
            let v_params: usize = if let Some(ref tt) = tt_v {
                tt.param_count()
            } else {
                v_nets.iter().map(|m| m.param_count()).sum()
            };
            let b_count = if seq_b.is_some() { 1 } else { b_nets.len() };
            let v_count = if tt_v.is_some() { 1 } else { v_nets.len() };
            let engine_name = if seq_b.is_some() && tt_v.is_some() {
                "Apex Tier-4 Causal SeqBelief + Two-Tower Grandmaster"
            } else if seq_b.is_some() && has_value {
                "Apex Tier-4 Causal Belief + ReBeL Grandmaster"
            } else if has_belief && has_value {
                if b_nets.len() > 1 || v_nets.len() > 1 {
                    "Apex Tier-3 ReBeL + CFR+ Cross-Machine Ensemble"
                } else {
                    "Apex Tier-3 ReBeL + CFR+"
                }
            } else {
                "Apex House Grandmaster"
            };
            let resp = Json::obj(vec![
                ("ok", Json::Bool(true)),
                ("engine", Json::Str(engine_name.to_string())),
                ("neuralBelief", Json::Bool(has_belief)),
                ("neuralValue", Json::Bool(has_value)),
                ("beliefModels", Json::Num(b_count as f64)),
                ("valueModels", Json::Num(v_count as f64)),
                ("totalParams", Json::Num((b_params + v_params) as f64)),
                ("cores", Json::Num(cores as f64)),
                ("version", Json::Str("4.0.0".to_string())),
            ])
            .stringify();
            send_response(&mut stream, "200 OK", "application/json", resp.as_bytes(), "no-cache");
        }
        ("POST", "/api/move") => match handle_api_move(&body_str) {
            Ok(resp) => send_response(&mut stream, "200 OK", "application/json", resp.as_bytes(), "no-cache"),
            Err(e) => {
                let err = Json::obj(vec![("error", Json::Str(e))]).stringify();
                send_response(&mut stream, "400 Bad Request", "application/json", err.as_bytes(), "no-cache");
            }
        },
        ("POST", "/api/analyze-hand") => match handle_api_analyze_hand(&body_str) {
            Ok(resp) => send_response(&mut stream, "200 OK", "application/json", resp.as_bytes(), "no-cache"),
            Err(e) => {
                let err = Json::obj(vec![("error", Json::Str(e))]).stringify();
                send_response(&mut stream, "400 Bad Request", "application/json", err.as_bytes(), "no-cache");
            }
        },
        ("GET", path) => {
            let rel = if path == "/" { "index.html" } else { path.trim_start_matches('/') };
            // Strict path traversal guard
            if rel.contains("..") || rel.contains('\\') {
                send_response(&mut stream, "403 Forbidden", "text/plain", b"Forbidden", "no-cache");
                return;
            }
            let full = public_dir.join(rel);
            match fs::read(&full) {
                Ok(bytes) => {
                    let cache = if rel.starts_with("cards/") {
                        "public, max-age=86400"
                    } else {
                        "no-cache"
                    };
                    send_response(&mut stream, "200 OK", mime_for(&full), &bytes, cache);
                }
                Err(_) => {
                    send_response(&mut stream, "404 Not Found", "text/plain", b"Not Found", "no-cache");
                }
            }
        }
        _ => {
            send_response(
                &mut stream,
                "405 Method Not Allowed",
                "text/plain",
                b"Method Not Allowed",
                "no-cache",
            );
        }
    }
}

fn find_public_dir() -> PathBuf {
    if Path::new("public/index.html").exists() {
        return PathBuf::from("public");
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            for ancestor in [dir, dir.parent().unwrap_or(dir), dir.parent().and_then(|p| p.parent()).unwrap_or(dir)] {
                let cand = ancestor.join("public");
                if cand.join("index.html").exists() {
                    return cand;
                }
            }
        }
    }
    PathBuf::from("public")
}

fn has_any_model(dir: &Path) -> bool {
    dir.join("seq_belief_tier4.bin").exists()
        || dir.join("two_tower_val_tier4.bin").exists()
        || dir.join("belief_apex.bin").exists()
}

fn find_models_dir() -> PathBuf {
    if has_any_model(Path::new("models")) {
        return PathBuf::from("models");
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            for ancestor in [dir, dir.parent().unwrap_or(dir), dir.parent().and_then(|p| p.parent()).unwrap_or(dir)] {
                let cand = ancestor.join("models");
                if has_any_model(&cand) {
                    return cand;
                }
            }
        }
    }
    PathBuf::from("models")
}

fn load_model_ensemble(models_dir: &Path, names: &[&str]) -> Vec<Arc<Mlp>> {
    let mut nets = Vec::new();
    for name in names {
        let p = models_dir.join(name);
        if p.exists() {
            match Mlp::load(&p) {
                Ok(m) => nets.push(Arc::new(m)),
                Err(e) => eprintln!("Warning: failed to load {}: {}", p.display(), e),
            }
        }
    }
    nets
}

fn main() {
    let mut port: u16 = env::var("PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8787);
    let args: Vec<String> = env::args().collect();
    for i in 0..args.len() {
        if args[i] == "--port" && i + 1 < args.len() {
            if let Ok(p) = args[i + 1].parse() {
                port = p;
            }
        }
    }

    // Auto-load Tier 4 SeqBeliefNet (if present) or fallback to Tier 3 BeliefNet ensemble
    let models_dir = find_models_dir();
    let seq_b_path = models_dir.join("seq_belief_tier4.bin");
    let belief_status = if seq_b_path.exists() {
        match load_global_seq_belief_net(&seq_b_path) {
            Ok(sb) => format!(
                "SeqBeliefNet Tier 4 LOADED ({} params, 96-meld={})",
                sb.param_count(),
                sb.meld_factors.trained
            ),
            Err(e) => {
                eprintln!("Warning: failed to load {}: {}", seq_b_path.display(), e);
                "failed".to_string()
            }
        }
    } else {
        let belief_nets = load_model_ensemble(
            &models_dir,
            &["belief_apex.bin", "belief_ensemble_2.bin", "belief_ensemble_3.bin"],
        );
        if !belief_nets.is_empty() {
            let params: usize = belief_nets.iter().map(|m| m.param_count()).sum();
            let cnt = belief_nets.len();
            set_global_belief_ensemble(belief_nets);
            format!("LOADED ({} model{}, {} params)", cnt, if cnt > 1 { "s" } else { "" }, params)
        } else {
            "analytical fallback (no models/belief_apex.bin)".to_string()
        }
    };
    let tt_v_path = models_dir.join("two_tower_val_tier4.bin");
    let value_status = if tt_v_path.exists() {
        match load_global_two_tower_net(&tt_v_path) {
            Ok(tt) => format!("TwoTowerValueNet Tier 4 LOADED ({} params)", tt.param_count()),
            Err(e) => {
                eprintln!("Warning: failed to load {}: {}", tt_v_path.display(), e);
                "failed".to_string()
            }
        }
    } else {
        let value_nets = load_model_ensemble(
            &models_dir,
            &["value_apex.bin", "value_ensemble_2.bin", "value_ensemble_3.bin"],
        );
        if !value_nets.is_empty() {
            let params: usize = value_nets.iter().map(|m| m.param_count()).sum();
            let cnt = value_nets.len();
            set_global_value_ensemble(value_nets);
            format!("LOADED ({} model{}, {} params)", cnt, if cnt > 1 { "s" } else { "" }, params)
        } else {
            "rollout-only fallback (no models/two_tower_val_tier4.bin or value_apex.bin)".to_string()
        }
    };

    let public_dir = find_public_dir();
    let cores = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let addr = format!("127.0.0.1:{}", port);
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| {
        eprintln!("Failed to bind {}: {}", addr, e);
        std::process::exit(1);
    });

    println!("=========================================================");
    println!("  Gin Against the House — Tier 4 Neural ReBeL Edition");
    println!("  Localhost URL:  http://localhost:{}", port);
    println!("  Engine Cores:   {} CPU threads", cores);
    println!("  BeliefNet:      {}", belief_status);
    println!("  ValueNet:       {}", value_status);
    println!("  Serving From:   {}", public_dir.display());
    println!("=========================================================");

    for stream in listener.incoming().flatten() {
        let pdir = public_dir.clone();
        thread::spawn(move || {
            handle_client(stream, &pdir);
        });
    }
}
