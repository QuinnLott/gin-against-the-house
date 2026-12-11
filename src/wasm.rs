//! Zero-dependency WebAssembly C-ABI bindings for client-side Tier 3 execution
//! inside a browser Web Worker (GitHub Pages static hosting).

use std::alloc::{alloc, dealloc, Layout};
use std::slice;
use std::sync::{Arc, Mutex};

use crate::api::{
    action_to_json, handle_analyze_hand_json, handle_analyze_shard_json,
    handle_merge_coach_reports_json, handle_move_json, parse_move_request,
    search_result_to_move_json,
};
use crate::belief_net::set_global_belief_ensemble;
use crate::cards::Rng;
use crate::json::Json;
use crate::legacy_bot::original_house_move;
use crate::nn::Mlp;
use crate::search::{
    prepare_distributed_search, BatchAccum, DistributedPrepareOutcome, PreparedSearchSession,
    SearchConfig,
};
use crate::seq_belief::{set_global_seq_belief_net, SeqBeliefNet};
use crate::two_tower_value::{set_global_two_tower_net, TwoTowerValueNet};
use crate::value_net::set_global_value_ensemble;

struct CachedPoolSession {
    req_hash: u64,
    seed: u64,
    num_workers: usize,
    session: Box<PreparedSearchSession>,
}

static STAGED_BELIEF: Mutex<Vec<Arc<Mlp>>> = Mutex::new(Vec::new());
static STAGED_SEQ_BELIEF: Mutex<Option<Arc<SeqBeliefNet>>> = Mutex::new(None);
static STAGED_VALUE: Mutex<Vec<Arc<Mlp>>> = Mutex::new(Vec::new());
static STAGED_TWO_TOWER: Mutex<Option<Arc<TwoTowerValueNet>>> = Mutex::new(None);
static CACHED_POOL_SESSION: Mutex<Option<CachedPoolSession>> = Mutex::new(None);

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Allocate `len` bytes in WASM linear memory so JS can write request/model bytes into it.
#[no_mangle]
pub extern "C" fn wasm_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return std::ptr::null_mut();
    }
    let layout = match Layout::from_size_align(len, 8) {
        Ok(l) => l,
        Err(_) => return std::ptr::null_mut(),
    };
    unsafe { alloc(layout) }
}

/// Free a buffer previously allocated with `wasm_alloc` or returned by `wasm_move` / `wasm_analyze_hand`.
#[no_mangle]
pub extern "C" fn wasm_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(len, 8) {
        unsafe { dealloc(ptr, layout) };
    }
}

fn pack_response_bytes(bytes: &[u8]) -> u64 {
    let len = bytes.len();
    let ptr = wasm_alloc(len);
    if ptr.is_null() {
        return 0;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, len);
    }
    ((ptr as u32 as u64) << 32) | (len as u32 as u64)
}

fn error_json(msg: &str) -> String {
    Json::obj(vec![("error", Json::Str(msg.to_string()))]).stringify()
}

/// Load one BeliefNet binary blob into the staging ensemble. Returns parameter count or -1 on error.
#[no_mangle]
pub extern "C" fn wasm_add_belief_model(ptr: *const u8, len: usize) -> i32 {
    if ptr.is_null() || len == 0 {
        return -1;
    }
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };
    match Mlp::from_bytes(bytes) {
        Ok(mlp) => {
            let params = mlp.param_count() as i32;
            if let Ok(mut guard) = STAGED_BELIEF.lock() {
                guard.push(Arc::new(mlp));
            }
            params
        }
        Err(_) => -1,
    }
}

/// Load one ApexValueNet binary blob into the staging ensemble. Returns parameter count or -1 on error.
#[no_mangle]
pub extern "C" fn wasm_add_value_model(ptr: *const u8, len: usize) -> i32 {
    if ptr.is_null() || len == 0 {
        return -1;
    }
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };
    match Mlp::from_bytes(bytes) {
        Ok(mlp) => {
            let params = mlp.param_count() as i32;
            if let Ok(mut guard) = STAGED_VALUE.lock() {
                guard.push(Arc::new(mlp));
            }
            params
        }
        Err(_) => -1,
    }
}

/// Load one Phase 4B `SeqBeliefNet` (`GINSB001`) binary blob. Returns parameter count or -1 on error.
#[no_mangle]
pub extern "C" fn wasm_set_seq_belief_model(ptr: *const u8, len: usize) -> i32 {
    if ptr.is_null() || len == 0 {
        return -1;
    }
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };
    match SeqBeliefNet::from_bytes(bytes) {
        Ok(net) => {
            let params = net.param_count() as i32;
            if let Ok(mut guard) = STAGED_SEQ_BELIEF.lock() {
                *guard = Some(Arc::new(net));
            }
            params
        }
        Err(_) => -1,
    }
}

/// Load one Phase 4C `TwoTowerValueNet` (`GINTW001`) binary blob. Returns parameter count or -1 on error.
#[no_mangle]
pub extern "C" fn wasm_set_two_tower_model(ptr: *const u8, len: usize) -> i32 {
    if ptr.is_null() || len == 0 {
        return -1;
    }
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };
    match TwoTowerValueNet::from_bytes(bytes) {
        Ok(net) => {
            let params = net.param_count() as i32;
            if let Ok(mut guard) = STAGED_TWO_TOWER.lock() {
                *guard = Some(Arc::new(net));
            }
            params
        }
        Err(_) => -1,
    }
}

/// Commit all staged belief + value models into the active global Tier 4 engine.
/// Returns total active parameter count.
#[no_mangle]
pub extern "C" fn wasm_commit_models() -> i32 {
    let sb = STAGED_SEQ_BELIEF
        .lock()
        .ok()
        .and_then(|mut g| g.take());
    let b = STAGED_BELIEF
        .lock()
        .map(|mut g| std::mem::take(&mut *g))
        .unwrap_or_default();
    let tt = STAGED_TWO_TOWER
        .lock()
        .ok()
        .and_then(|mut g| g.take());
    let v = STAGED_VALUE
        .lock()
        .map(|mut g| std::mem::take(&mut *g))
        .unwrap_or_default();
    let b_params: usize = if let Some(ref sbn) = sb {
        sbn.param_count()
    } else {
        b.iter().map(|m| m.param_count()).sum()
    };
    let v_params: usize = if let Some(ref ttn) = tt {
        ttn.param_count()
    } else {
        v.iter().map(|m| m.param_count()).sum()
    };
    let total: usize = b_params + v_params;
    if let Some(sbn) = sb {
        set_global_seq_belief_net(Some(sbn));
    } else if !b.is_empty() {
        set_global_belief_ensemble(b);
    }
    if let Some(ttn) = tt {
        set_global_two_tower_net(Some(ttn));
    } else if !v.is_empty() {
        set_global_value_ensemble(v);
    }
    total as i32
}

/// Compute the House's best move for a JSON request body matching `/api/move`.
/// Returns packed `(ptr << 32) | len`; caller must call `wasm_free(ptr, len)`.
#[no_mangle]
pub extern "C" fn wasm_move(ptr: *const u8, len: usize, seed_lo: u32, seed_hi: u32) -> u64 {
    if ptr.is_null() || len == 0 {
        return pack_response_bytes(error_json("empty request").as_bytes());
    }
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };
    let body = match std::str::from_utf8(bytes) {
        Ok(s) => s,
        Err(_) => return pack_response_bytes(error_json("invalid utf8").as_bytes()),
    };
    let seed = ((seed_hi as u64) << 32) | (seed_lo as u64);
    let out = match handle_move_json(body, seed, 1, true) {
        Ok(s) => s,
        Err(e) => error_json(&e),
    };
    pack_response_bytes(out.as_bytes())
}

/// Run the Post-Hand Mistake Coach on a JSON request body matching `/api/analyze-hand`.
/// Returns packed `(ptr << 32) | len`; caller must call `wasm_free(ptr, len)`.
#[no_mangle]
pub extern "C" fn wasm_analyze_hand(ptr: *const u8, len: usize) -> u64 {
    if ptr.is_null() || len == 0 {
        return pack_response_bytes(error_json("empty request").as_bytes());
    }
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };
    let body = match std::str::from_utf8(bytes) {
        Ok(s) => s,
        Err(_) => return pack_response_bytes(error_json("invalid utf8").as_bytes()),
    };
    let out = match handle_analyze_hand_json(body) {
        Ok(s) => s,
        Err(e) => error_json(&e),
    };
    pack_response_bytes(out.as_bytes())
}

/// Prepare a move for multi-worker browser execution on coordinator worker 0.
/// Returns `{ "done": true, "response": ... }` on instant shortcuts / Endgame CFR+,
/// or `{ "done": false, "needsStage1": ..., "stage1Worlds": ..., ... }` while caching the session.
#[no_mangle]
pub extern "C" fn wasm_pool_prepare(
    ptr: *const u8,
    len: usize,
    seed_lo: u32,
    seed_hi: u32,
    num_workers: u32,
) -> u64 {
    if ptr.is_null() || len == 0 {
        return pack_response_bytes(error_json("empty request").as_bytes());
    }
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };
    let body = match std::str::from_utf8(bytes) {
        Ok(s) => s,
        Err(_) => return pack_response_bytes(error_json("invalid utf8").as_bytes()),
    };
    let seed = ((seed_hi as u64) << 32) | (seed_lo as u64);
    let workers = (num_workers as usize).clamp(1, 8);
    let (view, profile, mode) = match parse_move_request(body) {
        Ok(x) => x,
        Err(e) => return pack_response_bytes(error_json(&e).as_bytes()),
    };

    if mode == "original" {
        let mut rng = Rng::from_seed(seed);
        let act = original_house_move(&view, &mut rng);
        let resp = Json::obj(vec![
            ("action", action_to_json(act)),
            (
                "meta",
                Json::obj(vec![
                    ("engine", Json::Str("Original House (makeBot)".to_string())),
                    ("worlds", Json::Num(320.0)),
                    ("elapsedMs", Json::Num(0.0)),
                    ("cores", Json::Num(1.0)),
                ]),
            ),
        ]);
        let out = Json::obj(vec![("done", Json::Bool(true)), ("response", resp)]).stringify();
        return pack_response_bytes(out.as_bytes());
    }

    let cfg = SearchConfig::wasm_live_pool(workers);
    match prepare_distributed_search(view, profile, cfg, seed) {
        DistributedPrepareOutcome::Immediate(res) => {
            let resp = search_result_to_move_json(&res, workers, true);
            let out = Json::obj(vec![("done", Json::Bool(true)), ("response", resp)]).stringify();
            pack_response_bytes(out.as_bytes())
        }
        DistributedPrepareOutcome::Session(sess) => {
            let needs_s1 = sess.needs_stage1();
            let c = sess.config().clone();
            let req_hash = fnv1a_64(bytes);
            if let Ok(mut guard) = CACHED_POOL_SESSION.lock() {
                *guard = Some(CachedPoolSession {
                    req_hash,
                    seed,
                    num_workers: workers,
                    session: sess,
                });
            }
            let out = Json::obj(vec![
                ("done", Json::Bool(false)),
                ("needsStage1", Json::Bool(needs_s1)),
                ("stage1Worlds", Json::Num(c.stage1_worlds as f64)),
                ("stage2Worlds", Json::Num(c.stage2_worlds as f64)),
                ("extraBatchWorlds", Json::Num(c.extra_batch_worlds as f64)),
                ("maxExtraBatches", Json::Num(c.max_extra_batches as f64)),
            ])
            .stringify();
            pack_response_bytes(out.as_bytes())
        }
    }
}

/// Evaluate one disjoint world chunk on any pool worker, reusing its cached `PreparedSearchSession`.
/// Returns packed raw binary `BatchAccum` bytes (`GBA1...`), or 0 on error.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn wasm_pool_eval_chunk(
    req_ptr: *const u8,
    req_len: usize,
    seed_lo: u32,
    seed_hi: u32,
    num_workers: u32,
    plan_idx_ptr: *const u32,
    plan_idx_len: usize,
    count: u32,
    start_w_idx: u32,
    chunk_seed_lo: u32,
    chunk_seed_hi: u32,
) -> u64 {
    if req_ptr.is_null() || req_len == 0 {
        return 0;
    }
    let bytes = unsafe { slice::from_raw_parts(req_ptr, req_len) };
    let req_hash = fnv1a_64(bytes);
    let seed = ((seed_hi as u64) << 32) | (seed_lo as u64);
    let chunk_seed = ((chunk_seed_hi as u64) << 32) | (chunk_seed_lo as u64);
    let workers = (num_workers as usize).clamp(1, 8);

    let plan_indices: Option<Vec<usize>> = if !plan_idx_ptr.is_null() && plan_idx_len > 0 {
        let raw = unsafe { slice::from_raw_parts(plan_idx_ptr, plan_idx_len) };
        Some(raw.iter().map(|&x| x as usize).collect())
    } else {
        None
    };

    let mut guard = match CACHED_POOL_SESSION.lock() {
        Ok(g) => g,
        Err(_) => return 0,
    };
    let hit = guard
        .as_ref()
        .is_some_and(|c| c.req_hash == req_hash && c.seed == seed && c.num_workers == workers);
    if !hit {
        let body = match std::str::from_utf8(bytes) {
            Ok(s) => s,
            Err(_) => return 0,
        };
        let (view, profile, _mode) = match parse_move_request(body) {
            Ok(x) => x,
            Err(_) => return 0,
        };
        let cfg = SearchConfig::wasm_live_pool(workers);
        match prepare_distributed_search(view, profile, cfg, seed) {
            DistributedPrepareOutcome::Session(sess) => {
                *guard = Some(CachedPoolSession {
                    req_hash,
                    seed,
                    num_workers: workers,
                    session: sess,
                });
            }
            DistributedPrepareOutcome::Immediate(_) => return 0,
        }
    }

    let sess = match guard.as_ref() {
        Some(c) => &c.session,
        None => return 0,
    };
    let acc = match sess.eval_chunk(
        plan_indices.as_deref(),
        count as usize,
        start_w_idx as usize,
        chunk_seed,
    ) {
        Ok(a) => a,
        Err(_) => return 0,
    };
    pack_response_bytes(&acc.to_bytes())
}

/// Merge length-prefixed Stage 1 `BatchAccum` blobs from all workers and select Stage 2 plan indices.
#[no_mangle]
pub extern "C" fn wasm_pool_select_stage1(blobs_ptr: *const u8, blobs_len: usize) -> u64 {
    if blobs_ptr.is_null() || blobs_len == 0 {
        return pack_response_bytes(error_json("empty stage1 blobs").as_bytes());
    }
    let blob = unsafe { slice::from_raw_parts(blobs_ptr, blobs_len) };
    let merged = match BatchAccum::merge_length_prefixed(blob) {
        Ok(m) => m,
        Err(e) => return pack_response_bytes(error_json(&e).as_bytes()),
    };
    let mut guard = match CACHED_POOL_SESSION.lock() {
        Ok(g) => g,
        Err(_) => return pack_response_bytes(error_json("session lock error").as_bytes()),
    };
    let cached = match guard.as_mut() {
        Some(c) => c,
        None => return pack_response_bytes(error_json("no prepared session").as_bytes()),
    };
    let keep = match cached.session.select_stage1(&merged) {
        Ok(k) => k,
        Err(e) => return pack_response_bytes(error_json(&e).as_bytes()),
    };
    let arr: Vec<Json> = keep.into_iter().map(|i| Json::Num(i as f64)).collect();
    let out = Json::obj(vec![("keepIndices", Json::Arr(arr))]).stringify();
    pack_response_bytes(out.as_bytes())
}

/// Merge length-prefixed Stage 2 / Extra `BatchAccum` blobs and return `{ "ambiguous", "totalWorlds" }`.
#[no_mangle]
pub extern "C" fn wasm_pool_merge_stage2(
    blobs_ptr: *const u8,
    blobs_len: usize,
    is_initial: u32,
) -> u64 {
    if blobs_ptr.is_null() || blobs_len == 0 {
        return pack_response_bytes(error_json("empty stage2 blobs").as_bytes());
    }
    let blob = unsafe { slice::from_raw_parts(blobs_ptr, blobs_len) };
    let merged = match BatchAccum::merge_length_prefixed(blob) {
        Ok(m) => m,
        Err(e) => return pack_response_bytes(error_json(&e).as_bytes()),
    };
    let mut guard = match CACHED_POOL_SESSION.lock() {
        Ok(g) => g,
        Err(_) => return pack_response_bytes(error_json("session lock error").as_bytes()),
    };
    let cached = match guard.as_mut() {
        Some(c) => c,
        None => return pack_response_bytes(error_json("no prepared session").as_bytes()),
    };
    let (ambiguous, total_worlds) = match cached.session.merge_stage2(merged, is_initial != 0) {
        Ok(x) => x,
        Err(e) => return pack_response_bytes(error_json(&e).as_bytes()),
    };
    let out = Json::obj(vec![
        ("ambiguous", Json::Bool(ambiguous)),
        ("totalWorlds", Json::Num(total_worlds as f64)),
    ])
    .stringify();
    pack_response_bytes(out.as_bytes())
}

/// Finalize the merged multi-worker session into the exact `/api/move` JSON response.
#[no_mangle]
pub extern "C" fn wasm_pool_finalize(cores: u32) -> u64 {
    let guard = match CACHED_POOL_SESSION.lock() {
        Ok(g) => g,
        Err(_) => return pack_response_bytes(error_json("session lock error").as_bytes()),
    };
    let cached = match guard.as_ref() {
        Some(c) => c,
        None => return pack_response_bytes(error_json("no prepared session").as_bytes()),
    };
    let res = match cached.session.finalize() {
        Ok(r) => r,
        Err(e) => return pack_response_bytes(error_json(&e).as_bytes()),
    };
    let out = search_result_to_move_json(&res, (cores as usize).max(1), true).stringify();
    pack_response_bytes(out.as_bytes())
}

/// Analyze a decision shard for parallel Web Worker Mistake Coach.
#[no_mangle]
pub extern "C" fn wasm_analyze_shard(ptr: *const u8, len: usize, worlds: u32) -> u64 {
    if ptr.is_null() || len == 0 {
        return pack_response_bytes(error_json("empty shard request").as_bytes());
    }
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };
    let body = match std::str::from_utf8(bytes) {
        Ok(s) => s,
        Err(_) => return pack_response_bytes(error_json("invalid utf8").as_bytes()),
    };
    let out = match handle_analyze_shard_json(body, worlds as usize) {
        Ok(s) => s,
        Err(e) => error_json(&e),
    };
    pack_response_bytes(out.as_bytes())
}

/// Merge ordered `MoveReview` JSON objects from all Coach shards into a full `HandReport`.
#[no_mangle]
pub extern "C" fn wasm_merge_coach_reports(ptr: *const u8, len: usize) -> u64 {
    if ptr.is_null() || len == 0 {
        return pack_response_bytes(error_json("empty merge request").as_bytes());
    }
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };
    let body = match std::str::from_utf8(bytes) {
        Ok(s) => s,
        Err(_) => return pack_response_bytes(error_json("invalid utf8").as_bytes()),
    };
    let out = match handle_merge_coach_reports_json(body) {
        Ok(s) => s,
        Err(e) => error_json(&e),
    };
    pack_response_bytes(out.as_bytes())
}
