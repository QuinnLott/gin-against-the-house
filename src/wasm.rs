//! Zero-dependency WebAssembly C-ABI bindings for client-side Tier 3 execution
//! inside a browser Web Worker (GitHub Pages static hosting).

use std::alloc::{alloc, dealloc, Layout};
use std::slice;
use std::sync::{Arc, Mutex};

use crate::api::{handle_analyze_hand_json, handle_move_json};
use crate::belief_net::set_global_belief_ensemble;
use crate::json::Json;
use crate::nn::Mlp;
use crate::seq_belief::{set_global_seq_belief_net, SeqBeliefNet};
use crate::two_tower_value::{set_global_two_tower_net, TwoTowerValueNet};
use crate::value_net::set_global_value_ensemble;

static STAGED_BELIEF: Mutex<Vec<Arc<Mlp>>> = Mutex::new(Vec::new());
static STAGED_SEQ_BELIEF: Mutex<Option<Arc<SeqBeliefNet>>> = Mutex::new(None);
static STAGED_VALUE: Mutex<Vec<Arc<Mlp>>> = Mutex::new(Vec::new());
static STAGED_TWO_TOWER: Mutex<Option<Arc<TwoTowerValueNet>>> = Mutex::new(None);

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
