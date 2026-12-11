// Client-side Web Worker hosting the Tier 4.5 Endgame CFR+ + SeqBeliefNet + TwoTowerValueNet
// engine compiled to zero-dependency Rust WebAssembly (SIMD128 Int8 dot-product acceleration).
// Supports both standalone single-worker mode (`init`) and parallel pool-worker mode (`init_module`).

const MODEL_MANIFEST = [
  { kind: 'seq_belief', url: './models/seq_belief_tier4.bin' },
  { kind: 'two_tower',  url: './models/two_tower_val_tier4.bin' }
];

const encoder = new TextEncoder();
const decoder = new TextDecoder();

let wasm = null;
let ready = false;
let initStarted = false;

function readBytesAndFree(packed) {
  const big = BigInt(packed);
  if (big === 0n) return null;
  const ptr = Number(big >> 32n);
  const len = Number(big & 0xffffffffn);
  const out = new Uint8Array(len);
  out.set(new Uint8Array(wasm.memory.buffer, ptr, len));
  wasm.wasm_free(ptr, len);
  return out;
}

function readJsonAndFree(packed) {
  const bytes = readBytesAndFree(packed);
  if (!bytes) return { error: 'wasm allocation failed' };
  return JSON.parse(decoder.decode(bytes));
}

function callJsonExport(fn, payloadStr, extraArgs) {
  const bytes = encoder.encode(payloadStr);
  const ptr = wasm.wasm_alloc(bytes.length);
  if (!ptr) throw new Error('wasm_alloc failed');
  new Uint8Array(wasm.memory.buffer, ptr, bytes.length).set(bytes);
  let packed;
  try {
    packed = extraArgs ? fn(ptr, bytes.length, ...extraArgs) : fn(ptr, bytes.length);
  } finally {
    wasm.wasm_free(ptr, bytes.length);
  }
  return readJsonAndFree(packed);
}

function callBytesExportForJson(fn, arrayBuf, extraArgs) {
  const bytes = new Uint8Array(arrayBuf);
  const ptr = wasm.wasm_alloc(bytes.length);
  if (!ptr) throw new Error('wasm_alloc failed for binary payload');
  new Uint8Array(wasm.memory.buffer, ptr, bytes.length).set(bytes);
  let packed;
  try {
    packed = extraArgs ? fn(ptr, bytes.length, ...extraArgs) : fn(ptr, bytes.length);
  } finally {
    wasm.wasm_free(ptr, bytes.length);
  }
  return readJsonAndFree(packed);
}

function callEvalChunk(msg) {
  const reqBytes = encoder.encode(msg.reqStr);
  const reqPtr = wasm.wasm_alloc(reqBytes.length);
  if (!reqPtr) throw new Error('wasm_alloc failed for chunk request');
  new Uint8Array(wasm.memory.buffer, reqPtr, reqBytes.length).set(reqBytes);

  let idxPtr = 0;
  let idxLen = 0;
  let idxByteLen = 0;
  if (Array.isArray(msg.planIndices) && msg.planIndices.length > 0) {
    idxLen = msg.planIndices.length;
    idxByteLen = idxLen * 4;
    idxPtr = wasm.wasm_alloc(idxByteLen);
    if (!idxPtr) {
      wasm.wasm_free(reqPtr, reqBytes.length);
      throw new Error('wasm_alloc failed for planIndices');
    }
    const u32 = new Uint32Array(wasm.memory.buffer, idxPtr, idxLen);
    for (let i = 0; i < idxLen; i++) u32[i] = msg.planIndices[i] >>> 0;
  }

  let packed;
  try {
    packed = wasm.wasm_pool_eval_chunk(
      reqPtr,
      reqBytes.length,
      msg.seedLo >>> 0,
      msg.seedHi >>> 0,
      msg.numWorkers >>> 0,
      idxPtr,
      idxLen,
      msg.count >>> 0,
      msg.startIdx >>> 0,
      msg.chunkSeedLo >>> 0,
      msg.chunkSeedHi >>> 0
    );
  } finally {
    wasm.wasm_free(reqPtr, reqBytes.length);
    if (idxPtr) wasm.wasm_free(idxPtr, idxByteLen);
  }

  const outBytes = readBytesAndFree(packed);
  if (!outBytes || outBytes.byteLength === 0) {
    throw new Error('wasm_pool_eval_chunk returned empty accumulator');
  }
  return outBytes.buffer;
}

function loadModelBuffer(kind, buf) {
  const bytes = new Uint8Array(buf);
  const ptr = wasm.wasm_alloc(bytes.length);
  if (!ptr) throw new Error('wasm_alloc failed for model');
  new Uint8Array(wasm.memory.buffer, ptr, bytes.length).set(bytes);
  let params;
  try {
    if (kind === 'seq_belief') {
      params = wasm.wasm_set_seq_belief_model(ptr, bytes.length);
    } else if (kind === 'two_tower') {
      params = wasm.wasm_set_two_tower_model(ptr, bytes.length);
    } else if (kind === 'belief') {
      params = wasm.wasm_add_belief_model(ptr, bytes.length);
    } else {
      params = wasm.wasm_add_value_model(ptr, bytes.length);
    }
  } finally {
    wasm.wasm_free(ptr, bytes.length);
  }
  if (params < 0) throw new Error('Failed to parse ' + kind + ' neural model');
  return params;
}

async function fetchWithProgress(url, onChunk) {
  const res = await fetch(url);
  if (!res.ok) throw new Error('HTTP ' + res.status + ' loading ' + url);
  const total = Number(res.headers.get('content-length')) || 0;
  if (!res.body || !res.body.getReader) {
    const buf = await res.arrayBuffer();
    onChunk(buf.byteLength, buf.byteLength);
    return buf;
  }
  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onChunk(loaded, total || loaded);
  }
  const out = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.byteLength;
  }
  return out.buffer;
}

async function instantiateFromModuleOrBytes(wasmSource, models) {
  const inst = wasmSource instanceof WebAssembly.Module
    ? await WebAssembly.instantiate(wasmSource, {})
    : (await WebAssembly.instantiate(wasmSource, {})).instance;
  wasm = inst.exports;

  let beliefModels = 0, valueModels = 0;
  for (const m of models) {
    loadModelBuffer(m.kind, m.buf);
    if (m.kind === 'belief' || m.kind === 'seq_belief') beliefModels++;
    else valueModels++;
  }
  const totalParams = wasm.wasm_commit_models();
  ready = true;
  return { beliefModels, valueModels, totalParams };
}

async function initStandalone() {
  if (initStarted) return;
  initStarted = true;
  try {
    postMessage({ type: 'progress', pct: 3, stage: 'Loading WASM engine…' });

    const progress = new Array(1 + MODEL_MANIFEST.length).fill(0);
    const totals = [520000, 916561, 443658];
    const emitProgress = () => {
      let l = 0, t = 0;
      for (let i = 0; i < progress.length; i++) {
        l += progress[i];
        t += Math.max(totals[i], progress[i]);
      }
      const pct = Math.min(98, Math.max(3, Math.round((l / t) * 100)));
      postMessage({ type: 'progress', pct, stage: 'Downloading neural models…' });
    };

    const wasmPromise = fetchWithProgress('./gin_house.wasm', (l, t) => {
      progress[0] = l;
      if (t) totals[0] = t;
      emitProgress();
    });

    const modelPromises = MODEL_MANIFEST.map((m, idx) =>
      fetchWithProgress(m.url, (l, t) => {
        progress[idx + 1] = l;
        if (t) totals[idx + 1] = t;
        emitProgress();
      }).then(buf => ({ kind: m.kind, buf }))
    );

    const [wasmBuf, ...models] = await Promise.all([wasmPromise, ...modelPromises]);

    postMessage({ type: 'progress', pct: 99, stage: 'Initializing neural networks…' });
    const info = await instantiateFromModuleOrBytes(wasmBuf, models);

    postMessage({
      type: 'ready',
      ok: true,
      engine: 'Apex Tier-4.5 Endgame CFR+ + Two-Tower (WASM SIMD128)',
      neuralBelief: info.beliefModels > 0,
      neuralValue: info.valueModels > 0,
      beliefModels: info.beliefModels,
      valueModels: info.valueModels,
      totalParams: info.totalParams,
      cores: 1
    });
  } catch (err) {
    postMessage({ type: 'error', error: String(err && err.message ? err.message : err) });
  }
}

async function initFromPool(msg) {
  if (initStarted) return;
  initStarted = true;
  try {
    const info = await instantiateFromModuleOrBytes(msg.wasmModule || msg.wasmBytes, msg.models || []);
    postMessage({
      type: 'ready',
      ok: true,
      beliefModels: info.beliefModels,
      valueModels: info.valueModels,
      totalParams: info.totalParams
    });
  } catch (err) {
    postMessage({ type: 'error', error: String(err && err.message ? err.message : err) });
  }
}

function randomSeedPair() {
  try {
    const a = new Uint32Array(2);
    crypto.getRandomValues(a);
    return [a[0], a[1]];
  } catch (e) {
    return [(Math.random() * 0xffffffff) >>> 0, (Date.now() & 0xffffffff) >>> 0];
  }
}

onmessage = async e => {
  const msg = e.data || {};
  if (msg.type === 'init') {
    await initStandalone();
    return;
  }
  if (msg.type === 'init_module') {
    await initFromPool(msg);
    return;
  }
  if (!ready || !wasm) {
    postMessage({ type: 'result', id: msg.id, error: 'WASM engine not ready' });
    return;
  }
  try {
    const t0 = performance.now();
    if (msg.type === 'move') {
      const [lo, hi] = randomSeedPair();
      const data = callJsonExport(wasm.wasm_move, JSON.stringify(msg.payload), [lo, hi]);
      const elapsed = Math.round(performance.now() - t0);
      if (data && data.meta) data.meta.elapsedMs = elapsed;
      postMessage({ type: 'result', id: msg.id, data });
    } else if (msg.type === 'analyze') {
      const data = callJsonExport(wasm.wasm_analyze_hand, JSON.stringify(msg.payload), null);
      const elapsed = Math.round(performance.now() - t0);
      if (data && typeof data === 'object') data.elapsedMs = elapsed;
      postMessage({ type: 'result', id: msg.id, data });
    } else if (msg.type === 'pool_prepare') {
      const data = callJsonExport(wasm.wasm_pool_prepare, msg.reqStr, [
        msg.seedLo >>> 0,
        msg.seedHi >>> 0,
        msg.numWorkers >>> 0
      ]);
      postMessage({ type: 'result', id: msg.id, data });
    } else if (msg.type === 'pool_chunk') {
      const ab = callEvalChunk(msg);
      postMessage({ type: 'result', id: msg.id, bytes: ab }, [ab]);
    } else if (msg.type === 'pool_select_s1') {
      const data = callBytesExportForJson(wasm.wasm_pool_select_stage1, msg.blobsBuf, null);
      postMessage({ type: 'result', id: msg.id, data });
    } else if (msg.type === 'pool_merge_s2') {
      const data = callBytesExportForJson(wasm.wasm_pool_merge_stage2, msg.blobsBuf, [
        msg.isInitial ? 1 : 0
      ]);
      postMessage({ type: 'result', id: msg.id, data });
    } else if (msg.type === 'pool_finalize') {
      const data = readJsonAndFree(wasm.wasm_pool_finalize(msg.cores >>> 0));
      postMessage({ type: 'result', id: msg.id, data });
    } else if (msg.type === 'analyze_shard') {
      const data = callJsonExport(wasm.wasm_analyze_shard, msg.reqStr, [msg.worlds >>> 0]);
      postMessage({ type: 'result', id: msg.id, data });
    } else if (msg.type === 'merge_coach') {
      const data = callJsonExport(wasm.wasm_merge_coach_reports, msg.reqStr, null);
      postMessage({ type: 'result', id: msg.id, data });
    } else {
      postMessage({ type: 'result', id: msg.id, error: 'unknown worker message type: ' + msg.type });
    }
  } catch (err) {
    postMessage({ type: 'result', id: msg.id, error: String(err && err.message ? err.message : err) });
  }
};
