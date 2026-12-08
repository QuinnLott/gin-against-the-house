// Client-side Web Worker hosting the Tier 4 Causal SeqBeliefNet + TwoTowerValueNet Engine
// compiled to zero-dependency Rust WebAssembly (SIMD128 Int8 dot-product acceleration).

const MODEL_MANIFEST = [
  { kind: 'seq_belief', url: './models/seq_belief_tier4.bin' },
  { kind: 'two_tower',  url: './models/two_tower_val_tier4.bin' }
];

const encoder = new TextEncoder();
const decoder = new TextDecoder();

let wasm = null;
let ready = false;
let initStarted = false;

function readAndFree(packed) {
  const big = BigInt(packed);
  if (big === 0n) return '{"error":"wasm allocation failed"}';
  const ptr = Number(big >> 32n);
  const len = Number(big & 0xffffffffn);
  const view = new Uint8Array(wasm.memory.buffer, ptr, len);
  const text = decoder.decode(view);
  wasm.wasm_free(ptr, len);
  return text;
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
  return JSON.parse(readAndFree(packed));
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

async function initEngine() {
  if (initStarted) return;
  initStarted = true;
  try {
    postMessage({ type: 'progress', pct: 3, stage: 'Loading WASM engine…' });

    const progress = new Array(1 + MODEL_MANIFEST.length).fill(0);
    const totals = [481995, 916561, 443658];
    const emitProgress = () => {
      let l = 0, t = 0;
      for (let i = 0; i < progress.length; i++) {
        l += progress[i];
        t += Math.max(totals[i], progress[i]);
      }
      const pct = Math.min(98, Math.max(3, Math.round((l / t) * 100)));
      postMessage({ type: 'progress', pct, stage: 'Downloading Tier 4 neural models…' });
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

    postMessage({ type: 'progress', pct: 99, stage: 'Initializing Tier 4 neural networks…' });
    const inst = await WebAssembly.instantiate(wasmBuf, {});
    wasm = inst.instance.exports;

    let beliefModels = 0, valueModels = 0;
    for (const m of models) {
      loadModelBuffer(m.kind, m.buf);
      if (m.kind === 'belief' || m.kind === 'seq_belief') beliefModels++;
      else valueModels++;
    }
    const totalParams = wasm.wasm_commit_models();
    ready = true;

    postMessage({
      type: 'ready',
      ok: true,
      engine: 'Apex Tier-4 Causal SeqBelief + Two-Tower (WASM SIMD128)',
      neuralBelief: beliefModels > 0,
      neuralValue: valueModels > 0,
      beliefModels,
      valueModels,
      totalParams,
      cores: 1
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
    await initEngine();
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
    }
  } catch (err) {
    postMessage({ type: 'result', id: msg.id, error: String(err && err.message ? err.message : err) });
  }
};
