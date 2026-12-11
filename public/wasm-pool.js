// Plain multi-worker browser coordinator for Tier 4.5 WASM SIMD128 (zero SharedArrayBuffer / COOP needed).
// Fetches WASM + Int8 models once, compiles WebAssembly.Module once, splits world batches across
// up to 8 plain Web Workers, and merges exact binary BatchAccum payloads with global RN alignment.
(function (root) {
  'use strict';

  const MASK64 = 0xffffffffffffffffn;
  const MASK32 = 0xffffffffn;
  const SEED_MUL = 0x9e3779b97f4a7c15n;
  const S2_ADD = 0x517cc1b727220a95n;
  const EX_MUL = 0x94d049bb133111ebn;

  const MODEL_MANIFEST = [
    { kind: 'seq_belief', url: './models/seq_belief_tier4.bin' },
    { kind: 'two_tower',  url: './models/two_tower_val_tier4.bin' }
  ];

  function splitSeed64(seed64) {
    const s = seed64 & MASK64;
    return [Number(s & MASK32) >>> 0, Number((s >> 32n) & MASK32) >>> 0];
  }

  function randomSeed64() {
    if (typeof crypto !== 'undefined' && crypto.getRandomValues) {
      const a = new Uint32Array(2);
      crypto.getRandomValues(a);
      return (BigInt(a[1]) << 32n) | BigInt(a[0]);
    }
    const lo = BigInt((Math.random() * 0xffffffff) >>> 0);
    const hi = BigInt((Date.now() & 0xffffffff) >>> 0);
    return (hi << 32n) | lo;
  }

  // Matches Rust `eval_batch` per-thread seed formula bit-for-bit.
  function workerChunkSeed(baseSeed64, workerIdx) {
    const mul = (BigInt(workerIdx) * SEED_MUL) & MASK64;
    const add = (mul + 1337n) & MASK64;
    return (baseSeed64 ^ add) & MASK64;
  }

  function packLengthPrefixed(buffers) {
    let total = 0;
    for (let i = 0; i < buffers.length; i++) total += 4 + buffers[i].byteLength;
    const out = new ArrayBuffer(total);
    const view = new DataView(out);
    const u8 = new Uint8Array(out);
    let pos = 0;
    for (let i = 0; i < buffers.length; i++) {
      const b = new Uint8Array(buffers[i]);
      view.setUint32(pos, b.byteLength, true);
      pos += 4;
      u8.set(b, pos);
      pos += b.byteLength;
    }
    return out;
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
    for (let i = 0; i < chunks.length; i++) {
      out.set(chunks[i], offset);
      offset += chunks[i].byteLength;
    }
    return out.buffer;
  }

  class WorkerHandle {
    constructor(worker) {
      this.worker = worker;
      this.reqId = 1;
      this.pending = new Map();
      this.alive = true;
      worker.onmessage = e => {
        const msg = e.data || {};
        if (msg.type === 'ready' || msg.type === 'error') {
          const initEntry = this.pending.get(0);
          if (initEntry) {
            this.pending.delete(0);
            if (msg.type === 'ready' && msg.ok) initEntry.resolve(msg);
            else initEntry.reject(new Error(msg.error || 'worker init failed'));
          }
          return;
        }
        if (msg.type === 'result') {
          const entry = this.pending.get(msg.id);
          if (entry) {
            this.pending.delete(msg.id);
            if (msg.error) entry.reject(new Error(msg.error));
            else entry.resolve(msg.bytes !== undefined ? msg.bytes : msg.data);
          }
        }
      };
      worker.onerror = () => {
        this.alive = false;
        for (const [, entry] of this.pending) entry.reject(new Error('wasm worker crashed'));
        this.pending.clear();
      };
    }

    initModule(wasmModule, wasmBytes, models) {
      return new Promise((resolve, reject) => {
        this.pending.set(0, { resolve, reject });
        const clonedModels = models.map(m => ({ kind: m.kind, buf: m.buf.slice(0) }));
        const transfers = clonedModels.map(m => m.buf);
        const msg = { type: 'init_module', models: clonedModels };
        if (wasmModule) {
          msg.wasmModule = wasmModule;
        } else {
          const copy = wasmBytes.slice(0);
          msg.wasmBytes = copy;
          transfers.push(copy);
        }
        try {
          this.worker.postMessage(msg, transfers);
        } catch (err) {
          // Fallback if browser forbids structured-cloning WebAssembly.Module to workers.
          if (wasmModule && wasmBytes) {
            const freshModels = models.map(m => ({ kind: m.kind, buf: m.buf.slice(0) }));
            const freshWasm = wasmBytes.slice(0);
            const fbTransfers = freshModels.map(m => m.buf);
            fbTransfers.push(freshWasm);
            this.worker.postMessage(
              { type: 'init_module', wasmBytes: freshWasm, models: freshModels },
              fbTransfers
            );
          } else {
            this.pending.delete(0);
            reject(err);
          }
        }
      });
    }

    call(msg, transfers) {
      return new Promise((resolve, reject) => {
        if (!this.alive) return reject(new Error('worker dead'));
        const id = this.reqId++;
        this.pending.set(id, { resolve, reject });
        msg.id = id;
        if (transfers && transfers.length) this.worker.postMessage(msg, transfers);
        else this.worker.postMessage(msg);
      });
    }

    terminate() {
      this.alive = false;
      try { this.worker.terminate(); } catch (e) {}
    }
  }

  class GinWasmPool {
    constructor(opts) {
      this.opts = opts || {};
      this.workers = [];
      this.ready = false;
      this.info = null;
      this.moveQueue = Promise.resolve();
    }

    async init(onProgress) {
      const emit = (pct, stage) => {
        if (typeof onProgress === 'function') onProgress({ type: 'progress', pct, stage });
      };
      emit(3, 'Downloading WASM & neural models…');

      const manifest = this.opts.modelManifest || MODEL_MANIFEST;
      const progress = new Array(1 + manifest.length).fill(0);
      const totals = [520000, 916561, 443658];
      const emitProgress = () => {
        let l = 0, t = 0;
        for (let i = 0; i < progress.length; i++) {
          l += progress[i];
          t += Math.max(totals[i] || 500000, progress[i]);
        }
        const pct = Math.min(92, Math.max(3, Math.round((l / t) * 92)));
        emit(pct, 'Downloading Tier 4.5 neural models…');
      };

      const fetchFn = this.opts.fetchBuffer || fetchWithProgress;
      const wasmUrl = this.opts.wasmUrl || './gin_house.wasm';
      const workerUrl = this.opts.workerUrl || './wasm-worker.js';
      const wasmPromise = fetchFn(wasmUrl, (l, t) => {
        progress[0] = l;
        if (t) totals[0] = t;
        emitProgress();
      });
      const modelPromises = manifest.map((m, idx) =>
        fetchFn(m.url, (l, t) => {
          progress[idx + 1] = l;
          if (t) totals[idx + 1] = t;
          emitProgress();
        }).then(buf => ({ kind: m.kind, buf }))
      );

      const [wasmBytes, ...models] = await Promise.all([wasmPromise, ...modelPromises]);

      emit(94, 'Compiling WebAssembly SIMD128 module…');
      let wasmModule = null;
      try {
        wasmModule = await WebAssembly.compile(wasmBytes);
      } catch (e) {
        wasmModule = null;
      }

      const hw = (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) ? navigator.hardwareConcurrency : 4;
      const maxW = this.opts.maxWorkers || 8;
      const targetWorkers = Math.min(maxW, Math.max(1, hw > 1 ? hw - 1 : 1));
      emit(96, 'Starting ' + targetWorkers + ' parallel WASM worker' + (targetWorkers > 1 ? 's' : '') + '…');

      const createWorker = this.opts.createWorker || (url => new Worker(url));
      const handles = [];
      const initPromises = [];
      for (let i = 0; i < targetWorkers; i++) {
        try {
          const w = createWorker(workerUrl);
          const h = new WorkerHandle(w);
          handles.push(h);
          initPromises.push(
            h.initModule(wasmModule, wasmBytes, models)
              .then(info => ({ ok: true, handle: h, info }))
              .catch(() => {
                h.terminate();
                return { ok: false };
              })
          );
        } catch (e) {
          break;
        }
      }

      const settled = await Promise.all(initPromises);
      const live = settled.filter(s => s.ok);
      if (live.length === 0) {
        throw new Error('Failed to initialize any WASM worker');
      }
      this.workers = live.map(s => s.handle);
      const meta = live[0].info;
      this.ready = true;
      this.info = {
        type: 'ready',
        ok: true,
        engine: 'Apex Tier-4.5 Endgame CFR+ + Two-Tower (WASM SIMD128)',
        neuralBelief: meta.beliefModels > 0,
        neuralValue: meta.valueModels > 0,
        beliefModels: meta.beliefModels,
        valueModels: meta.valueModels,
        totalParams: meta.totalParams,
        cores: this.workers.length
      };
      emit(100, 'Ready');
      return this.info;
    }

    move(payload) {
      const run = () => this._moveImpl(payload);
      const next = this.moveQueue.then(run, run);
      this.moveQueue = next.then(() => {}, () => {});
      return next;
    }

    async _moveImpl(payload) {
      if (!this.ready || !this.workers.length) throw new Error('WASM pool not ready');
      const liveWorkers = this.workers.filter(w => w.alive);
      if (!liveWorkers.length) throw new Error('All WASM workers died');
      const n = liveWorkers.length;
      if (n === 1) {
        return liveWorkers[0].call({ type: 'move', payload });
      }

      const t0 = performance.now();
      const reqStr = JSON.stringify(payload);
      const baseSeed = randomSeed64();
      const [seedLo, seedHi] = splitSeed64(baseSeed);
      const coord = liveWorkers[0];

      const prep = await coord.call({
        type: 'pool_prepare',
        reqStr,
        seedLo,
        seedHi,
        numWorkers: n
      });
      if (prep && prep.error) throw new Error(prep.error);
      if (prep && prep.done) {
        const resp = prep.response;
        if (resp && resp.meta) {
          resp.meta.elapsedMs = Math.round(performance.now() - t0);
          resp.meta.cores = n;
        }
        return resp;
      }

      const runBatch = async (planIndices, totalWorlds, batchSeed64) => {
        const basePer = Math.floor(totalWorlds / n);
        const rem = totalWorlds % n;
        let offset = 0;
        const jobs = [];
        for (let t = 0; t < n; t++) {
          const count = basePer + (t < rem ? 1 : 0);
          const startIdx = offset;
          offset += count;
          if (count === 0) continue;
          const [cLo, cHi] = splitSeed64(workerChunkSeed(batchSeed64, t));
          jobs.push(liveWorkers[t].call({
            type: 'pool_chunk',
            reqStr,
            seedLo,
            seedHi,
            numWorkers: n,
            planIndices,
            count,
            startIdx,
            chunkSeedLo: cLo,
            chunkSeedHi: cHi
          }));
        }
        const chunkBufs = await Promise.all(jobs);
        return packLengthPrefixed(chunkBufs);
      };

      let keepIndices = null;
      if (prep.needsStage1) {
        const s1Blob = await runBatch(null, prep.stage1Worlds, baseSeed);
        const sel = await coord.call({ type: 'pool_select_s1', blobsBuf: s1Blob }, [s1Blob]);
        if (sel && sel.error) throw new Error(sel.error);
        keepIndices = sel.keepIndices;
      }

      const s2Seed = (baseSeed + S2_ADD) & MASK64;
      const s2Blob = await runBatch(keepIndices, prep.stage2Worlds, s2Seed);
      let st2 = await coord.call({ type: 'pool_merge_s2', blobsBuf: s2Blob, isInitial: true }, [s2Blob]);
      if (st2 && st2.error) throw new Error(st2.error);

      for (let extra = 0; extra < (prep.maxExtraBatches || 0) && st2.ambiguous; extra++) {
        const exSeed = (baseSeed + ((BigInt(extra + 2) * EX_MUL) & MASK64)) & MASK64;
        const exBlob = await runBatch(keepIndices, prep.extraBatchWorlds, exSeed);
        st2 = await coord.call({ type: 'pool_merge_s2', blobsBuf: exBlob, isInitial: false }, [exBlob]);
        if (st2 && st2.error) throw new Error(st2.error);
      }

      const resp = await coord.call({ type: 'pool_finalize', cores: n });
      if (resp && resp.error) throw new Error(resp.error);
      if (resp && resp.meta) {
        resp.meta.elapsedMs = Math.round(performance.now() - t0);
        resp.meta.cores = n;
      }
      return resp;
    }

    async analyze(payload) {
      if (!this.ready || !this.workers.length) throw new Error('WASM pool not ready');
      const liveWorkers = this.workers.filter(w => w.alive);
      if (!liveWorkers.length) throw new Error('All WASM workers died');
      const decisions = (payload && Array.isArray(payload.decisions)) ? payload.decisions : [];
      if (liveWorkers.length === 1 || decisions.length <= 1) {
        return liveWorkers[0].call({ type: 'analyze', payload });
      }

      const t0 = performance.now();
      const k = Math.min(liveWorkers.length, decisions.length);
      const shardDecs = Array.from({ length: k }, () => []);
      const shardIdxs = Array.from({ length: k }, () => []);
      for (let i = 0; i < decisions.length; i++) {
        const w = i % k;
        shardDecs[w].push(decisions[i]);
        shardIdxs[w].push(i);
      }

      // Parallel browser Coach gets deeper world sampling while finishing much faster.
      const worldsPerTurn = liveWorkers.length >= 4 ? 1600 : 1200;
      const profile = payload.profile || {};
      const jobs = [];
      for (let w = 0; w < k; w++) {
        const reqStr = JSON.stringify({
          decisions: shardDecs[w],
          indices: shardIdxs[w],
          profile
        });
        jobs.push(liveWorkers[w].call({
          type: 'analyze_shard',
          reqStr,
          worlds: worldsPerTurn
        }));
      }
      const shardResults = await Promise.all(jobs);
      const indexedMoves = [];
      const layoutMoves = [];
      for (let w = 0; w < shardResults.length; w++) {
        const sr = shardResults[w];
        if (sr && sr.error) throw new Error(sr.error);
        if (sr && Array.isArray(sr.moves)) {
          for (let j = 0; j < sr.moves.length; j++) indexedMoves.push(sr.moves[j]);
        }
        if (sr && Array.isArray(sr.layoutMoves)) {
          for (let j = 0; j < sr.layoutMoves.length; j++) layoutMoves.push(sr.layoutMoves[j]);
        }
      }
      indexedMoves.sort((a, b) => a.origIdx - b.origIdx);
      const orderedMoves = indexedMoves.map(x => x.review).concat(layoutMoves);
      const merged = await liveWorkers[0].call({
        type: 'merge_coach',
        reqStr: JSON.stringify({ moves: orderedMoves })
      });
      if (merged && merged.error) throw new Error(merged.error);
      if (merged && typeof merged === 'object') {
        merged.elapsedMs = Math.round(performance.now() - t0);
      }
      return merged;
    }

    terminate() {
      for (let i = 0; i < this.workers.length; i++) this.workers[i].terminate();
      this.workers = [];
      this.ready = false;
    }
  }

  const exported = {
    GinWasmPool,
    workerChunkSeed,
    splitSeed64,
    packLengthPrefixed
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exported;
  } else {
    root.GinWasmPool = GinWasmPool;
    root.GinWasmPoolUtils = exported;
  }
})(typeof self !== 'undefined' ? self : globalThis);
