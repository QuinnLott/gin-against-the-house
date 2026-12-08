# Gin Against the House — Tier 4 Causal SeqBelief + Two-Tower Grandmaster Edition

**[Play Online in Your Browser (Free, 100% Client-Side Rust WASM)](https://quinnlott.github.io/gin-against-the-house/)**

A Gin Rummy web app powered by a **zero-dependency Rust Tier 4 Neural ReBeL solver** (`Apex House`, backed by a **`1.33M`-parameter Causal `SeqBeliefNet` + World-Conditional `TwoTowerValueNet`** trained across Apple M5 Max AMX & NVIDIA GeForce RTX 4080 CUDA and quantized to **Int8 SIMD128** — **`1.36 MB` total**, **`11×` smaller** than Tier 3's `14.93 MB` ensemble while winning **`60.8%` (`486–314`)** across 800 full mirrored matches head-to-head against Tier 3) and a **real-time Post-Hand & Match Mistake Coach** ("House Post-Mortem").

- **Zero-server online play (`1.84 MB` total payload):** Compiles directly to **SIMD128 WebAssembly** (`482 KB` WASM + `1.36 MB` Int8 models — `8.3×` smaller than Tier 3) and runs the full Tier 4 engine + Post-Hand Mistake Coach inside a browser Web Worker on GitHub Pages with explicit `i32x4_dot_i16x8` Int8 SIMD acceleration.
- **Full multi-core Grandmaster locally:** Run `./start.sh` to play against the native multi-threaded server (**`55.1 ms` avg**, `134 ms` p95 at **`28,000` avg worlds/move** on 18 cores).
- **Strict imperfect information:** The House never sees your cards. Every decision and post-hand mistake audit uses strictly public table information (its own hand, the discard pile, and the public log of pickups, discards, and passes).

Rules: Standard Gin (knock ≤ 10) or **Oklahoma Gin** (opening upcard sets the knock limit: 2–9 face value, 10/J/Q/K = 10, Ace = Gin only), match target **100 or 250 points**, Aces low, Gin = +25 with no layoffs, undercut on `def_dw <= knocker_dw` = +25 + diff, void at stock ≤ 2, winner deals next, optional manual meld arrangement.

---

## Play Locally (Full Multi-Core Grandmaster)

Requires Rust (`cargo`):

```bash
git clone https://github.com/QuinnLott/gin-against-the-house.git
cd gin-against-the-house
./start.sh
```

Then open **http://localhost:8787** in your browser (or set `PORT=9000 ./start.sh`).

---

## Tier 4 vs. Tier 3 Head-to-Head (`800` Full Mirrored Matches + `2,000` AIVAT Paired Hands)

Every internal gate ran paired seat-swapped deals/matches in the exact same process against the frozen Tier 3 champion (`f009778`) at equal `SearchConfig::tournament()` depth (`~1.5k` worlds/move), with zero-bias stock-draw AIVAT variance reduction (`1.4×–1.9×` VR). Full phase-by-phase results (4A → 4B → 4C → 4D), belief calibration, oracle ceiling, and exploitability tests are in [BENCHMARKS.md](BENCHMARKS.md).

### Full Mirrored Matches vs. Tier 3 (`200` Matches per Format, `6,256` Hands Total)

| Match Format | Tier 4 vs. Tier 3 | Match Win % (95% Pair CI) | Paired `z` | Pair Sweeps | Avg Net `pts/hand` | Gins (Tier 4 : Tier 3) | Undercuts Won |
|---|---:|---:|---:|---:|---:|---:|---:|
| **100-pt Standard** | **118 – 82** | **59.0% ± 6.1%** | **+2.88** | 30 – 12 | **+2.81** (`904h`) | **247 : 219** | 19 : 22 |
| **250-pt Standard** | **131 – 69** | **65.5% ± 6.3%** | **+4.79** | **41 – 10** | **+3.90** (`2,272h`) | **712 : 625** | **37 : 64** |
| **100-pt Oklahoma** | **126 – 74** | **63.0% ± 5.7%** | **+4.49** | **33 – 7** | **+4.21** (`886h`) | **346 : 273** | 10 : 17 |
| **250-pt Oklahoma** | **111 – 89** | **55.5% ± 5.7%** | **+1.88** | 23 – 12 | **+2.10** (`2,194h`) | **815 : 778** | **14 : 43** |
| **All 4 Formats Pooled (`800` Matches)** | **486 – 314** | **60.8%** | — | **127 – 41** | **+3.15** (`6,256h`) | **2,120 : 1,895** | **80 : 146** |

- **Single-hand AIVAT paired gates (`1,000` hands each):** **`+2.59 ± 1.57`** pts/hand (`z = +3.23`, `Gins 259:216`, `UC 17:28`) vs. Tier 3 in Standard; **`+1.73 ± 1.57`** (`z = +2.16`) vs. Tier 3 in Oklahoma; **`+2.84 ± 1.63`** (`z = +3.41`, `UC 9:24`) vs. `Apex-v1` in Oklahoma.
- **Oracle Ceiling & Adversarial Exploitability:** Halved the gap to a **Hand-Oracle** peeking at the opponent's exact 10 cards (`+5.30 → +2.63 ± 1.90` AIVAT), closed to **`+0.68 ± 1.57`** (`z = +0.84`) of an omniscient **Knock-Timing-Oracle**, and went **0/3 exploited** (`+11.66` vs. `Pure-Gin-Camper`, `+4.09` vs. `Turbo-Knocker`, `+13.74` vs. `Belief-Poisoner`).
- **Int8 Quantization Parity Gate (`2,000` hands, Std + OK pooled):** **`+0.18 ± 0.98`** AIVAT (`z = +0.36`, `977–978` decisive hands = `50.0%` exact) — zero quantization loss while shrinking models **`5.32 MB → 1.36 MB` (`3.91×`)**.

---

## External Open-Source Bot Gauntlet (Unseen Bots, Independent Engines)

Every external matchup ran **inside the opponent's own native engine** under strict imperfect information, paired seat-swapped deals, and bit-for-bit card/deadwood/pile-replay invariant verification (`5,000/5,000` deadwood parity, `0` mismatches) at **`SearchConfig::tournament()`** depth.

### 1. Head-to-Head inside [`jdh8/gin-rummy-engine`](https://github.com/jdh8/gin-rummy-engine) (`--rules eaai --alternate-dealer`, 100-pt Mirrored Matches)

| Candidate | Unseen Opponent (`jdh8` engine) | Mirrored Games | Win Rate (95% Pair-Cluster CI) | Raw Pts/Game Margin | Pair Sweeps | Paired `z` |
|---|---|---:|---:|---:|---:|---:|
| Original House (`makeBot`) | `jdh8 mc:512` | 1,000 (seeds 7+8) | 55.6% (`52.8–58.4%`) | +9.32 | 133 – 77 | +3.92 |
| Tier 3 2× Neural Ensemble | `jdh8 mc:512` | 1,000 (seeds 7+8) | 63.9% (`60.9–66.9%`) | +21.99 | 201 – 62 | +9.27 |
| **Tier 4 (`1.36 MB` Int8)** | **`jdh8 mc:512`** | **2,000 (seeds 7+8)** | **67.05%** (`65.1–69.0%`) | **+27.63** (`2.96×` House) | **428 – 87** | **+17.07** |
| Original House (`makeBot`) | `marjj-v5-surrogate` | 500 (seed 7) | 64.4% (`60.5–68.3%`) | +21.20 | 95 – 23 | +7.29 |
| Tier 3 2× Neural Ensemble | `marjj-v5-surrogate` | 500 (seed 7) | 73.4% (`69.7–77.1%`) | +36.53 | 131 – 14 | +12.29 |
| **Tier 4 (`1.36 MB` Int8)** | **`marjj-v5-surrogate`** | **1,000 (seed 7)** | **76.0%** (`73.6–78.4%`) | **+42.94** | **275 – 15** | **+20.88** |

### 2. Head-to-Head inside [`AlecShelley/gin-rummy-bot`](https://github.com/AlecShelley/gin-rummy-bot) (`sim.py` + `fullrules.py`, Standard & Oklahoma Gin)

Tier 4 natively supports both Standard Gin (`knock ≤ 10`) and **Oklahoma Gin** (`knock ≤ flip_value`, Ace = Gin-only — Alec Shelley's native home variant where his `v10` opening/turn-2 books were tuned):

| Candidate | Unseen Opponent | Ruleset | Paired Deals (Hands) | Single-Hand Net `pts/hand` (95% CI) | Paired `z` | Decisive Win % | Gins (Us : Opp) |
|---|---|---|---:|---:|---:|---:|---:|
| **Tier 4** | **Alec Shelley `v10`** (`HomeV8Policy`, native home rules) | **Oklahoma Gin** | **250 (500)** | **+9.92 ± 2.84** | **+6.86** | **65.5%** (`323–170`) | **245 : 106** (`2.31×`) |
| **Tier 4** | **Alec Shelley `v10`** (`HomeV8Policy`) | **Standard Gin** | **500 (1,000)** | **+7.81 ± 1.76** | **+8.68** | **61.9%** (`607–373`) | **356 : 158** (`2.25×`) |

*(Tier 3 baselines against `GoldStandardAgent`, `FastTeacher`, `RLCard`, `eaai`, `gold-paper`, and `jdh8 greedy` are archived in [BENCHMARKS.md](BENCHMARKS.md).)*

---

## Tier 4 Architecture

- **`src/seq_belief.rs` (`GINSB002`, `899,824` params, `917 KB` Int8)** — Single causal **GRU (`60 → 160`) + Residual Head MLP** reading the exact chronological turn-by-turn public action log (up to 48 plies) and predicting 52 card hold probabilities, 52 meld-danger probabilities, a 12-bin opponent deadwood distribution, and expected opponent deadwood for both Standard and Oklahoma knock limits, paired with a **suit-symmetry-tied 96-meld Boltzmann factor model (`MeldFactors`)**. Pretrained on `1.28M` hands + fine-tuned on `825K` 100% pure-search states on RTX 4080; outperforms Tier 3's 2× `1.95M`-param BeliefNet ensemble on every calibration metric at half the parameters.
- **`src/two_tower_value.rs` (`GINTW002`, `429,103` params, `444 KB` Int8)** — World-conditional **Factorized Two-Tower Value Network**: `PlanTower` (`384 → 320 → 320 → 89`) encodes each candidate 10-card plan once, `WorldTower` (`328 → 256 → 256 → 89`) encodes sampled opponent worlds in one batched GEMM, and a bilinear + direct interaction head outputs a **25-bin signed-points distribution** projected through the exact `MatchEquity` DP table (working identically for single-hand, 100-pt, 250-pt, and Oklahoma). Trained on `1.68M` multi-candidate CRN records + `767K` 100% pure-search outcome-anchored CRN records (`value-search-v2`).
- **`src/belief.rs` & `src/search.rs`** — Wang-Landau entropy-compensated **Metropolis Swap-Chain MCMC** over opponent hands directly honoring `SeqBeliefNet` `hold_prob` and `MeldFactors`, **exact opponent-hand enumeration (`stock ≤ 4`)**, exact wall-aware **endgame solver (`stock ≤ 6`)**, post-merge global **Radon-Nikodym alignment**, belief-marginalized **Stock Expectimax**, per-policy relative world-conditional Two-Tower fusion (`two_tower_blend = 0.45`), and generalized Oklahoma `knock_limit` + multi-policy `ContKnockPolicy::{Balanced, GinHunt, FastKnock}` maximization.
- **`src/nn.rs`** — Zero-dependency neural runtime with **Apple AMX BLAS (`Accelerate.framework` `cblas_sgemm`)** on macOS, per-row symmetric **Int8 quantization**, and an explicit **WebAssembly SIMD128 `i32x4_dot_i16x8`** matmul kernel for browser execution.
- **`src/coach.rs`, `src/api.rs`, `src/wasm.rs`, `public/wasm-worker.js`** — Shared zero-dependency JSON API + **House Post-Mortem Mistake Analyzer** compiled into both the native HTTP server (`gin-server`) and the `482 KB` SIMD128 WebAssembly bundle.

---

## Building & Deploying GitHub Pages

```bash
# Run unit tests & local latency/benchmark check
cargo test --release
cargo run --release --bin gin-benchmark -- --orig-only --quick

# Build SIMD128 WASM and publish static site (1.84 MB total) to the gh-pages branch
./scripts/deploy_pages.sh
```

## License

Released under the [MIT License](LICENSE). Card face SVGs by Adrian Kennard (public domain).
