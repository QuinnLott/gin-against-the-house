# Gin Against the House — Tier 3 ReBeL + CFR+ Grandmaster Edition

**[Play Online in Your Browser (Free, 100% Client-Side Rust WASM)](https://quinnlott.github.io/gin-against-the-house/)**

A Gin Rummy web app powered by a **zero-dependency Rust Tier 3 Neural ReBeL + CFR+ solver** (`Apex House`, backed by a **3.73M-parameter dual-machine neural ensemble** trained across Apple M5 Max AMX & NVIDIA GeForce RTX 4080 CUDA) and a **real-time Post-Hand & Match Mistake Coach** ("House Post-Mortem").

- **Zero-server online play:** Compiles directly to **SIMD128 WebAssembly** (~353 KB) and runs the full 3.73M-param neural ensemble + Post-Hand Mistake Coach inside a browser Web Worker on GitHub Pages (~110 ms/move in Chrome).
- **Full multi-core Grandmaster locally:** Run `./start.sh` to play against the native multi-threaded server (~31,762 avg worlds/move in 41.0 ms avg on 18 cores).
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

## External Open-Source Bot Gauntlet (9 Unseen Bots, 5 Independent Repos)

Every external matchup ran **inside the opponent's own native engine** under strict imperfect information (zero peeking at opponent hands or stock order), paired seat-swapped deals, and bit-for-bit card/deadwood/pile-replay invariant verification. None of these bots were ever played or seen during training, and Tier 3 ran at **`SearchConfig::tournament()`** depth (~1.5k worlds/move — matching browser WASM and ~18× shallower than localhost `grandmaster()`). Full methodology and per-match breakdowns are in [BENCHMARKS.md](BENCHMARKS.md).

### 1. Head-to-Head inside [`AlecShelley/gin-rummy-bot`](https://github.com/AlecShelley/gin-rummy-bot) (`sim.py` + `fullrules.py`, Standard Gin `knock ≤ 10`)

Tested in Alec Shelley's own Python engine with full scoring (optimal layoffs, adversarial knocker spread, +25 Gin/undercut, real P1→P2→forced-stock opening). Because Alec's repo defaults to Oklahoma knock limits and single-hand GTO `pts/hand`, we ran Standard Gin (`going_out_deadwood_count = 10`), tested Alec's `v10` champion **both with and without his Oklahoma opening/turn-2 books**, and disabled Tier 3's match-equity table (`singleHand: true`) for single-hand runs:

| Unseen Opponent | Repo / Paper | Paired Deals (Hands) | Single-Hand Net `pts/hand` (95% CI) | Paired `z` | Decisive Hands | 100-pt Match Win % (200g) |
|---|---|---:|---:|---:|---:|---:|
| **Alec Shelley `v10`** (`HomeV8Policy`, full champion) | [`AlecShelley/gin-rummy-bot`](https://github.com/AlecShelley/gin-rummy-bot) | 500 (1,000) | **+8.50 ± 1.82** | **+9.17** | **63.2%** (`346:162` Gins) | — |
| **Alec Shelley `v10-nobook`** (pure PF + 2-ply, no OK books) | [`AlecShelley/gin-rummy-bot`](https://github.com/AlecShelley/gin-rummy-bot) | 250 (500) | **+9.16 ± 2.37** | **+7.58** | **66.5%** (`177:90` Gins) | — |
| **AIIDE-2026 `GoldStandardAgent`** | [`Nikelroid/adversarial-coevolution`](https://github.com/Nikelroid/adversarial-coevolution) ([arXiv:2607.06854](https://arxiv.org/abs/2607.06854)) | 250 (500) | **+7.21 ± 2.40** | **+5.88** | **52.8%** (`59:1` UC) | **74.5%** (`149–51`, sweeps `53–4`) |
| **Alec Shelley `FastTeacher`** | [`AlecShelley/gin-rummy-bot`](https://github.com/AlecShelley/gin-rummy-bot) | 250 (500) | **+14.44 ± 2.50** | **+11.34** | **77.0%** (`229:91` Gins) | **87.5%** (`175–25`, sweeps `76–1`) |
| **RLCard `GinRummyNoviceRuleAgent`** | [`datamllab/rlcard`](https://github.com/datamllab/rlcard) | 250 (500) | **+20.21 ± 2.10** | **+18.87** | **70.5%** (`137:1` Gins) | **98.0%** (`196–4`, sweeps `96–0`) |

- Pooled across all **1,500 paired hands** vs. Alec Shelley's `v10`: **`+8.72 ± 1.45` pts/hand** (`z = +11.80`), **`64.3%`** decisive hands, **`523 : 252` Gins (`2.08×`)**, **`60 : 34` Undercuts (`1.76×`)**.

### 2. Head-to-Head inside [`jdh8/gin-rummy-engine`](https://github.com/jdh8/gin-rummy-engine) (`--rules eaai --alternate-dealer`, 100-pt Mirrored Matches)

| Candidate | Unseen Opponent (`jdh8` engine) | Mirrored Games | Win Rate (95% Pair-Cluster CI) | Raw Pts/Game Margin | Pair Sweeps | Paired `z` |
|---|---|---:|---:|---:|---:|---:|
| Original House (`makeBot`) | `jdh8 mc:512` | 1,000 (seeds 7+8) | 55.6% (`52.8–58.4%`) | +9.32 | 133 – 77 | +3.92 |
| Apex-v1 (non-neural Tier 1) | `jdh8 mc:512` | 500 (seed 7) | 57.8% (`53.6–62.0%`) | +12.65 | 81 – 42 | +3.60 |
| **Tier 3 2× Neural Ensemble** | **`jdh8 mc:512`** | **1,000 (seeds 7+8)** | **63.9%** (`60.9–66.9%`) | **+21.99** (2.36× House) | **201 – 62** | **+9.27** |
| `jdh8 mc:512` (`jdh8` README ref) | `marjj-v5-surrogate` | 12,000 | 53.6% (`52.7–54.4%`) | — | — | — |
| Original House (`makeBot`) | `marjj-v5-surrogate` | 500 (seed 7) | 64.4% (`60.5–68.3%`) | +21.20 | 95 – 23 | +7.29 |
| **Tier 3 2× Neural Ensemble** | **`marjj-v5-surrogate`** | **500 (seed 7)** | **73.4%** (`69.7–77.1%`) | **+36.53** | **131 – 14** | **+12.29** |
| **Tier 3 2× Neural Ensemble** | **`eaai` (`SimpleGinRummyPlayer`)** | **500 (seed 7)** | **75.2%** (`71.6–78.8%`) | **+37.70** | **136 – 10** | **+13.84** |
| **Tier 3 2× Neural Ensemble** | **`gold-paper`** | **500 (seed 7)** | **81.4%** (`78.2–84.6%`) | **+51.60** | **161 – 4** | **+19.23** |
| **Tier 3 2× Neural Ensemble** | **`jdh8 greedy` (`HeuristicBot`)** | **500 (seed 7)** | **85.2%** (`82.2–88.2%`) | **+60.84** | **179 – 3** | **+23.04** |

- Non-overlapping lift over Original House on unseen bots: **+8.3 pp** vs. `mc:512` (`z = +3.99`, `p < 0.0001`) and **+9.0 pp** vs. `marjj-v5-surrogate` (`z = +3.28`, `p = 0.001`).

---

## Internal Head-to-Head Tournament Benchmarks (Matches to 100)

| Matchup | Matches (to 100) | Match Win Rate | Hands | Avg Net Pts / Hand | Gins (Us : Opp) | Undercuts Won |
|---|---:|---:|---:|---:|---:|---:|
| **Tier 3 Ensemble** vs Baseline (JS) | **227 – 61** | **78.8%** | 1,736 | **+7.54 ± 0.72** (`z = +10.48`) | 300 : 34 | 205 : 5 |
| **Tier 3 Ensemble** vs PLUS Policy (JS) | **206 – 82** | **71.5%** | 1,602 | **+6.57 ± 0.80** (`z = +8.20`) | 465 : 147 | 72 : 5 |
| **Tier 3 Ensemble** vs Original House (`makeBot`, 860m combined) | **552 – 308** | **64.2%** | 4,448 | **+4.13 ± 0.53** (`z = +7.81`) | 1,401 : 988 | 105 : 96 |
| **Tier 3 Ensemble** vs Apex-v1 (Non-Neural Tier 1, 720m) | **408 – 312** | **56.7%** | 3,425 | **+2.64 ± 0.65** (`z = +4.08`) | 1,081 : 953 | 47 : 60 |

- **Live `localhost:8787` `grandmaster()` performance (Apple M5 Max, 18 cores + AMX):** **41.0 ms average** (`99 ms` p95, `103 ms` max) at **31,762 average worlds/move** with all 4 ensemble networks (3.73M parameters) active.

---

## Architecture

- **`src/nn.rs`** — Zero-dependency Residual SiLU MLP + AdamW + cosine LR + inverted residual dropout engine accelerated by **Apple AMX BLAS (`Accelerate.framework` `cblas_sgemm`)** on macOS and 8-wide SIMD-vectorized portable GEMM/GEMV for x86 AVX2 / ARM NEON / WebAssembly SIMD128.
- **`src/belief_net.rs`** — Sequence-Aware Neural Opponent Belief & Card-Danger Network (`BeliefNet`: `560 → 512 → 512 → 512 → 256 → 117`, **973,941 params per model**). Predicts 52 per-card opponent hold probabilities, 52 per-card meld danger probabilities, a 12-bin opponent deadwood distribution, and expected opponent deadwood strictly from public turn history.
- **`src/value_net.rs`** — Public-Belief Value & Second-Order Theory-of-Mind Network (`ApexValueNet`: `432 → 512 → 512 → 512 → 256 → 56`, **892,728 params per model**). Evaluates post-discard Public Belief States including second-order exposure of what the opponent can infer about our hand.
- **`models/` (2× Cross-Machine Neural Ensemble — 3,733,338 params total):**
  - `belief_apex.bin` + `value_apex.bin` — Trained on **Apple M5 Max** (18 cores + AMX BLAS): 480k bootstrap hands + 10 iterative ReBeL/CFR+ self-play generations.
  - `belief_ensemble_2.bin` + `value_ensemble_2.bin` — Independently trained on **NVIDIA RTX 4080 CUDA** (`scripts/train_cuda.py`): 650k bootstrap hands + 4 CUDA ReBeL self-play rounds (`wp_brier = 0.0121`, `hold_bce = 0.5016`). See [darksoul_training_report.md](darksoul_training_report.md).
- **`src/cards.rs`, `src/belief.rs`, `src/eval.rs`, `src/cfr.rs`, `src/endgame.rs`, `src/search.rs`** — 52-card `u64` bitboards, 8 KB L1 suit deadwood LUT, batch Radon-Nikodym neural belief alignment, dealer-aware Match Equity DP, Regularized CFR+ equilibrium refinement, exact wall-void endgame solver, and joint 2-ply `(Take -> Discard/Knock)` root search.
- **`src/coach.rs`** — **House Post-Mortem Mistake Analyzer** grading every non-forced human turn strictly from the player's true imperfect-information view.
- **`src/api.rs`, `src/wasm.rs`, `public/wasm-worker.js`** — Shared zero-dependency JSON API compiled both into the native HTTP server (`gin-server`) and into a 353 KB SIMD128 WebAssembly module for static browser hosting.

---

## Building & Deploying GitHub Pages

```bash
# Run unit tests & local benchmarks
cargo test --release
cargo run --release --bin gin-benchmark -- --full

# Build WASM and publish static site to the gh-pages branch
./scripts/deploy_pages.sh
```

## License

Released under the [MIT License](LICENSE). Card face SVGs by Adrian Kennard (public domain).
