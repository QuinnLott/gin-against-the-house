# Gin Against the House — Tier 3 ReBeL + CFR+ Grandmaster Edition

A localhost Gin Rummy web app powered by a **zero-dependency, multi-threaded native Rust Tier 3 Neural ReBeL + CFR+ solver** (`Apex House`, backed by a **3.73M-parameter dual-machine neural ensemble** trained across Apple M5 Max AMX & NVIDIA GeForce RTX 4080 CUDA) and a **real-time Post-Hand & Match Mistake Coach** ("House Post-Mortem").

The House never sees your cards. It operates **100% strictly on public imperfect information** (its own hand, the discard pile, and the public log of pickups, discards, and passes) and plays identically to the original Gin Rummy rules (Aces low, knock ≤ 10, Gin = +25 with no layoffs, undercut on `def_dw <= knocker_dw` = +25 + diff, void at stock ≤ 2, winner deals next, match to 100, optional manual meld arrangement).

## Quick Start

```bash
./start.sh
```

Then open **http://localhost:8787** in your browser.

To pick a different port:
```bash
PORT=9000 ./start.sh
```

## Tier 3 Dual-Machine Architecture

- **`src/nn.rs`** — Zero-dependency Residual SiLU MLP + AdamW + cosine LR + inverted residual dropout engine accelerated by **Apple AMX BLAS (`Accelerate.framework` `cblas_sgemm`, 1.15 TFLOP/s on M5 Max)** and 8-wide SIMD-vectorized portable GEMM/GEMV for x86 AVX2 / ARM NEON, using compact `GINNN001` binary checkpoints.
- **`src/belief_net.rs`** — Sequence-Aware Neural Opponent Belief & Card-Danger Network (`BeliefNet`: `560 → 512 → 512 → 512 → 256 → 117`, **973,941 params per model**). Predicts 52 per-card opponent hold probabilities, 52 per-card meld danger probabilities, a 12-bin opponent deadwood distribution, and expected opponent deadwood strictly from public turn history.
- **`src/value_net.rs`** — Public-Belief Value & Second-Order Theory-of-Mind Network (`ApexValueNet`: `432 → 512 → 512 → 512 → 256 → 56`, **892,728 params per model**). Evaluates post-discard Public Belief States (our hand, live outs, layoff vulnerability, neural opponent beliefs, and **second-order exposure** of what the opponent can infer about our hand).
- **`models/` (2× Cross-Machine Neural Ensemble — 3,733,338 params total):**
  - `models/belief_apex.bin` + `models/value_apex.bin` — Trained on **Apple M5 Max** (18 cores + AMX BLAS): 480,000 bootstrap hands + 10 iterative ReBeL/CFR+ self-play generations (`160,000` ReBeL hands, ~5.2M belief / ~2.1M value samples) with inverted residual dropout (`0.08`), unleaked tail validation, and best-checkpoint early stopping.
  - `models/belief_ensemble_2.bin` + `models/value_ensemble_2.bin` — Independently trained on **DarkSoul PC** (Intel i7-13700KF 24T + NVIDIA RTX 4080 CUDA via `scripts/train_cuda.py`): 650,000 bootstrap hands + 4 CUDA ReBeL self-play rounds (`64,000` ReBeL hands, `wp_brier = 0.0121`, `hold_bce = 0.5016`) with dropout (`0.15`), decoupled AdamW (`wd = 1e-2`), and unleaked early stopping. See [darksoul_training_report.md](darksoul_training_report.md).
- **`src/cards.rs`** — 52-card `u64` bitboards with an 8 KB compile-time `SUIT_DW[8192]` L1 LUT (~5–25 ns exact deadwood) and exact layoff defense (`defend_best_mask`).
- **`src/belief.rs`** — Calibrated Bayesian posterior sampler with exact batch **Radon-Nikodym importance-ratio alignment** (`align_worlds_to_neural_belief`) matching sampled worlds to `BeliefNet`'s deadwood posterior without double-counting, plus online match-level opponent profiling (`MatchOpponentProfile`).
- **`src/eval.rs`** — Dealer-aware backward-induction Match Equity DP table (`MatchEquity`, calibrated from 55,942 hands) and single-pass `O(n)` rollout policy incorporating live-out pairs/runs/gaps, triangles, meld-gap & 4-card-split vision, knock ballast, and stage-gated defensive safety.
- **`src/cfr.rs` & `src/endgame.rs`** — Variance-safe Regularized CFR+ equilibrium refinement + exact wall-void endgame solver (`stock <= 2`).
- **`src/search.rs`** — Multi-threaded Tier 3 Solver with joint 2-ply `(Take -> Discard/Knock)` root expansion, exact knock showdowns, single-pass batched AMX `ApexValueNet` evaluation (including exact 1-ply expected Stock value across all unseen cards), mean-centered zero-bias relative neural fusion in both Stage 1 & Stage 2, top-of-stock cyclic stratification, CRN paired evaluation, and adaptive deepening (**31,762 avg worlds/move in 41.0 ms avg / 103 ms max on M5 Max**).
- **`src/coach.rs`** — Parallel **House Post-Mortem Mistake Analyzer**: audits every non-forced human decision strictly from the player's true imperfect-information view, grades every turn (`best`, `good`, `inaccuracy`, `mistake`, `blunder`), diagnoses specific strategic leaks, and tracks cumulative Match Leaks.
- **`src/bin/server.rs`** — Zero-dependency HTTP/1.1 localhost server auto-loading the full Tier 3 ensemble and serving `public/`, `/api/health`, `/api/move`, and `/api/analyze-hand`.
- **`src/bin/train_tier3.rs`**, **`scripts/train_cuda.py`**, **`src/bin/benchmark.rs`**, **`src/bin/tune.rs`** — End-to-end AMX + CUDA ReBeL training, cross-machine arena, ablation, hyperparameter sweep, and tournament benchmark suite.

## Verified Head-to-Head Tournament Benchmarks (Full Matches to 100)

All benchmarks enforce identical rules and strict imperfect information on unseen random seeds with the deployed **Tier 3 2× Cross-Machine Ensemble** (`3.73M params`, Apple M5 Max + DarkSoul RTX 4080):

| Matchup | Matches (to 100) | Match Win Rate | Hands | Avg Net Pts / Hand | Gins (Us : Opp) | Undercuts Won |
|---|---:|---:|---:|---:|---:|---:|
| **Tier 3 Ensemble** vs Baseline (JS) | **227 – 61** | **78.8%** | 1,736 | **+7.54 ± 0.72** (`z = +10.48`) | 300 : 34 | 205 : 5 |
| **Tier 3 Ensemble** vs PLUS Policy (JS) | **206 – 82** | **71.5%** | 1,602 | **+6.57 ± 0.80** (`z = +8.20`) | 465 : 147 | 72 : 5 |
| **Tier 3 Ensemble** vs Original House (`makeBot`, 500m unseen) | **323 – 177** | **64.6%** | 2,583 | **+4.49 ± 0.69** (`z = +6.50`) | 815 : 572 | 57 : 50 |
| **Tier 3 Ensemble** vs Original House (`makeBot`, 360m heavy) | **229 – 131** | **63.6%** | 1,865 | **+3.63 ± 0.82** (`z = +4.42`) | 586 : 416 | 48 : 46 |
| **Tier 3 Ensemble** vs Original House (**860m combined**) | **552 – 308** | **64.2%** | **4,448** | **+4.13 ± 0.53** (`z = +7.81`) | **1,401 : 988** | **105 : 96** |
| **Tier 3 Ensemble** vs Apex-v1 (Non-Neural Tier 1, 720m) | **408 – 312** | **56.7%** | 3,425 | **+2.64 ± 0.65** (`z = +4.08`) | 1,081 : 953 | 47 : 60 |

- **Live `localhost:8787` `grandmaster()` performance (Apple M5 Max, 18 cores + AMX):** **41.0 ms average** (`99 ms` p95, `103 ms` max) at **31,762 average worlds/move** with all 4 ensemble networks (3.73M parameters) active.

Run benchmarks or train further generations anytime:
```bash
cargo run --release --bin gin-benchmark -- --full
cargo run --release --bin gin-train-tier3 -- --mode arena --gate-matches 360
```

## Credits

Original table design, rules core, and public-domain SVG card integration from *Gin Against the House*. Card faces by Adrian Kennard (public domain).
