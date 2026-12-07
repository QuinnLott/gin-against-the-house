# Gin Against the House — Apex Grandmaster Edition

A localhost Gin Rummy web app powered by a **zero-dependency, multi-threaded native Rust solver** (`Apex House`) and a **real-time Post-Hand & Match Mistake Coach** ("House Post-Mortem").

The House never sees your cards. It operates strictly on public information (its own hand, the discard pile, and the log of pickups, discards, and passes) and achieves superhuman play through bitboard acceleration, calibrated Bayesian opponent modeling, joint 2-ply `(Take -> Discard/Knock)` root search, exact layoff-aware knock showdowns, and tens of thousands of parallel posterior worlds per move.

## Quick Start

```bash
./start.sh
```

Then open **http://localhost:8787** in your browser.

To pick a different port:
```bash
PORT=9000 ./start.sh
```

## Architecture

- **`src/cards.rs`** — 52-card `u64` bitboard representation with an 8 KB compile-time `SUIT_DW[8192]` L1-cache lookup table for exact deadwood computation (~5–25 ns), optimal meld extraction, and exact layoff defense (`defend_best_mask`).
- **`src/belief.rs`** — Calibrated Bayesian opponent belief model:
  - Extracts known held cards, timed discards, and declined upcards.
  - Computes per-card posterior hold probabilities (`hold_prob[52]`) and card danger (`card_danger[52]`).
  - Samples multi-archetype opponent hands (`BalancedExpert`, `AggressiveKnocker`, `GinHunter`, `DefensiveMaster`) with calibrated no-knock survival conditioning and online match-level opponent adaptation.
- **`src/eval.rs`** — Dealer-aware backward-induction Match Equity DP table (`MatchEquity`, calibrated from 55,942 self-play hands) and single-pass `O(n)` rollout policy (`apex_rollout_action`) incorporating live-out pairs/runs/gaps, triangles, meld-gap & 4-card-split vision, knock ballast, and stage-gated defensive discard safety.
- **`src/search.rs`** — Multi-threaded (all CPU cores) Apex Solver:
  - **Joint 2-Ply Root Search** on `Draw` / `First` phases (evaluates every `(Take -> Discard/Knock)` plan jointly with exact showdowns).
  - **Exact Deterministic Showdowns** for all knock candidates with optimal defender layoffs (`defend_best_mask`).
  - **Top-of-Stock Cyclic Stratification** & **Common Random Numbers (CRN)** paired evaluation.
  - **Sequential Halving / Adaptive Deepening**: evaluates 18,000 to 54,000 Bayesian posterior worlds per move in ~15–250 ms across 18 CPU cores.
- **`src/coach.rs`** — Parallel **House Post-Mortem Mistake Analyzer**:
  - Audits every non-forced human decision strictly from the player's true imperfect-information view.
  - Classifies moves (`best`, `good`, `inaccuracy`, `mistake`, `blunder`), computes Hand Accuracy % and Match Equity / Expected Points lost, diagnoses specific strategic leaks (missed Gin, undercut traps, unsafe feeds, broken live outs, bad pickups, manual layout errors), and tracks cumulative leaks across the match.
- **`src/bin/server.rs`** — Multi-threaded zero-dependency HTTP/1.1 localhost server serving `public/` static assets plus `/api/health`, `/api/move`, and `/api/analyze-hand`.
- **`src/bin/benchmark.rs`** & **`src/bin/tune.rs`** — Multi-core head-to-head match tournament harness and self-play policy optimizer / posterior belief calibrator.

## Verified Head-to-Head Tournament Benchmarks (Full Matches to 100)

Evaluated with identical rules and strict imperfect information (tournament config; live localhost Grandmaster mode runs ~10×–30× more worlds per move):

| Matchup | Matches (to 100) | Match Win Rate | Hands | Avg Net Pts / Hand | Gins | Undercuts Won |
|---|---:|---:|---:|---:|---:|---:|
| **Apex House** vs Baseline (JS) | **97 – 23** | **80.8%** | 776 | **+7.27 ± 1.02** (z = +7.16) | 118 – 10 | 83 – 2 |
| **Apex House** vs PLUS Policy (JS) | **88 – 32** | **73.3%** | 680 | **+6.30 ± 1.21** (z = +5.22) | 185 – 65 | 22 – 3 |
| **Apex House** vs Original House (`makeBot`) | **164 – 124** | **56.9%** | 1,494 | **+1.73 ± 0.91** (z = +1.90) | 447 – 359 | 31 – 26 |

Run your own benchmarks or calibration anytime:
```bash
cargo run --release --bin gin-benchmark -- --quick
cargo run --release --bin gin-tune
```

## Credits

Original table design, rules core, and public-domain SVG card integration from *Gin Against the House*. Card faces by Adrian Kennard (public domain).
