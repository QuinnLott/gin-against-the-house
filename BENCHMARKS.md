# External & Internal Benchmark Report

Every external matchup below ran **inside the opponent's own native game engine** with **strict imperfect-information enforcement** (zero peeking at opponent hands or stock order), **bit-for-bit card & deadwood parity verification**, and **paired seat-swapped deals** so card luck cancels out.

All external tests evaluated the deployed **Tier 3 2× Cross-Machine Neural Ensemble** (`3,733,338` parameters — Apple M5 Max AMX + NVIDIA RTX 4080 CUDA) at **`SearchConfig::tournament()`** depth (~1.5k worlds/move — matching the browser WASM config and ~18× shallower than localhost `grandmaster()`). None of these opponents were ever played or seen during training.

---

## 1. Gauntlet inside [`AlecShelley/gin-rummy-bot`](https://github.com/AlecShelley/gin-rummy-bot) (`sim.py` + `fullrules.py`)

### Protocol & Fairness Disclosure
- **Engine:** Alec Shelley's native Python kernel (`sim.py` + `fullrules.py`), running full rules (optimal joint defender melding + chained layoffs, adversarial knocker spread, Gin +25 with no layoffs, undercut on `def_dw <= knocker_dw` = `diff + 25`, dead hand = 0 at stock ≤ 2, 10+10+flip with real P1 → P2 → forced stock opening).
- **Ruleset Note (Standard vs. Oklahoma):** Alec Shelley's repository defaults to an Oklahoma "home variant" (`knock_limit = flip_value`), whereas our Tier 3 engine plays **Standard Gin Rummy (`knock_limit = 10`)**. Both engines natively support Standard Gin Rummy (`game.settings.going_out_deadwood_count = 10` — which Alec's `HomeV8Policy` reads dynamically for both its 256-particle filter and its rollout opponent model). Because Alec's `v10` opening/turn-2 books were empirically tuned on Oklahoma flips, we tested Alec's champion **both with (`alec-v10`) and without (`alec-v10-nobook`) his opening/turn-2 books** to guarantee zero handicap.
- **Single-Hand Parity:** Because Alec Shelley's bot optimizes pure single-hand GTO points/hand (no match-score table), all single-hand paired tests disabled Tier 3's match-equity DP (`singleHand: true`, `score = [0, 0]`) so both bots optimized the exact same single-hand objective.
- **Verification:** Confirmed 52/52 bit-for-bit card ID and pip-value identity, legal knocks 1..10, and asserted exact public discard-pile replay invariants on every single turn across all hands (0 mismatches).

### A. Paired Single-Hand Differential (Alec Shelley's Primary Metric: `pts/hand`)

| Opponent | Repo / Paper | Paired Deals (Hands) | Net Pts / Hand (95% CI) | Paired `z` | Decisive Hand Win % | Gins (Tier 3 : Opp) | Undercuts Won |
|---|---|---:|---:|---:|---:|---:|---:|
| **Alec Shelley `v10`** (`HomeV8Policy`, full champion) | [`AlecShelley/gin-rummy-bot`](https://github.com/AlecShelley/gin-rummy-bot) | 500 (1,000) | **+8.50 ± 1.82** | **+9.17** | **63.2%** (`628–366`) | **346 : 162** | **37 : 26** |
| **Alec Shelley `v10-nobook`** (pure PF + 2-ply, no OK books) | [`AlecShelley/gin-rummy-bot`](https://github.com/AlecShelley/gin-rummy-bot) | 250 (500) | **+9.16 ± 2.37** | **+7.58** | **66.5%** (`329–166`) | **177 : 90** | **23 : 8** |
| **AIIDE-2026 `GoldStandardAgent`** | [`Nikelroid/adversarial-coevolution`](https://github.com/Nikelroid/adversarial-coevolution) ([arXiv:2607.06854](https://arxiv.org/abs/2607.06854)) | 250 (500) | **+7.21 ± 2.40** | **+5.88** | **52.8%** (`264–236`) | **85 : 5** | **59 : 1** |
| **Alec Shelley `FastTeacher`** (`StrongTeacher` port) | [`AlecShelley/gin-rummy-bot`](https://github.com/AlecShelley/gin-rummy-bot) | 250 (500) | **+14.44 ± 2.50** | **+11.34** | **77.0%** (`375–112`) | **229 : 91** | 0 : 21 |
| **RLCard `GinRummyNoviceRuleAgent`** | [`datamllab/rlcard`](https://github.com/datamllab/rlcard) | 250 (500) | **+20.21 ± 2.10** | **+18.87** | **70.5%** (`351–147`) | **137 : 1** | **51 : 3** |

- Pooled across all **1,500 paired hands** vs. Alec Shelley's `v10` (`v10` + `v10-nobook`): **`+8.72 ± 1.45` pts/hand** (`z = +11.80`), **`64.3%`** decisive hands (`957–532`), **`523 : 252` Gins (`2.08×`)**, **`60 : 34` Undercuts (`1.76×`)**.
- Alec's opening/turn-2 books helped his bot slightly at `knock <= 10` (`+8.50` vs. `+9.16`), confirming `alec-v10` was his stronger configuration under standard rules.

### B. Full 100-Point Mirrored Matches inside `sim.py` + `fullrules.py`

| Opponent | Mirrored Pairs (Matches) | Match Win % (95% Pair-Cluster CI) | Raw Pts/Game Margin | Pair Sweeps | Paired `z` | Gins (Tier 3 : Opp) | Undercuts Won |
|---|---:|---:|---:|---:|---:|---:|---:|
| **AIIDE-2026 `GoldStandardAgent`** | 100 (200) | **74.5%** (`68.8–80.2%`) | **+44.45** (`98.50` vs `54.05`) | **53 – 4** | **+8.49** | **175 : 13** | **187 : 2** |
| **Alec Shelley `FastTeacher`** | 100 (200) | **87.5%** (`83.0–92.0%`) | **+66.66** (`107.24` vs `40.59`) | **76 – 1** | **+16.38** | **474 : 191** | 0 : 34 |
| **RLCard `GinRummyNoviceRuleAgent`** | 100 (200) | **98.0%** (`96.1–99.9%`) | **+92.84** (`115.47` vs `22.62`) | **96 – 0** | **+48.74** | **250 : 7** | **115 : 3** |

---

## 2. Gauntlet inside [`jdh8/gin-rummy-engine`](https://github.com/jdh8/gin-rummy-engine) (`--rules eaai --alternate-dealer`)

### Protocol & Verification
- **Engine:** Chen-Pang He's native Rust `gin-rummy-engine` v0.3.1 using its official `--rules eaai --alternate-dealer` mirrored-pair protocol (`seeds 7` and `8`, matching `jdh8/README.md`).
- **Strict Hygiene & Zero Home-Field Edge:** Wrapped via `jdh8`'s `Strategy` trait over `&View` only; verified 5,000 random deadwood solves (0 mismatches) and asserted full pile/`opponent_known`/`opponent_shed` log invariants on every turn across all ~26,000 hands. All adapted bots used `jdh8`'s own `greedy_layoff`, no cross-hand knock-profile history, and `jdh8`'s alternating-dealer protocol (even though our Match Equity DP was built for winner-deals).

| Candidate | Opponent (`jdh8` engine) | Mirrored Games | Win % (95% Pair-Cluster CI) | Raw Pts/Game Margin | Pair Sweeps | Paired `z` | Gins (Us : Opp) | Undercuts Won |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original House (`makeBot`) | `jdh8 mc:512` | 1,000 (seeds 7+8) | 55.6% (`52.8–58.4%`) | +9.32 | 133 – 77 | +3.92 | 1,529 : 1,347 | 309 : 122 |
| Apex-v1 (non-neural Tier 1) | `jdh8 mc:512` | 500 (seed 7) | 57.8% (`53.6–62.0%`) | +12.65 | 81 – 42 | +3.60 | 778 : 547 | 143 : 58 |
| **Tier 3 2× Neural Ensemble** | **`jdh8 mc:512`** | **1,000 (seeds 7+8)** | **63.9%** (`60.9–66.9%`) | **+21.99** (2.36× House) | **201 – 62** | **+9.27** | **1,538 : 1,004** | **253 : 92** |
| `jdh8 mc:512` (`jdh8` README ref) | `marjj-v5-surrogate` | 12,000 | 53.6% (`52.7–54.4%`) | — | — | — | — | — |
| Original House (`makeBot`) | `marjj-v5-surrogate` | 500 (seed 7) | 64.4% (`60.5–68.3%`) | +21.20 | 95 – 23 | +7.29 | 953 : 701 | 4 : 93 |
| **Tier 3 2× Neural Ensemble** | **`marjj-v5-surrogate`** | **500 (seed 7)** | **73.4%** (`69.7–77.1%`) | **+36.53** | **131 – 14** | **+12.29** | **1,016 : 539** | 2 : 68 |
| **Tier 3 2× Neural Ensemble** | **`eaai` (`SimpleGinRummyPlayer`)** | **500 (seed 7)** | **75.2%** (`71.6–78.8%`) | **+37.70** | **136 – 10** | **+13.84** | **497 : 68** | **370 : 11** |
| **Tier 3 2× Neural Ensemble** | **`gold-paper`** | **500 (seed 7)** | **81.4%** (`78.2–84.6%`) | **+51.60** | **161 – 4** | **+19.23** | **456 : 32** | **526 : 6** |
| **Tier 3 2× Neural Ensemble** | **`jdh8 greedy` (`HeuristicBot`)** | **500 (seed 7)** | **85.2%** (`82.2–88.2%`) | **+60.84** | **179 – 3** | **+23.04** | **936 : 339** | **174 : 64** |

- **Non-overlapping lift over Original House on unseen opponents:** `+8.3 pp` vs. `jdh8 mc:512` (`z = +3.99`, `p < 0.0001`) and `+9.0 pp` vs. `marjj-v5-surrogate` (`z = +3.28`, `p = 0.001`), proving Tier 3's gains are genuine out-of-distribution Gin Rummy strength rather than House-specific overfitting.

---

## 3. Internal Benchmarks (Full 100-Point Matches, `gin-benchmark`)

| Matchup | Matches (to 100) | Match Win Rate | Hands | Avg Net Pts / Hand | Gins (Us : Opp) | Undercuts Won |
|---|---:|---:|---:|---:|---:|---:|
| **Tier 3 Ensemble** vs Baseline (JS) | **227 – 61** | **78.8%** | 1,736 | **+7.54 ± 0.72** (`z = +10.48`) | 300 : 34 | 205 : 5 |
| **Tier 3 Ensemble** vs PLUS Policy (JS) | **206 – 82** | **71.5%** | 1,602 | **+6.57 ± 0.80** (`z = +8.20`) | 465 : 147 | 72 : 5 |
| **Tier 3 Ensemble** vs Original House (`makeBot`, 860m combined) | **552 – 308** | **64.2%** | 4,448 | **+4.13 ± 0.53** (`z = +7.81`) | **1,401 : 988** | **105 : 96** |
| **Tier 3 Ensemble** vs Apex-v1 (Non-Neural Tier 1, 720m) | **408 – 312** | **56.7%** | 3,425 | **+2.64 ± 0.65** (`z = +4.08`) | 1,081 : 953 | 47 : 60 |
