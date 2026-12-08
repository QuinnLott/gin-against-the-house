# Tier 4 & External Benchmark Report

Every internal and external matchup below ran under **strict imperfect-information enforcement** (zero peeking at opponent hands or stock order), **paired seat-swapped deals**, and **bit-for-bit card/deadwood/pile-replay verification**.

All Tier 4 head-to-head tests evaluated the deployed **Tier 4 Causal `SeqBeliefNet` (`899,824` params) + World-Conditional `TwoTowerValueNet` (`429,103` params)** (`1,328,927` total parameters — **`1.36 MB` quantized Int8**, **`11×` smaller** than Tier 3's `14.93 MB` `3.73M`-param ensemble) at **`SearchConfig::tournament()`** depth (~1.5k worlds/move — matching browser WASM and ~18× shallower than localhost `grandmaster()`).

---

## 1. Tier 4 vs. Tier 3 Champion (`f009778`) — Internal Gated Progression

### A. Full Mirrored Matches Across All 4 Formats (`800` Matches, `6,256` Hands)

| Match Format | Mirrored Pairs (Matches) | Tier 4 vs. Tier 3 | Match Win % (95% Pair CI) | Paired `z` | Pair Sweeps | Avg Net `pts/hand` | Gins (T4 : T3) | Undercuts (T4 : T3) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **100-pt Standard** | 100 (200) | **118 – 82** | **59.0% ± 6.1%** | **+2.88** | 30 – 12 | **+2.81** (`904h`) | **247 : 219** | 19 : 22 |
| **250-pt Standard** | 100 (200) | **131 – 69** | **65.5% ± 6.3%** | **+4.79** | **41 – 10** | **+3.90** (`2,272h`) | **712 : 625** | **37 : 64** |
| **100-pt Oklahoma** | 100 (200) | **126 – 74** | **63.0% ± 5.7%** | **+4.49** | **33 – 7** | **+4.21** (`886h`) | **346 : 273** | 10 : 17 |
| **250-pt Oklahoma** | 100 (200) | **111 – 89** | **55.5% ± 5.7%** | **+1.88** | 23 – 12 | **+2.10** (`2,194h`) | **815 : 778** | **14 : 43** |
| **Pooled All 4 Formats** | **400 (800)** | **486 – 314** | **60.8%** | — | **127 – 41** | **+3.15** (`6,256h`) | **2,120 : 1,895** | **80 : 146** |

### B. Phase-by-Phase AIVAT Paired Single-Hand Gates (Zero-Bias Stock-Draw Control Variate)

| Phase / Gate | Matchup | Paired Hands | AIVAT (`beta=1.0`, 95% CI) | Raw Paired | AIVAT `z` | VR | Gins (A : B) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Gate 4A** (8 bug fixes + MCMC + Stock Expectimax) | 4A vs. Tier 3 Std | 1,000 | **+3.09 ± 1.45** | +2.90 | **+4.18** | 1.6× | — | Also `71–49` (`59.2%`, `z=+2.65`) in 250-pt Std |
| **Gate 4A** | 4A vs. Tier 3 OK | 1,000 | **+3.49 ± 1.62** | +3.18 | **+4.22** | 1.6× | — | +5.92 ± 1.62 (`z=+7.17`) vs. `Apex-v1` OK |
| **Gate 4B** (`SeqBeliefNet` + `MeldFactors` + exact `stock ≤ 4`) | 4B vs. Tier 3 Std (pooled) | 2,000 | **+2.38 ± 1.03** | +2.76 | **+4.54** | 1.6× | **583 : 429** | Half the belief params (`899K` vs. `1.95M`) |
| **Gate 4B** | 4B vs. Tier 3 OK (pooled) | 2,000 | **+3.05 ± 1.11** | +3.14 | **+5.39** | 1.6× | **740 : 600** | `stock ≤ 6` positive in 7/7 matchups (`p=0.0078`) |
| **Gate 4C** (`TwoTowerValueNet` Gen 4.2, `blend=0.45`) | **4C vs. 4B Std** | 1,000 | **+0.32 ± 1.49** | +0.02 | +0.41 | 1.71× | 237 : 236 | `4.2×` fewer value params (`429K` vs. `1.79M`); `stock≤6: +3.87` |
| **Gate 4C** | **4C vs. 4B OK** | 1,000 | **+0.68 ± 1.49** | +1.21 | +0.89 | 1.72× | 316 : 309 | `stock≤6: +3.00`, `UC 13:16` |
| **Gate 4C** | **4C vs. Tier 3 Std** | 1,000 | **+2.59 ± 1.57** | +1.26 | **+3.23** | 1.36× | **259 : 216** | `52.9%` decisive, `UC 17:28` |
| **Gate 4C** | **4C vs. Tier 3 OK** | 1,000 | **+1.73 ± 1.57** | +0.78 | **+2.16** | 1.55× | **328 : 313** | `51.8%` decisive, `UC 16:18` |
| **Gate 4C** | **4C vs. `Apex-v1` OK** | 1,000 | **+2.84 ± 1.63** | +1.44 | **+3.41** | 1.52× | **355 : 318** | `52.6%` decisive, **`UC 9:24`** |
| **Gate 4D** (Int8 Quantization `GINSB002 + GINTW002`) | **Q8 Int8 vs. F32 Std** | 1,000 | -0.67 ± 1.34 | -0.96 | -0.98 | 1.76× | 233 : 248 | `5.32 MB → 1.36 MB` (`3.91×` smaller) |
| **Gate 4D** | **Q8 Int8 vs. F32 OK** | 1,000 | +1.03 ± 1.42 | +0.62 | +1.42 | 1.56× | 318 : 305 | **Pooled 2,000h: `+0.18 ± 0.98` (`50.0%`, `977–978`)** |

### C. Belief Calibration (`SeqBeliefNet` 899K vs. Tier 3 2× `1.95M` Ensemble, `compare-belief 300`)

| Variant | Model | Net Hold Brier ↓ | Raw Danger Brier ↓ | Sampled-Worlds Hold Brier ↓ | `p(dw ≤ 10)` Brier ↓ | Sampled `p(dw ≤ 10)` Brier ↓ |
|---|---|---:|---:|---:|---:|---:|
| **Standard** | Tier 3 2× BeliefNet (`1.95M`) | 0.15848 | 0.11774 | 0.15920 | — | — |
| **Standard** | **Tier 4 `SeqBeliefNet` (`899K`)** | **0.15618** | **0.11306** | **0.15808** | — | **0.1618** (`32.2%` vs `31.6%` true) |
| **Oklahoma** | Tier 3 2× BeliefNet (`1.95M`) | 0.16108 | 0.11471 | — | 0.1871 | 0.1821 |
| **Oklahoma** | **Tier 4 `SeqBeliefNet` (`899K`)** | **0.15977** | **0.11212** | — | **0.1797** | **0.1783** |

### D. Oracle Ceiling & Adversarial Exploitability Suite

| Diagnostic Test | Paired Hands | AIVAT (`beta=1.0`, 95% CI) | Raw Paired | AIVAT `z` | Decisive Win % | Details |
|---|---:|---:|---:|---:|---:|---|
| **Hand-Oracle (peeking)** vs. Tier 4 | 600 | **+2.63 ± 1.90** | +1.35 | +2.71 | 51.8% (`299–278`) | Halved gap vs. 4A baseline (`+5.30 → +2.63`) |
| **Knock-Timing-Oracle** vs. Tier 4 | 600 | **+0.68 ± 1.57** | +2.01 | +0.84 | 54.6% (`322–268`) | Statistically indistinguishable from omniscient knock timing |
| **Tier 4** vs. `Pure-Gin-Camper` | 500 | **+11.66 ± 2.21** | +11.30 | **+10.36** | **72.8%** (`351–131`) | `Gins 240:110`, `UC 0:21` (0/3 exploited) |
| **Tier 4** vs. `Turbo-Knocker` | 500 | **+4.09 ± 1.67** | +4.38 | **+4.81** | 48.0% (`240–260`) | `Gins 64:11`, **`UC 59:2`** |
| **Tier 4** vs. `Belief-Poisoner` | 500 | **+13.74 ± 2.23** | +12.76 | **+12.08** | **67.4%** (`326–158`) | `Gins 201:49`, `stock≤6: +7.02` (`+2.82` over 4A!) |

### E. Live Latency & Payload Footprint

- **Localhost `grandmaster()` (Apple M5 Max, 18 cores + AMX BLAS):** **`55.1 ms` avg** (`134 ms` p95, `137 ms` max) at **`28,000` avg worlds/move** (`1,328,927` active Tier 4 params).
- **Browser Static Payload (GitHub Pages):** `gin_house.wasm` (`481,995` B) + `seq_belief_tier4.bin` (`916,561` B, `GINSB002`) + `two_tower_val_tier4.bin` (`443,658` B, `GINTW002`) = **`1.84 MB` total** (`1.36 MB` models — **`10.98×` smaller** than Tier 3's `14.93 MB` models).

---

## 2. Gauntlet inside [`jdh8/gin-rummy-engine`](https://github.com/jdh8/gin-rummy-engine) (`--rules eaai --alternate-dealer`)

### Protocol & Verification
- **Engine:** Chen-Pang He's native Rust `gin-rummy-engine` v0.3.1 using its official `--rules eaai --alternate-dealer` mirrored-pair protocol (`seeds 7` and `8`, matching `jdh8/README.md`).
- **Strict Hygiene & Zero Home-Field Edge:** Wrapped via `jdh8`'s `Strategy` trait over `&View` only; verified 5,000/5,000 random deadwood solves (0 mismatches) and asserted full pile/`opponent_known`/`opponent_shed` invariants on every turn across all games.

| Candidate | Opponent (`jdh8` engine) | Mirrored Games | Win % (95% Pair-Cluster CI) | Raw Pts/Game Margin | Pair Sweeps | Paired `z` | Gins (Us : Opp) | Undercuts Won |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original House (`makeBot`) | `jdh8 mc:512` | 1,000 (seeds 7+8) | 55.6% (`52.8–58.4%`) | +9.32 | 133 – 77 | +3.92 | 1,529 : 1,347 | 309 : 122 |
| Apex-v1 (non-neural Tier 1) | `jdh8 mc:512` | 500 (seed 7) | 57.8% (`53.6–62.0%`) | +12.65 | 81 – 42 | +3.60 | 778 : 547 | 143 : 58 |
| Tier 3 2× Neural Ensemble | `jdh8 mc:512` | 1,000 (seeds 7+8) | 63.9% (`60.9–66.9%`) | +21.99 | 201 – 62 | +9.27 | 1,538 : 1,004 | 253 : 92 |
| **Tier 4 (`SeqBelief + TwoTower`)** | **`jdh8 mc:512`** | **2,000 (seeds 7+8)** | **67.05%** (`65.1–69.0%`) | **+27.63** (`2.96×` House) | **428 – 87** | **+17.07** | **3,114 : 1,878** | **487 : 322** |
| `jdh8 mc:512` (`jdh8` README ref) | `marjj-v5-surrogate` | 12,000 | 53.6% (`52.7–54.4%`) | — | — | — | — | — |
| Original House (`makeBot`) | `marjj-v5-surrogate` | 500 (seed 7) | 64.4% (`60.5–68.3%`) | +21.20 | 95 – 23 | +7.29 | 953 : 701 | 4 : 93 |
| Tier 3 2× Neural Ensemble | `marjj-v5-surrogate` | 500 (seed 7) | 73.4% (`69.7–77.1%`) | +36.53 | 131 – 14 | +12.29 | 1,016 : 539 | 2 : 68 |
| **Tier 4 (`SeqBelief + TwoTower`)** | **`marjj-v5-surrogate`** | **1,000 (seed 7)** | **76.0%** (`73.6–78.4%`) | **+42.94** | **275 – 15** | **+20.88** | **2,080 : 962** | 1 : 182 |
| Tier 3 2× Neural Ensemble | `eaai` (`SimpleGinRummyPlayer`) | 500 (seed 7) | 75.2% (`71.6–78.8%`) | +37.70 | 136 – 10 | +13.84 | 497 : 68 | 370 : 11 |
| Tier 3 2× Neural Ensemble | `gold-paper` | 500 (seed 7) | 81.4% (`78.2–84.6%`) | +51.60 | 161 – 4 | +19.23 | 456 : 32 | 526 : 6 |
| Tier 3 2× Neural Ensemble | `jdh8 greedy` (`HeuristicBot`) | 500 (seed 7) | 85.2% (`82.2–88.2%`) | +60.84 | 179 – 3 | +23.04 | 936 : 339 | 174 : 64 |

- **Tier 4 lift over Tier 3 on unseen external Rust bots:** **`+3.15 pp` / `+5.64` raw pts/game** vs. `jdh8 mc:512` (`67.5%` on seed 7, `66.6%` on seed 8) and **`+2.60 pp` / `+6.41` raw pts/game** vs. `marjj-v5-surrogate`.

---

## 3. Gauntlet inside [`AlecShelley/gin-rummy-bot`](https://github.com/AlecShelley/gin-rummy-bot) (`sim.py` + `fullrules.py`)

### Protocol & Verification
- **Engine:** Alec Shelley's native Python kernel (`sim.py` + `fullrules.py`), running full rules (optimal joint defender melding + chained layoffs, adversarial knocker spread, Gin +25 with no layoffs, undercut on `def_dw <= knocker_dw` = `diff + 25`, dead hand = 0 at stock ≤ 2, real P1 → P2 → forced stock opening).
- **Both Standard AND Native Oklahoma:** Because Tier 4 natively generalizes both `SeqBeliefNet` and `TwoTowerValueNet` across arbitrary Oklahoma `knock_limit ∈ 0..=10` (including Ace = Gin-only), we benchmarked Tier 4 against Alec's `v10` champion in **both Standard Gin (`knock ≤ 10`) and Alec's own native Oklahoma home variant (`knock ≤ flip_value`)** with single-hand parity (`match_equity = false`, `score = [0, 0]`) and 0 pile-replay mismatches.

### A. Paired Single-Hand Differential (`pts/hand`)

| Candidate | Opponent | Ruleset | Paired Deals (Hands) | Net Pts / Hand (95% CI) | Paired `z` | Decisive Win % | Gins (Us : Opp) | Undercuts Won |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Tier 4** | **Alec Shelley `v10`** (`HomeV8Policy`, full champion) | **Oklahoma Gin** | **250 (500)** | **+9.92 ± 2.84** | **+6.86** | **65.5%** (`323–170`) | **245 : 106** | **12 : 10** |
| **Tier 4** | **Alec Shelley `v10`** (`HomeV8Policy`, full champion) | **Standard Gin** | **500 (1,000)** | **+7.81 ± 1.76** | **+8.68** | **61.9%** (`607–373`) | **356 : 158** | **32 : 24** |
| Tier 3 | Alec Shelley `v10` | Standard Gin | 500 (1,000) | +8.50 ± 1.82 | +9.17 | 63.2% (`628–366`) | 346 : 162 | 37 : 26 |
| Tier 3 | Alec Shelley `v10-nobook` | Standard Gin | 250 (500) | +9.16 ± 2.37 | +7.58 | 66.5% (`329–166`) | 177 : 90 | 23 : 8 |
| Tier 3 | AIIDE-2026 `GoldStandardAgent` ([arXiv:2607.06854](https://arxiv.org/abs/2607.06854)) | Standard Gin | 250 (500) | +7.21 ± 2.40 | +5.88 | 52.8% (`264–236`) | 85 : 5 | 59 : 1 |
| Tier 3 | Alec Shelley `FastTeacher` | Standard Gin | 250 (500) | +14.44 ± 2.50 | +11.34 | 77.0% (`375–112`) | 229 : 91 | 0 : 21 |
| Tier 3 | RLCard `GinRummyNoviceRuleAgent` | Standard Gin | 250 (500) | +20.21 ± 2.10 | +18.87 | 70.5% (`351–147`) | 137 : 1 | 51 : 3 |

### B. Archived Tier 3 Full 100-Point Mirrored Matches inside `sim.py` + `fullrules.py`

| Opponent | Mirrored Pairs (Matches) | Match Win % (95% Pair-Cluster CI) | Raw Pts/Game Margin | Pair Sweeps | Paired `z` | Gins (Tier 3 : Opp) | Undercuts Won |
|---|---:|---:|---:|---:|---:|---:|---:|
| **AIIDE-2026 `GoldStandardAgent`** | 100 (200) | **74.5%** (`68.8–80.2%`) | **+44.45** (`98.50` vs `54.05`) | **53 – 4** | **+8.49** | **175 : 13** | **187 : 2** |
| **Alec Shelley `FastTeacher`** | 100 (200) | **87.5%** (`83.0–92.0%`) | **+66.66** (`107.24` vs `40.59`) | **76 – 1** | **+16.38** | **474 : 191** | 0 : 34 |
| **RLCard `GinRummyNoviceRuleAgent`** | 100 (200) | **98.0%** (`96.1–99.9%`) | **+92.84** (`115.47` vs `22.62`) | **96 – 0** | **+48.74** | **250 : 7** | **115 : 3** |

---

## 4. Internal Regression Benchmarks (`gin-benchmark`, 100-Point Matches)

| Matchup | Matches (to 100) | Match Win Rate | Hands | Avg Net Pts / Hand | Gins (Us : Opp) | Undercuts Won |
|---|---:|---:|---:|---:|---:|---:|
| **Tier 4 (Int8)** vs Original House (`makeBot`, quick verify) | **173 – 115** | **60.1%** | 1,506 | **+3.06 ± 0.91** (`z = +3.39`) | **427 : 304** | 28 : 38 |
| Tier 3 Ensemble vs Baseline (JS) | 227 – 61 | 78.8% | 1,736 | +7.54 ± 0.72 (`z = +10.48`) | 300 : 34 | 205 : 5 |
| Tier 3 Ensemble vs PLUS Policy (JS) | 206 – 82 | 71.5% | 1,602 | +6.57 ± 0.80 (`z = +8.20`) | 465 : 147 | 72 : 5 |
| Tier 3 Ensemble vs Original House (`makeBot`, 860m) | 552 – 308 | 64.2% | 4,448 | +4.13 ± 0.53 (`z = +7.81`) | 1,401 : 988 | 105 : 96 |
| Tier 3 Ensemble vs Apex-v1 (Non-Neural Tier 1, 720m) | 408 – 312 | 56.7% | 3,425 | +2.64 ± 0.65 (`z = +4.08`) | 1,081 : 953 | 47 : 60 |
