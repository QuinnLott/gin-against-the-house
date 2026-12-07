# DarkSoul PC — Tier 3 Gin Rummy ReBeL / Deep CFR Training Report (Rounds 0–4)

## Campaign Setup
- **Machine:** DarkSoul PC — Intel Core i7-13700KF (24 threads) + NVIDIA GeForce RTX 4080 (16 GB VRAM, shared cleanly alongside running host workloads; `--batch 2048` kept VRAM < 500 MB)
- **Runtime:** `D:\RGBMoCap\runtime_gemx\c4e5b70faca3-f637e126\Scripts\python.exe` (PyTorch `2.10.0+cu128`, NumPy `2.5.4`, TF32 enabled)
- **Base Commit / Branch:** `520fe70` (`main`) -> `darksoul-tier3`
- **Final Promoted Models (Round 4 Champion, `GINNN001` binary format):**
  - `models/belief_darksoul.bin`: `[560, 512, 512, 512, 256, 117]` — **973,941 params** (3,895,821 bytes)
  - `models/value_darksoul.bin`: `[432, 512, 512, 512, 256, 56]` — **892,728 params** (3,570,969 bytes)
- **Total Training Data Generated:** 650,000 bootstrap hands (`data_r0` 400k + `data_r0v` 250k) + 64,000 ReBeL / CFR+ self-play hands across Rounds 1–4 (`16,000` hands/round -> `2,160,856` ReBeL belief samples & `932,038` ReBeL value/policy samples).
- **Round 5 Handoff:** Stopped Round 5 cleanly at 06:43 local time per coordinator handoff ahead of the 09:00 Cross-Machine Grand Championship & Ensemble Final on M5 Max.

---

## Engineering Fixes Applied During Campaign

1. **Fixed Train/Val Same-Hand Leakage & Overfitting in `scripts/train_cuda.py` (committed):**
   - The initial Round 0 run exposed severe hand-memorization overfitting (`train wp_brier=0.0174` vs truly unseen `0.0460`; truly unseen `BeliefNet bin_ce=1.6847`) caused by shuffling individual turns before train/val splitting (leaking same-hand samples across train and val), zero dropout, weak `weight_decay=1e-4`, and saving the final epoch (ep 14) instead of the best validation epoch. That pre-fix checkpoint scored `140-148 (48.6%, -0.81±0.92 pts/h)` vs Original House and `115-173 (39.9%, -4.19±1.05 pts/h, z=-3.97)` vs Apex-v1.
   - Fixed with: (a) contiguous per-file tail validation holdout with a 64-sample guard gap (`split_unleaked_blocks`), (b) hidden-layer dropout (`0.15`, training-only so `GINNN001` inference format is 100% unchanged), (c) decoupled AdamW weight decay (`1e-2` on weight matrices only), (d) best-validation checkpoint saving, and (e) 200k-sample chunked dataset loading (halving peak host RAM).
   - Immediately lifted Round 0 Gatekeeper by **+16.0% match WR / +5.16 pts/h** vs Original House (`64.6%, +4.35±0.87, z=+5.02`) and **+11.1% WR / +4.55 pts/h** vs Apex-v1 (`51.0%, +0.36±0.95`).
2. **Accelerated Portable CPU Inference in `src/nn.rs` (committed):**
   - Added 8-wide SIMD-friendly lane accumulators in `forward_one` and the non-macOS `sgemm` `!trans_a && trans_b` path used by `forward_batch_infer` (`cargo test --release` passes `verify_amx_forward_and_backprop_gradients` and reproduces bit-identical Gatekeeper scores).
3. **Upstream Bug Note — `src/bin/train_tier3.rs:823` (NOT committed on `darksoul-tier3` to avoid merge conflicts with M5 Max):**
   - In `run_gatekeeper`, when a mutual discard-take loop hits `guard == 200`, `g.result` is `None` and `let r = g.result.unwrap();` panics. Locally guarded as `let Some(r) = g.result else { continue; };` (treating deadlocked hands as `Void` redeals, matching `src/search.rs:565`) during Gatekeeper runs, then reverted before committing so only the requested 5 files appear on this branch.

---

## Validation Metrics by Round

> Note: Rounds 1–2 mix bootstrap (`Phase::Disc`-only) with ReBeL (`Phase::Draw | Phase::Disc`), and Rounds 3–4 train on the pure 3-round ReBeL sliding window (including early `Draw` turns with higher opponent deadwood uncertainty for `BeliefNet`, and lower-variance TD(lambda) ReBeL targets for `ValueNet`).

| Round | Status | Data Window | LR | BeliefNet (Best Ep) | ValueNet (Best Ep) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| R0 (pre-fix) | Discarded | `r0` / `r0v` | `1.4e-3` / `1.2e-3` | ep 14/14: unseen `bin_ce=1.6847`, `dw_mae=8.15` | ep 14/14: unseen `wp_brier=0.0460`, `pts_mae=22.55` |
| **R0** | **Promoted** | `r0` (2.68M) / `r0v` (1.55M) | `1.4e-3` / `1.2e-3` | **ep 13/14**: `val=1.7336`, `hold=0.4989`, `dang=0.3364`, `bin_ce=1.5107`, `dw_mae=8.09` | **ep 4/14**: `val=1.1122`, `wp_brier=0.0351`, `pts_mae=21.52` |
| **R1** | **Promoted** | `r0`+`r1` (3.24M) / `r0v`+`r1` (1.79M) | `6.00e-4` | **ep 2/8**: `val=1.7947`, `hold=0.5021`, `dang=0.3400`, `bin_ce=1.5924`, `dw_mae=8.73` | **ep 3/8**: `val=1.1124`, `wp_brier=0.0320`, `pts_mae=20.47` |
| R2 | Rejected (kept R1; `r2` retained) | `r0`+`r1`+`r2` (3.78M) / `r0v`+`r1`+`r2` (2.03M) | `5.28e-4` | **ep 2/8**: `val=1.8207`, `hold=0.5027`, `dang=0.3417`, `bin_ce=1.6276`, `dw_mae=9.08` | **ep 2/8**: `val=1.1076`, `wp_brier=0.0298`, `pts_mae=19.82` |
| **R3** | **Promoted** | `r1`+`r2`+`r3` (1.64M / 707k) | `4.6464e-4` | **ep 1/8**: `val=1.9441`, `hold=0.5034`, `dang=0.3501`, `bin_ce=1.7978`, `dw_mae=10.79` | **ep 1/8**: `val=1.0697`, `wp_brier=0.0121`, `pts_mae=13.65` |
| **R4** | **Promoted (Final)** | `r2`+`r3`+`r4` (1.61M / 692k) | `4.0888e-4` | **ep 1/8**: `val=1.9410`, `hold=0.5016`, `dang=0.3526`, `bin_ce=1.7916`, `dw_mae=11.04` | **ep 1/8**: `val=1.0733`, `wp_brier=0.0121`, `pts_mae=13.87` |

---

## Gatekeeper Progression (288 Full 100-Point Matches Each)

### vs Original House (`makeBot`)
| Round | Decision | Matches (WR%) | Hands | Net pts/hand (z) | Gins (Us:Opp) | Undercuts (Us:Opp) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| R0 (pre-fix) | Discarded | 140-148 (48.6%) | 1,483 | `-0.81±0.92` (`z=-0.88`) | 416 : 362 | 30 : 20 |
| **R0** | **Promoted** | **186-102 (64.6%)** | 1,541 | **`+4.35±0.87` (`z=+5.02`)** | 475 : 319 | 34 : 23 |
| **R1** | **Promoted** | **179-109 (62.2%)** | 1,556 | **`+3.05±0.88` (`z=+3.47`)** | 479 : 359 | 29 : 19 |
| R2 | Rejected | 170-118 (59.0%) | 1,472 | `+2.01±0.93` (`z=+2.16`) | 453 : 345 | 32 : 29 |
| **R3** | **Promoted** | **173-115 (60.1%)** | 1,473 | **`+3.33±0.93` (`z=+3.58`)** | 446 : 327 | 35 : 26 |
| **R4** | **Promoted (Final)** | **169-119 (58.7%)** | 1,494 | **`+2.71±0.92` (`z=+2.93`)** | **463 : 333** | 27 : 40 |

### vs Apex-v1 (Non-Neural Tier 1 Baseline)
| Round | Decision | Matches (WR%) | Hands | Net pts/hand (z) | Gins (Us:Opp) | Undercuts (Us:Opp) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| R0 (pre-fix) | Discarded | 115-173 (39.9%) | 1,345 | `-4.19±1.05` (`z=-3.97`) | 349 : 439 | 16 : 18 |
| **R0** | **Promoted** | 147-141 (51.0%) | 1,468 | `+0.36±0.95` (`z=+0.38`) | 391 : 424 | 30 : 26 |
| **R1** | **Promoted** | 156-132 (54.2%) | 1,447 | `+1.75±0.98` (`z=+1.79`) | 421 : 395 | 24 : 23 |
| R2 | Rejected | 160-128 (55.6%) | 1,377 | `+1.42±1.05` (`z=+1.34`) | 439 : 393 | 20 : 20 |
| **R3** | **Promoted** | 159-129 (55.2%) | 1,378 | `+1.77±1.01` (`z=+1.75`) | 417 : 377 | 34 : 21 |
| **R4** | **Promoted (Final)** | **159-129 (55.2%)** | 1,380 | **`+1.95±1.04` (`z=+1.87`)** | 404 : 402 | 21 : 25 |

---

## Final Champion Summary (Round 4 — `models/belief_darksoul.bin` & `models/value_darksoul.bin`)
- **vs Original House (288 matches, 1,494 hands):** `169-119 (58.7%) | +2.71±0.92 pts/h (z=+2.93) | Gins 463:333 (+130) | UC 27:40`
- **vs Apex-v1 non-neural (288 matches, 1,380 hands):** `159-129 (55.2%) | +1.95±1.04 pts/h (z=+1.87) | Gins 404:402 | UC 21:25`
- **ReBeL Value Calibration:** `wp_brier = 0.0121` on unleaked self-play holdout; `BeliefNet` reached its best ReBeL holdout loss (`val=1.9410`, `hold_bce=0.5016`, `bin_ce=1.7916`) in Round 4.
- Ready for M5 Max pull & Cross-Machine Grand Championship / Ensemble Final.
