#!/usr/bin/env python3
"""
Phase 4B CUDA GPU Trainer for Gin Against the House — SeqBeliefNet + 96-Meld Swap Pseudo-Likelihood.

Features:
  1. Exact 24x suit-permutation (S_4) symmetry augmentation on GPU on every training mini-batch!
  2. Causal GRU(60 -> 160) over chronological move history fused with variant-conditioned
     (knock_limit, target_score) static features -> Residual SiLU MLP [720 -> 512 -> 512 -> 256 -> 117].
  3. Unleaked contiguous per-file tail validation holdout (64-sample guard gap) with separate
     Standard vs Oklahoma calibration reports (Hold Brier, LogLoss bits, Danger Brier, DW MAE, p_le10 Brier).
  4. Exact pairwise swap pseudo-likelihood optimization on out-of-sample SeqBeliefNet logits
     for all 96 3-card melds (52 sets + 44 runs) + 2-card partials + behavioral penalties (59 floats).
  5. Exports compact zero-dep `GINSB001` binary checkpoint loadable directly by Rust & WASM.
  6. Stays safely under ~1.5 GB VRAM so host workloads on DarkSoul are never disturbed.
"""

import argparse
import itertools
import math
import os
import struct
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BELIEF_IN = 560
BELIEF_OUT = 117
MAX_SEQ_LEN = 32
SEQ_STEP_DIM = 60
DW_BINS = 12
MELD_FACTOR_FLOATS = 59

# Exact combinatorial log-prior of 10-card Gin deadwood bins (matching src/belief.rs)
LN_Q_PRIOR = np.array([
    -11.5129, -10.2320, -9.8265, -9.9443, -8.8739, -7.9984,
    -6.3078, -5.1613, -3.8687, -2.5492, -1.5165, -0.3955,
], dtype=np.float32)


def build_suit_perm_tables():
    """Precomputes all 24 S_4 suit-permutation lookup tables for exact equivariance."""
    perms = list(itertools.permutations(range(4)))  # 24 tuples
    card_fwd = np.zeros((24, 53), dtype=np.int64)   # old_card -> new_card (52 -> 52 pad)
    card_inv = np.zeros((24, 52), dtype=np.int64)   # new_card -> old_card (for gathering!)
    static_inv = np.zeros((24, BELIEF_IN), dtype=np.int64)

    for pi, perm in enumerate(perms):
        inv_perm = [0] * 4
        for s, ns in enumerate(perm):
            inv_perm[ns] = s
        for s in range(4):
            for r in range(13):
                c = s * 13 + r
                nc = perm[s] * 13 + r
                card_fwd[pi, c] = nc
                card_inv[pi, nc] = c
        card_fwd[pi, 52] = 52

        # Static 560-dim feature gather indices: x_perm[:, j] = x[:, static_inv[pi, j]]
        idx = np.arange(BELIEF_IN, dtype=np.int64)
        for blk in range(10):  # 10 blocks of 52 cards (0..520)
            off = blk * 52
            idx[off:off + 52] = off + card_inv[pi]
        # [520..552]: 32 suit-invariant scalars + 13 rank counts -> identity
        # [552..556]: 4 suit discard counts
        for ns in range(4):
            idx[552 + ns] = 552 + inv_perm[ns]
        # [556..560]: 4 suit take counts
        for ns in range(4):
            idx[556 + ns] = 556 + inv_perm[ns]
        static_inv[pi] = idx

    # Verify invertibility self-test
    for pi, perm in enumerate(perms):
        inv_p = tuple(perm.index(i) for i in range(4))
        qi = perms.index(inv_p)
        assert np.array_equal(static_inv[pi][static_inv[qi]], np.arange(BELIEF_IN)), "S4 static perm bug!"
        assert np.array_equal(card_fwd[qi][card_fwd[pi]], np.arange(53)), "S4 card perm bug!"

    return card_fwd, card_inv, static_inv


class ResSiLUHead(nn.Module):
    """Exact PyTorch mirror of Rust `src/nn.rs::Mlp`."""

    def __init__(self, dims, dropout=0.15):
        super().__init__()
        self.dims = list(dims)
        self.dropout = float(dropout)
        self.layers = nn.ModuleList()
        self.residuals = []
        for i in range(len(dims) - 1):
            in_d, out_d = dims[i], dims[i + 1]
            is_last = (i + 2 == len(dims))
            res = (not is_last) and (in_d == out_d)
            lin = nn.Linear(in_d, out_d)
            scale = math.sqrt(2.0 / in_d) * (0.5 if res else 1.0)
            nn.init.normal_(lin.weight, mean=0.0, std=scale)
            nn.init.zeros_(lin.bias)
            self.layers.append(lin)
            self.residuals.append(res)

    def forward(self, x):
        n = len(self.layers)
        for i, (lin, res) in enumerate(zip(self.layers, self.residuals)):
            z = lin(x)
            if i + 1 == n:
                return z
            act = F.silu(z)
            if self.dropout > 0.0 and self.training:
                act = F.dropout(act, p=self.dropout, training=True)
            x = act + x if res else act
        return x


class SeqBeliefNetTorch(nn.Module):
    """Exact PyTorch mirror of Rust `src/seq_belief.rs::SeqBeliefNet` (`GINSB001`)."""

    def __init__(self, gru_hidden=160, head_hidden=(512, 512, 256), dropout=0.15):
        super().__init__()
        self.gru_hidden = int(gru_hidden)
        self.gru = nn.GRU(SEQ_STEP_DIM, self.gru_hidden, num_layers=1, batch_first=True)
        dims = [BELIEF_IN + self.gru_hidden] + list(head_hidden) + [BELIEF_OUT]
        self.head = ResSiLUHead(dims, dropout=dropout)

    def forward(self, static_x, seq_cards, seq_flags, seq_len, knock_limit):
        """
        static_x:    [B, 560] float32
        seq_cards:   [B, 32]  int64 (0..51 or 52 pad)
        seq_flags:   [B, 32]  int64 (bit0=is_opp, bits1..2=kind, bits3..7=stage)
        seq_len:     [B]      int64 (0..32)
        knock_limit: [B]      float32 (0..10)
        """
        bsz = static_x.shape[0]
        device = static_x.device
        # Build [B, 32, 60] dense step tokens cleanly on GPU
        x_seq = torch.zeros((bsz, MAX_SEQ_LEN, SEQ_STEP_DIM), dtype=torch.float32, device=device)
        valid_c = seq_cards.clamp(0, 51)
        is_card = (seq_cards < 52).float().unsqueeze(-1)
        x_seq.scatter_(2, valid_c.unsqueeze(-1), is_card)

        is_opp = (seq_flags & 1).float()
        kind = ((seq_flags >> 1) & 3).long()
        stg = ((seq_flags >> 3) & 31).float() / 31.0

        # Mask padding positions >= seq_len to exact zeros
        t_idx = torch.arange(MAX_SEQ_LEN, device=device).unsqueeze(0)
        step_mask = (t_idx < seq_len.unsqueeze(1)).float()

        x_seq[:, :, 52] = is_opp * step_mask
        kind_oh = F.one_hot(kind, num_classes=4).float() * step_mask.unsqueeze(-1)
        x_seq[:, :, 53:57] = kind_oh
        x_seq[:, :, 57] = stg * step_mask
        x_seq[:, :, 58] = (knock_limit.unsqueeze(1) / 10.0) * step_mask
        x_seq[:, :, 59] = (knock_limit == 0).float().unsqueeze(1) * step_mask

        # Run causal GRU and gather exact final hidden state `h[seq_len - 1]` (or 0 if seq_len == 0)
        out_seq, _ = self.gru(x_seq)  # [B, 32, H]
        last_idx = (seq_len - 1).clamp_min(0)
        h_last = out_seq[torch.arange(bsz, device=device), last_idx]
        h_last = h_last * (seq_len > 0).float().unsqueeze(1)

        fused = torch.cat([static_x, h_last], dim=1)
        return self.head(fused)

    def save_ginsb(self, path, meld_factors_vec=None, mf_trained=False):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"GINSB001")
            f.write(struct.pack("<II", SEQ_STEP_DIM, self.gru_hidden))
            w_ih = self.gru.weight_ih_l0.detach().cpu().numpy().astype("<f4")
            w_hh = self.gru.weight_hh_l0.detach().cpu().numpy().astype("<f4")
            b_ih = self.gru.bias_ih_l0.detach().cpu().numpy().astype("<f4")
            b_hh = self.gru.bias_hh_l0.detach().cpu().numpy().astype("<f4")
            f.write(w_ih.tobytes())
            f.write(w_hh.tobytes())
            f.write(b_ih.tobytes())
            f.write(b_hh.tobytes())

            if meld_factors_vec is None:
                mf = np.zeros(MELD_FACTOR_FLOATS, dtype="<f4")
                mf[0] = 1.0
                mf[1] = 0.72
                mf_trained = False
            else:
                mf = np.asarray(meld_factors_vec, dtype="<f4")
                assert mf.shape == (MELD_FACTOR_FLOATS,)
            f.write(struct.pack("<BI", 1 if mf_trained else 0, len(mf)))
            f.write(mf.tobytes())

            f.write(struct.pack("<I", len(self.head.layers)))
            for lin, res in zip(self.head.layers, self.head.residuals):
                w = lin.weight.detach().cpu().numpy().astype("<f4")
                b = lin.bias.detach().cpu().numpy().astype("<f4")
                out_d, in_d = w.shape
                f.write(struct.pack("<IIB", in_d, out_d, 1 if res else 0))
                f.write(w.tobytes())
                f.write(b.tobytes())

    @classmethod
    def load_ginsb(cls, path, dropout=0.12):
        with open(path, "rb") as f:
            magic = f.read(8)
            assert magic == b"GINSB001", f"Bad magic: {magic}"
            in_dim, h_dim = struct.unpack("<II", f.read(8))
            assert in_dim == SEQ_STEP_DIM
            w_ih = np.frombuffer(f.read(3 * h_dim * in_dim * 4), dtype="<f4").reshape(3 * h_dim, in_dim).copy()
            w_hh = np.frombuffer(f.read(3 * h_dim * h_dim * 4), dtype="<f4").reshape(3 * h_dim, h_dim).copy()
            b_ih = np.frombuffer(f.read(3 * h_dim * 4), dtype="<f4").copy()
            b_hh = np.frombuffer(f.read(3 * h_dim * 4), dtype="<f4").copy()
            _mf_flag, n_mf = struct.unpack("<BI", f.read(5))
            _mf = np.frombuffer(f.read(n_mf * 4), dtype="<f4").copy()
            (n_layers,) = struct.unpack("<I", f.read(4))
            layers_raw = []
            head_hidden = []
            for li in range(n_layers):
                l_in, l_out, res_flag = struct.unpack("<IIB", f.read(9))
                w = np.frombuffer(f.read(l_in * l_out * 4), dtype="<f4").reshape(l_out, l_in).copy()
                b = np.frombuffer(f.read(l_out * 4), dtype="<f4").copy()
                layers_raw.append((w, b, bool(res_flag)))
                if li + 1 < n_layers:
                    head_hidden.append(l_out)
        model = cls(gru_hidden=h_dim, head_hidden=head_hidden, dropout=dropout)
        with torch.no_grad():
            model.gru.weight_ih_l0.copy_(torch.from_numpy(w_ih))
            model.gru.weight_hh_l0.copy_(torch.from_numpy(w_hh))
            model.gru.bias_ih_l0.copy_(torch.from_numpy(b_ih))
            model.gru.bias_hh_l0.copy_(torch.from_numpy(b_hh))
            for li, (w, b, res_flag) in enumerate(layers_raw):
                model.head.layers[li].weight.copy_(torch.from_numpy(w))
                model.head.layers[li].bias.copy_(torch.from_numpy(b))
                model.head.residuals[li] = res_flag
        return model


RECORD_DTYPE = np.dtype([
    ("static_x", "<f4", (BELIEF_IN,)),
    ("seq_cards", "u1", (MAX_SEQ_LEN,)),
    ("seq_flags", "u1", (MAX_SEQ_LEN,)),
    ("seq_len", "u1"),
    ("knock_limit", "u1"),
    ("stage", "u1"),
    ("dw_bin", "u1"),
    ("dw", "u1"),
    ("pad", "u1", (3,)),
    ("unseen_mask", "<u8"),
    ("opp_mask", "<u8"),
    ("danger_mask", "<u8"),
    ("known_opp_mask", "<u8"),
    ("disc_recent_mask", "<u8"),
    ("disc_mid_mask", "<u8"),
    ("decl_recent_mask", "<u8"),
], align=False)


def load_t4bel_datasets(paths):
    counts = []
    for p in paths:
        with open(p, "rb") as f:
            magic = f.read(8)
            assert magic == b"T4BEL001", f"Bad magic in {p}: {magic}"
            (n,) = struct.unpack("<I", f.read(4))
        counts.append(n)
    total = sum(counts)
    data = np.empty(total, dtype=RECORD_DTYPE)
    pos = 0
    chunk = 100_000
    for p, n in zip(paths, counts):
        with open(p, "rb") as f:
            f.seek(12)
            rem = n
            while rem > 0:
                take = min(chunk, rem)
                arr = np.fromfile(f, dtype=RECORD_DTYPE, count=take)
                k = len(arr)
                data[pos:pos + k] = arr
                pos += k
                rem -= k
    return data, counts


def split_unleaked_blocks(file_counts, max_val_total=45000, guard_gap=64):
    total_n = sum(file_counts)
    target_val = min(max(total_n // 20, 4096), max_val_total)
    tr_parts, val_parts = [], []
    offset = 0
    for cnt in file_counts:
        if cnt <= 2 * guard_gap + 64:
            tr_parts.append(np.arange(offset, offset + cnt, dtype=np.int64))
            offset += cnt
            continue
        f_val = max(256, int(round(target_val * (cnt / max(1, total_n)))))
        f_val = min(f_val, cnt // 5)
        tr_end = max(0, cnt - f_val - guard_gap)
        tr_parts.append(np.arange(offset, offset + tr_end, dtype=np.int64))
        val_parts.append(np.arange(offset + cnt - f_val, offset + cnt, dtype=np.int64))
        offset += cnt
    return np.concatenate(tr_parts), np.concatenate(val_parts)


def unpack_u64_52(masks_u64: np.ndarray) -> np.ndarray:
    shifts = np.arange(52, dtype=np.uint64)[None, :]
    return ((masks_u64[:, None] >> shifts) & np.uint64(1)).astype(np.float32)


def make_adamw(model, lr, weight_decay):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "bias" not in name:
            decay.append(p)
        else:
            no_decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
    )


# --- Exact fast vectorized deadwood & meld-feature helpers for Swap Pseudo-Likelihood ---
CARD_PTS = np.array([(i % 13) + 1 if (i % 13) < 10 else 10 for i in range(52)], dtype=np.int32)


def build_suit_dw_lut():
    """Exact 8192-entry single-suit minimum deadwood LUT (same math as Rust src/cards.rs)."""
    lut = np.zeros(8192, dtype=np.int32)
    pts = [r + 1 if r < 10 else 10 for r in range(13)]
    for mask in range(8192):
        # Compute raw sum
        raw = 0
        for r in range(13):
            if (mask >> r) & 1:
                raw += pts[r]
        best = raw
        # DP over runs in this suit (at most 13 bits)
        # Recursively find max run savings
        runs = []
        for s in range(11):
            m = 0
            p = 0
            for l in range(1, 14 - s):
                if (mask >> (s + l - 1)) & 1:
                    m |= 1 << (s + l - 1)
                    p += pts[s + l - 1]
                    if l >= 3:
                        runs.append((m, p))
                else:
                    break
        if runs:
            # Simple exact DFS (tiny: at most ~10 runs)
            stack = [(0, 0, 0)]
            best_save = 0
            while stack:
                idx, used, sav = stack.pop()
                if sav > best_save:
                    best_save = sav
                for j in range(idx, len(runs)):
                    rm, rp = runs[j]
                    if (used & rm) == 0:
                        stack.append((j + 1, used | rm, sav + rp))
            best = raw - best_save
        lut[mask] = best
    return lut


SUIT_DW_LUT = build_suit_dw_lut()


def exact_deadwood_u64(mask: int) -> int:
    s0 = mask & 0x1FFF
    s1 = (mask >> 13) & 0x1FFF
    s2 = (mask >> 26) & 0x1FFF
    s3 = (mask >> 39) & 0x1FFF
    best = int(SUIT_DW_LUT[s0] + SUIT_DW_LUT[s1] + SUIT_DW_LUT[s2] + SUIT_DW_LUT[s3])
    c3 = (s0 & s1 & s2) | (s0 & s1 & s3) | (s0 & s2 & s3) | (s1 & s2 & s3)
    if c3 == 0:
        return best
    # Extract ranks that have >= 3 cards
    ranks = []
    tmp = c3
    while tmp:
        lsb = tmp & -tmp
        r = lsb.bit_length() - 1
        tmp ^= lsb
        ranks.append(r)

    def dfs(idx, m0, m1, m2, m3, cur_best):
        val = int(SUIT_DW_LUT[m0] + SUIT_DW_LUT[m1] + SUIT_DW_LUT[m2] + SUIT_DW_LUT[m3])
        if val < cur_best:
            cur_best = val
        if idx == len(ranks):
            return cur_best
        r = ranks[idx]
        bit = 1 << r
        # Option 0: no set at r
        cur_best = dfs(idx + 1, m0, m1, m2, m3, cur_best)
        has = ((m0 & bit) != 0, (m1 & bit) != 0, (m2 & bit) != 0, (m3 & bit) != 0)
        cnt = sum(has)
        if cnt == 4:
            cur_best = dfs(idx + 1, m0 ^ bit, m1 ^ bit, m2 ^ bit, m3 ^ bit, cur_best)
            for skip in range(4):
                cur_best = dfs(
                    idx + 1,
                    m0 if skip == 0 else (m0 ^ bit),
                    m1 if skip == 1 else (m1 ^ bit),
                    m2 if skip == 2 else (m2 ^ bit),
                    m3 if skip == 3 else (m3 ^ bit),
                    cur_best,
                )
        elif cnt == 3:
            cur_best = dfs(
                idx + 1,
                m0 ^ bit if has[0] else m0,
                m1 ^ bit if has[1] else m1,
                m2 ^ bit if has[2] else m2,
                m3 ^ bit if has[3] else m3,
                cur_best,
            )
        return cur_best

    return dfs(0, s0, s1, s2, s3, best)


def dw_to_bin_py(dw: int) -> int:
    if dw == 0: return 0
    if dw <= 2: return 1
    if dw <= 4: return 2
    if dw <= 6: return 3
    if dw <= 8: return 4
    if dw <= 10: return 5
    if dw <= 15: return 6
    if dw <= 20: return 7
    if dw <= 28: return 8
    if dw <= 38: return 9
    if dw <= 50: return 10
    return 11


def melds3_py(h_mask: int, c: int) -> bool:
    r = c % 13
    s = c // 13
    # Set check: >= 2 other suits of same rank
    other_suits = 0
    for os_ in range(4):
        if os_ != s and ((h_mask >> (os_ * 13 + r)) & 1):
            other_suits += 1
    if other_suits >= 2:
        return True
    sm = (h_mask >> (s * 13)) & 0x1FFF
    if r >= 2 and ((sm >> (r - 2)) & 3) == 3:
        return True
    if 1 <= r <= 11 and ((sm >> (r - 1)) & 5) == 5:
        return True
    if r <= 10 and ((sm >> (r + 1)) & 3) == 3:
        return True
    return False


def hand_factor_features(
    h_mask: int,
    stage: int,
    knock_limit: int,
    dw_dist: np.ndarray,
    known_mask: int,
    disc_rec_mask: int,
    disc_mid_mask: int,
    decl_rec_mask: int,
) -> np.ndarray:
    """Computes exact 58 structural/behavioral features (excluding card log-odds slot 0) matching Rust MeldFactors."""
    feat = np.zeros(MELD_FACTOR_FLOATS, dtype=np.float32)
    stg_f = min(stage, 24) / 20.0
    ok_f = 1.0 - min(knock_limit, 10) / 10.0

    dw = exact_deadwood_u64(h_mask)
    b = dw_to_bin_py(dw)
    p_b = float(np.clip(dw_dist[b], 0.002, 0.92))
    feat[1] = math.log(p_b) - float(LN_Q_PRIOR[b])

    s0 = h_mask & 0x1FFF
    s1 = (h_mask >> 13) & 0x1FFF
    s2 = (h_mask >> 26) & 0x1FFF
    s3 = (h_mask >> 39) & 0x1FFF

    run_sum = 0.0
    adj_cnt = 0
    for sm in (s0, s1, s2, s3):
        r3 = sm & (sm >> 1) & (sm >> 2)
        while r3:
            lsb = r3 & -r3
            r = lsb.bit_length() - 1
            r3 ^= lsb
            if r < 11:
                feat[28 + r] += 1.0
                feat[39 + r] += stg_f
                run_sum += 1.0
        adj_cnt += (sm & (sm >> 1)).bit_count()

    c2_01 = s0 & s1
    c2_23 = s2 & s3
    c3 = (c2_01 & (s2 | s3)) | ((s0 | s1) & c2_23)
    c4 = c2_01 & c2_23
    set_sum = 0.0
    m3 = c3
    while m3:
        lsb = m3 & -m3
        r = lsb.bit_length() - 1
        m3 ^= lsb
        if r < 13:
            mult = 1.5 if (c4 & (1 << r)) else 1.0
            feat[2 + r] += mult
            feat[15 + r] += mult * stg_f
            set_sum += mult

    pair_cnt = (
        c2_01.bit_count() + (s0 & s2).bit_count() + (s0 & s3).bit_count()
        + (s1 & s2).bit_count() + (s1 & s3).bit_count() + c2_23.bit_count()
    )
    feat[50] = set_sum * ok_f
    feat[51] = run_sum * ok_f
    feat[52] = float(pair_cnt)
    feat[53] = float(adj_cnt)

    # Behavioral penalties (negative sign so positive learned weights penalize violations!)
    km = known_mask
    while km:
        lsb = km & -km
        kc = lsb.bit_length() - 1
        km ^= lsb
        if not melds3_py(h_mask, kc):
            if CARD_PTS[kc] <= 3:
                feat[54] -= 1.0
            else:
                feat[55] -= 1.0
    dm = disc_rec_mask
    while dm:
        lsb = dm & -dm
        dc = lsb.bit_length() - 1
        dm ^= lsb
        if melds3_py(h_mask, dc):
            feat[56] -= 1.0
    dm = disc_mid_mask
    while dm:
        lsb = dm & -dm
        dc = lsb.bit_length() - 1
        dm ^= lsb
        if melds3_py(h_mask, dc):
            feat[57] -= 1.0
    dm = decl_rec_mask
    while dm:
        lsb = dm & -dm
        dc = lsb.bit_length() - 1
        dm ^= lsb
        if melds3_py(h_mask, dc):
            feat[58] -= 1.0
    return feat


def train_meld_factors_swap_pl(model, data, val_idx, device, seed=2026):
    """
    Fits all 59 symmetry-tied MeldFactors (covering all 96 3-card melds + partials + behavioral terms)
    via EXACT convex pairwise swap pseudo-likelihood on out-of-sample SeqBeliefNet validation states!
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    # Filter validation states with stage >= 4
    cand_idx = [int(i) for i in val_idx if int(data["stage"][i]) >= 4]
    if len(cand_idx) > 25000:
        cand_idx = rng.choice(cand_idx, size=25000, replace=False).tolist()
    print(f"[MeldFactors PL] Extracting out-of-sample SeqBeliefNet logits on {len(cand_idx):,} mid/late val states...")

    model.eval()
    hold_probs = np.zeros((len(cand_idx), 52), dtype=np.float32)
    dw_dists = np.zeros((len(cand_idx), DW_BINS), dtype=np.float32)
    with torch.no_grad():
        bs = 1024
        for s in range(0, len(cand_idx), bs):
            sub_idx = cand_idx[s:s + bs]
            sub = data[sub_idx]
            bx = torch.from_numpy(sub["static_x"].copy()).to(device)
            bc = torch.from_numpy(sub["seq_cards"].astype(np.int64)).to(device)
            bf = torch.from_numpy(sub["seq_flags"].astype(np.int64)).to(device)
            bl = torch.from_numpy(sub["seq_len"].astype(np.int64)).to(device)
            bk = torch.from_numpy(sub["knock_limit"].astype(np.float32)).to(device)
            out = model(bx, bc, bf, bl, bk)
            hold_probs[s:s + len(sub_idx)] = torch.sigmoid(out[:, :52]).cpu().numpy()
            dw_dists[s:s + len(sub_idx)] = F.softmax(out[:, 104:116], dim=1).cpu().numpy()

    # Build swap-pair delta feature matrix (6 random swaps per state -> ~150k exact swap pairs!)
    diffs = []
    for k, gi in enumerate(cand_idx):
        rec = data[gi]
        unseen = int(rec["unseen_mask"])
        opp = int(rec["opp_mask"])
        known = int(rec["known_opp_mask"])
        free_in = opp & unseen
        free_out = unseen & (~opp)
        if free_in == 0 or free_out == 0:
            continue
        in_cards = [c for c in range(52) if (free_in >> c) & 1]
        out_cards = [c for c in range(52) if (free_out >> c) & 1]
        if not in_cards or not out_cards:
            continue

        # Blend 0.72 neural + 0.28 analytical prior (exact match to PublicInfo::fuse_neural_belief!)
        hp_prior = rec["static_x"][468:520]
        hp = np.clip(0.72 * hold_probs[k] + 0.28 * np.clip(hp_prior, 0.004, 0.98), 0.004, 0.98)
        lo = np.log(hp / (1.0 - hp))

        stg = int(rec["stage"])
        kl = int(rec["knock_limit"])
        dr = int(rec["disc_recent_mask"])
        dm = int(rec["disc_mid_mask"])
        dl = int(rec["decl_recent_mask"])

        f_true = hand_factor_features(opp, stg, kl, dw_dists[k], known, dr, dm, dl)
        n_swaps = min(6, len(in_cards) * len(out_cards))
        for _ in range(n_swaps):
            c_in = in_cards[int(rng.integers(len(in_cards)))]
            c_out = out_cards[int(rng.integers(len(out_cards)))]
            h_swap = (opp ^ (1 << c_in)) | (1 << c_out)
            f_swap = hand_factor_features(h_swap, stg, kl, dw_dists[k], known, dr, dm, dl)
            df = f_true - f_swap
            df[0] = float(lo[c_in] - lo[c_out])
            diffs.append(df)

    X_diff = np.stack(diffs, axis=0).astype(np.float32)
    print(f"[MeldFactors PL] Built {len(X_diff):,} swap pairs in {time.time()-t0:.1f}s; optimizing convex swap pseudo-likelihood...")

    # Split 80/20 to check held-out swap pseudo-likelihood accuracy
    n_tot = len(X_diff)
    n_tr = int(0.8 * n_tot)
    X_tr = torch.from_numpy(X_diff[:n_tr]).to(device)
    X_va = torch.from_numpy(X_diff[n_tr:]).to(device)

    # Baseline (Phase 4A defaults)
    w_base = torch.zeros(MELD_FACTOR_FLOATS, device=device)
    w_base[0] = 1.0
    w_base[1] = 0.72
    w_base[54] = 0.65
    w_base[55] = 1.45
    w_base[56] = 0.85
    w_base[57] = 0.35
    w_base[58] = 0.55
    with torch.no_grad():
        base_loss = F.softplus(-(X_va @ w_base)).mean().item()
        base_acc = ((X_va @ w_base) > 0).float().mean().item()

    w = nn.Parameter(w_base.clone())
    opt = torch.optim.LBFGS([w], lr=0.8, max_iter=80, line_search_fn="strong_wolfe")
    reg_mask = torch.ones(MELD_FACTOR_FLOATS, device=device)
    reg_mask[0] = 0.0
    reg_mask[1] = 0.0

    def closure():
        opt.zero_grad()
        logits = X_tr @ w
        loss = F.softplus(-logits).mean() + 3e-3 * ((w * reg_mask) ** 2).sum() + 1e-2 * ((w[0] - 1.0) ** 2)
        loss.backward()
        return loss

    opt.step(closure)

    with torch.no_grad():
        # Clamp scalars into safe well-mixed MCMC bounds
        w[0].clamp_(0.65, 1.35)
        w[1].clamp_(0.35, 1.05)
        w[2:54].clamp_(-0.8, 1.2)
        w[54:59].clamp_(0.0, 2.5)
        val_loss = F.softplus(-(X_va @ w)).mean().item()
        val_acc = ((X_va @ w) > 0).float().mean().item()

    w_np = w.detach().cpu().numpy().astype(np.float32)
    print(
        f"[MeldFactors PL] Val swap NLL: {base_loss:.5f} -> {val_loss:.5f} | "
        f"Val swap Acc: {100*base_acc:.2f}% -> {100*val_acc:.2f}% ({time.time()-t0:.1f}s)"
    )
    print(
        f"  card_lo_scale={w_np[0]:.3f} dw_bin_scale={w_np[1]:.3f} "
        f"set_base_mean={w_np[2:15].mean():.3f} run_base_mean={w_np[28:39].mean():.3f} "
        f"pair_w={w_np[52]:.3f} adj_w={w_np[53]:.3f} "
        f"behav=[{w_np[54]:.2f},{w_np[55]:.2f},{w_np[56]:.2f},{w_np[57]:.2f},{w_np[58]:.2f}]"
    )
    return w_np


def evaluate_val(model, data, val_idx, device, batch_size=2048):
    model.eval()
    stats = {}
    for split_name in ("all", "std", "ok"):
        stats[split_name] = {
            "n": 0, "unseen_cnt": 0.0, "hold_bce": 0.0, "hold_brier": 0.0, "hold_bits": 0.0,
            "dang_bce": 0.0, "dang_brier": 0.0, "bin_ce": 0.0, "p10_bce": 0.0, "dw_huber": 0.0, "dw_mae": 0.0,
            "p10_brier": 0.0,
        }
    with torch.no_grad():
        for s in range(0, len(val_idx), batch_size):
            idx = val_idx[s:s + batch_size]
            sub = data[idx]
            bx = torch.from_numpy(sub["static_x"].copy()).to(device)
            bc = torch.from_numpy(sub["seq_cards"].astype(np.int64)).to(device)
            bf = torch.from_numpy(sub["seq_flags"].astype(np.int64)).to(device)
            bl = torch.from_numpy(sub["seq_len"].astype(np.int64)).to(device)
            bk = torch.from_numpy(sub["knock_limit"].astype(np.float32)).to(device)

            b_un = torch.from_numpy(unpack_u64_52(sub["unseen_mask"])).to(device)
            b_op = torch.from_numpy(unpack_u64_52(sub["opp_mask"])).to(device)
            b_dg = torch.from_numpy(unpack_u64_52(sub["danger_mask"])).to(device)
            b_bin = torch.from_numpy(sub["dw_bin"].astype(np.int64)).to(device)
            b_dw = torch.from_numpy(sub["dw"].astype(np.float32)).to(device)

            out = model(bx, bc, bf, bl, bk)
            hp = torch.sigmoid(out[:, :52])
            dp = torch.sigmoid(out[:, 52:104])
            dw_probs = F.softmax(out[:, 104:116], dim=1)
            p10 = dw_probs[:, :6].sum(dim=1)
            y10 = (b_dw <= 10.0).float()

            hb_elem = F.binary_cross_entropy_with_logits(out[:, :52], b_op, reduction="none")
            denom = b_un.sum(dim=1).clamp_min(1.0)
            hb_row = (hb_elem * b_un).sum(dim=1) / denom
            brier_row = (((hp - b_op) ** 2) * b_un).sum(dim=1)
            bits_row = (hb_elem * b_un).sum(dim=1) / math.log(2.0)

            non_opp = (1.0 - b_op)
            no_denom = non_opp.sum(dim=1).clamp_min(1.0)
            dg_bce_row = (F.binary_cross_entropy_with_logits(out[:, 52:104], b_dg, reduction="none") * non_opp).sum(dim=1) / no_denom
            dg_br_row = (((dp - b_dg) ** 2) * non_opp).sum(dim=1) / no_denom
            bin_ce_row = F.cross_entropy(out[:, 104:116], b_bin, reduction="none")
            p10_bce_row = F.binary_cross_entropy(p10.clamp(1e-5, 1.0 - 1e-5), y10, reduction="none")
            dw_hub_row = F.huber_loss(out[:, 116], b_dw / 60.0, delta=0.25, reduction="none")
            dw_mae_row = (out[:, 116] * 60.0 - b_dw).abs()
            p10_br_row = (p10 - y10) ** 2

            is_std = (bk == 10.0)
            is_ok = (bk < 10.0)
            masks = {"all": torch.ones_like(is_std, dtype=torch.bool), "std": is_std, "ok": is_ok}
            for name, m in masks.items():
                cnt = int(m.sum().item())
                if cnt == 0:
                    continue
                st = stats[name]
                st["n"] += cnt
                st["unseen_cnt"] += b_un[m].sum().item()
                st["hold_bce"] += hb_row[m].sum().item()
                st["hold_brier"] += brier_row[m].sum().item()
                st["hold_bits"] += bits_row[m].sum().item()
                st["dang_bce"] += dg_bce_row[m].sum().item()
                st["dang_brier"] += dg_br_row[m].sum().item()
                st["bin_ce"] += bin_ce_row[m].sum().item()
                st["p10_bce"] += p10_bce_row[m].sum().item()
                st["dw_huber"] += dw_hub_row[m].sum().item()
                st["dw_mae"] += dw_mae_row[m].sum().item()
                st["p10_brier"] += p10_br_row[m].sum().item()
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default="")
    ap.add_argument("--gru-hidden", type=int, default=160)
    ap.add_argument("--head-hidden", default="512,512,256")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SeqBeliefNet] Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    t0 = time.time()
    data, counts = load_t4bel_datasets(args.data)
    print(f"[SeqBeliefNet] Loaded {len(data):,} records across {len(args.data)} file(s) in {time.time()-t0:.1f}s")
    tr_idx, val_idx = split_unleaked_blocks(counts, max_val_total=45000, guard_gap=64)
    print(f"[SeqBeliefNet] Unleaked split: train={len(tr_idx):,} | val={len(val_idx):,}")

    # 24x exact suit-permutation lookup tables on GPU!
    card_fwd_np, card_inv_np, static_inv_np = build_suit_perm_tables()
    card_fwd_t = torch.from_numpy(card_fwd_np).to(device)
    card_inv_t = torch.from_numpy(card_inv_np).to(device)
    static_inv_t = torch.from_numpy(static_inv_np).to(device)

    head_dims = [int(d) for d in args.head_hidden.split(",")]
    if args.resume and os.path.exists(args.resume):
        print(f"[SeqBeliefNet] Warm-starting from {args.resume}")
        model = SeqBeliefNetTorch.load_ginsb(args.resume, dropout=args.dropout).to(device)
    else:
        model = SeqBeliefNetTorch(gru_hidden=args.gru_hidden, head_hidden=head_dims, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[SeqBeliefNet] GRU(60->{args.gru_hidden}) + Head({head_dims}) | {n_params:,} params")

    opt = make_adamw(model, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_ep = max(1, len(tr_idx) // args.batch)
    total_steps = steps_per_ep * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.08, anneal_strategy="cos"
    )

    rng = np.random.default_rng(args.seed)
    best_val = float("inf")
    best_ep = 0
    best_state = None

    for ep in range(args.epochs):
        model.train()
        ep_perm = rng.permutation(tr_idx)
        loss_sum = 0.0
        nb = 0
        for s in range(0, len(ep_perm) - args.batch + 1, args.batch):
            idx = ep_perm[s:s + args.batch]
            sub = data[idx]
            bsz = len(idx)

            bx = torch.from_numpy(sub["static_x"].copy()).to(device, non_blocking=True)
            bc = torch.from_numpy(sub["seq_cards"].astype(np.int64)).to(device, non_blocking=True)
            bf = torch.from_numpy(sub["seq_flags"].astype(np.int64)).to(device, non_blocking=True)
            bl = torch.from_numpy(sub["seq_len"].astype(np.int64)).to(device, non_blocking=True)
            bk = torch.from_numpy(sub["knock_limit"].astype(np.float32)).to(device, non_blocking=True)

            b_un = torch.from_numpy(unpack_u64_52(sub["unseen_mask"])).to(device, non_blocking=True)
            b_op = torch.from_numpy(unpack_u64_52(sub["opp_mask"])).to(device, non_blocking=True)
            b_dg = torch.from_numpy(unpack_u64_52(sub["danger_mask"])).to(device, non_blocking=True)
            b_bin = torch.from_numpy(sub["dw_bin"].astype(np.int64)).to(device, non_blocking=True)
            b_dw = torch.from_numpy(sub["dw"].astype(np.float32) / 60.0).to(device, non_blocking=True)

            # Exact 24x suit-permutation symmetry augmentation per sample on GPU!
            p_ids = torch.randint(0, 24, (bsz,), device=device)
            bx = torch.gather(bx, 1, static_inv_t[p_ids])
            bc = torch.gather(card_fwd_t[p_ids], 1, bc)
            c_inv = card_inv_t[p_ids]
            b_un = torch.gather(b_un, 1, c_inv)
            b_op = torch.gather(b_op, 1, c_inv)
            b_dg = torch.gather(b_dg, 1, c_inv)

            out = model(bx, bc, bf, bl, bk)
            hold_bce = F.binary_cross_entropy_with_logits(out[:, :52], b_op, reduction="none")
            denom = b_un.sum(dim=1).clamp_min(1.0)
            loss_hold = ((hold_bce * b_un).sum(dim=1) / denom).mean()
            dang_bce = F.binary_cross_entropy_with_logits(out[:, 52:104], b_dg, reduction="none")
            non_opp = (1.0 - b_op)
            loss_dang = ((dang_bce * non_opp).sum(dim=1) / non_opp.sum(dim=1).clamp_min(1.0)).mean()
            loss_bin = F.cross_entropy(out[:, 104:116], b_bin)
            dw_probs = F.softmax(out[:, 104:116], dim=1)
            p10 = dw_probs[:, :6].sum(dim=1).clamp(1e-5, 1.0 - 1e-5)
            y10 = (b_bin <= 5).float()
            loss_p10 = F.binary_cross_entropy(p10, y10)
            loss_dw = F.huber_loss(out[:, 116], b_dw, delta=0.25)

            loss = loss_hold + 0.85 * loss_dang + 0.70 * loss_bin + 0.40 * loss_p10 + 1.25 * loss_dw
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            loss_sum += loss.item()
            nb += 1

        st = evaluate_val(model, data, val_idx, device, batch_size=args.batch)
        a = st["all"]
        n_v = max(1, a["n"])
        val_total = (a["hold_bce"] + 0.85 * a["dang_bce"] + 0.70 * a["bin_ce"] + 0.40 * a["p10_bce"] + 1.25 * a["dw_huber"]) / n_v
        marker = ""
        if val_total < best_val:
            best_val = val_total
            best_ep = ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            marker = " *BEST*"
        uc = max(1.0, a["unseen_cnt"])
        print(
            f"  [ep {ep+1:2d}/{args.epochs}] tr={loss_sum/max(1,nb):.4f} val={val_total:.4f} | "
            f"hold_br={a['hold_brier']/uc:.5f} bits={a['hold_bits']/uc:.5f} "
            f"dang_br={a['dang_brier']/n_v:.5f} dw_mae={a['dw_mae']/n_v:.2f} p10_br={a['p10_brier']/n_v:.4f}{marker}",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    final_st = evaluate_val(model, data, val_idx, device, batch_size=args.batch)
    for k in ("std", "ok"):
        s = final_st[k]
        if s["n"] > 0:
            uc = max(1.0, s["unseen_cnt"])
            nv = s["n"]
            print(
                f"  [Final {k.upper()} val ({nv:,})] Hold Brier={s['hold_brier']/uc:.5f} | "
                f"LogLoss={s['hold_bits']/uc:.5f} bits | Danger Brier={s['dang_brier']/nv:.5f} | "
                f"DW MAE={s['dw_mae']/nv:.2f} | p10 Brier={s['p10_brier']/nv:.4f}"
            )

    # Train 59-param MeldFactors via exact swap pseudo-likelihood on out-of-sample val states!
    mf_vec = train_meld_factors_swap_pl(model, data, val_idx, device, seed=args.seed)
    model.save_ginsb(args.out, meld_factors_vec=mf_vec, mf_trained=True)
    fsize = os.path.getsize(args.out)
    print(
        f"[SeqBeliefNet] Saved best (ep {best_ep}, val={best_val:.4f}) GINSB001 + MeldFactors "
        f"to {args.out} ({fsize/1e6:.2f} MB, {time.time()-t0:.1f}s total)"
    )


if __name__ == "__main__":
    main()
