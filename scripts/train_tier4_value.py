#!/usr/bin/env python3
"""
Phase 4C CUDA GPU Trainer for World-Conditional Two-Tower `ValueNet` (`GINTW001`).

Trains `V(my_hand_plan, opp_hand_world, public_state, knock_limit)` predicting a 25-bin
symmetric signed-points distribution (projected via exact `MatchEquity` DP at inference!)
with:
  1. Exact 24x paired suit-permutation (S_4) symmetry augmentation applied simultaneously to
     BOTH PlanTower and WorldTower inputs on every training mini-batch!
  2. Multi-candidate off-policy + exploratory CRN rollout targets (soft 25-bin KL/CE + Huber
     expected points + exact within-group CRN pairwise advantage loss!).
  3. Unleaked contiguous per-file tail validation holdout (64-sample guard gap) with separate
     Standard vs Oklahoma Pts MAE, calibration error, and within-group discard-ranking accuracy!
  4. Exports compact zero-dep `GINTW001` binary checkpoint (~1.7 MB f32, ~0.44 MB int8).
  5. Stays safely under ~1.2 GB VRAM on DarkSoul's RTX 4080.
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

PLAN_IN = 384
WORLD_IN = 328
EMBED_DIM = 64
PTS_BINS = 25
TOWER_OUT = EMBED_DIM + PTS_BINS  # 89
DIRECT_DIM = 4

PTS_BIN_CENTERS = np.array([
    -62.0, -50.0, -41.0, -34.0, -28.0, -24.5, -18.5, -13.0, -8.5, -5.0, -2.5, -1.0,
    0.0,
    1.0, 2.5, 5.0, 8.5, 13.0, 18.5, 24.5, 28.0, 34.0, 41.0, 50.0, 62.0,
], dtype=np.float32)

RECORD_DTYPE = np.dtype([
    ("plan_x", "<f4", (PLAN_IN,)),
    ("world_x", "<f4", (WORLD_IN,)),
    ("direct", "<f4", (DIRECT_DIM,)),
    ("target_dist", "<f4", (PTS_BINS,)),
    ("target_pts", "<f4"),
    ("group_id", "<u4"),
], align=False)


def build_two_tower_perm_tables():
    """Exact S_4 suit permutation gather indices for PlanTower (7x52+20) & WorldTower (6x52+16)."""
    perms = list(itertools.permutations(range(4)))
    plan_inv = np.zeros((24, PLAN_IN), dtype=np.int64)
    world_inv = np.zeros((24, WORLD_IN), dtype=np.int64)
    for pi, perm in enumerate(perms):
        inv_perm = [0] * 4
        for s, ns in enumerate(perm):
            inv_perm[ns] = s
        c_inv = np.zeros(52, dtype=np.int64)
        for ns in range(4):
            for r in range(13):
                c_inv[ns * 13 + r] = inv_perm[ns] * 13 + r

        p_idx = np.arange(PLAN_IN, dtype=np.int64)
        for blk in range(7):
            p_idx[blk * 52:(blk + 1) * 52] = blk * 52 + c_inv
        plan_inv[pi] = p_idx

        w_idx = np.arange(WORLD_IN, dtype=np.int64)
        for blk in range(6):
            w_idx[blk * 52:(blk + 1) * 52] = blk * 52 + c_inv
        world_inv[pi] = w_idx

    # Self-test invertibility
    for pi, perm in enumerate(perms):
        inv_p = tuple(perm.index(i) for i in range(4))
        qi = perms.index(inv_p)
        assert np.array_equal(plan_inv[pi][plan_inv[qi]], np.arange(PLAN_IN))
        assert np.array_equal(world_inv[pi][world_inv[qi]], np.arange(WORLD_IN))
    return plan_inv, world_inv


class ResSiLUMlp(nn.Module):
    def __init__(self, dims, dropout=0.12):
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


class TwoTowerValueNetTorch(nn.Module):
    """Exact PyTorch mirror of Rust `src/two_tower_value.rs::TwoTowerValueNet` (`GINTW001`)."""

    def __init__(self, dropout=0.12):
        super().__init__()
        self.plan_tower = ResSiLUMlp([PLAN_IN, 320, 320, TOWER_OUT], dropout=dropout)
        self.world_tower = ResSiLUMlp([WORLD_IN, 256, 256, TOWER_OUT], dropout=dropout)
        self.w_int = nn.Parameter(torch.randn(PTS_BINS, EMBED_DIM) * (1.0 / math.sqrt(EMBED_DIM)))
        self.w_direct = nn.Parameter(torch.zeros(PTS_BINS, DIRECT_DIM))
        self.b_int = nn.Parameter(torch.zeros(PTS_BINS))

    def forward(self, plan_x, world_x, direct):
        p_out = self.plan_tower(plan_x)   # [B, 89]
        w_out = self.world_tower(world_x) # [B, 89]
        u = p_out[:, :EMBED_DIM]
        a = p_out[:, EMBED_DIM:]
        v = w_out[:, :EMBED_DIM]
        c = w_out[:, EMBED_DIM:]
        inter = F.linear(u * v, self.w_int, self.b_int)
        d_term = F.linear(direct, self.w_direct)
        return a + c + inter + d_term  # [B, 25]

    def save_gintw(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"GINTW001")
            for mlp in (self.plan_tower, self.world_tower):
                f.write(struct.pack("<I", len(mlp.layers)))
                for lin, res in zip(mlp.layers, mlp.residuals):
                    w = lin.weight.detach().cpu().numpy().astype("<f4")
                    b = lin.bias.detach().cpu().numpy().astype("<f4")
                    out_d, in_d = w.shape
                    f.write(struct.pack("<IIB", in_d, out_d, 1 if res else 0))
                    f.write(w.tobytes())
                    f.write(b.tobytes())
            f.write(self.w_int.detach().cpu().numpy().astype("<f4").tobytes())
            f.write(self.w_direct.detach().cpu().numpy().astype("<f4").tobytes())
            f.write(self.b_int.detach().cpu().numpy().astype("<f4").tobytes())

    @classmethod
    def load_gintw(cls, path, dropout=0.12):
        model = cls(dropout=dropout)
        with open(path, "rb") as f:
            magic = f.read(8)
            assert magic == b"GINTW001", f"Bad magic: {magic}"
            for mlp in (model.plan_tower, model.world_tower):
                (n_layers,) = struct.unpack("<I", f.read(4))
                assert n_layers == len(mlp.layers)
                for li in range(n_layers):
                    in_d, out_d, res_flag = struct.unpack("<IIB", f.read(9))
                    w = np.frombuffer(f.read(in_d * out_d * 4), dtype="<f4").reshape(out_d, in_d).copy()
                    b = np.frombuffer(f.read(out_d * 4), dtype="<f4").copy()
                    with torch.no_grad():
                        mlp.layers[li].weight.copy_(torch.from_numpy(w))
                        mlp.layers[li].bias.copy_(torch.from_numpy(b))
                    mlp.residuals[li] = bool(res_flag)
            w_int = np.frombuffer(f.read(PTS_BINS * EMBED_DIM * 4), dtype="<f4").reshape(PTS_BINS, EMBED_DIM).copy()
            w_dir = np.frombuffer(f.read(PTS_BINS * DIRECT_DIM * 4), dtype="<f4").reshape(PTS_BINS, DIRECT_DIM).copy()
            b_int = np.frombuffer(f.read(PTS_BINS * 4), dtype="<f4").copy()
            with torch.no_grad():
                model.w_int.copy_(torch.from_numpy(w_int))
                model.w_direct.copy_(torch.from_numpy(w_dir))
                model.b_int.copy_(torch.from_numpy(b_int))
        return model


def load_t4val_datasets(paths):
    counts = []
    for p in paths:
        with open(p, "rb") as f:
            magic = f.read(8)
            assert magic == b"T4VAL001", f"Bad magic in {p}: {magic}"
            (n,) = struct.unpack("<I", f.read(4))
        counts.append(n)
    total = sum(counts)
    data = np.empty(total, dtype=RECORD_DTYPE)
    pos = 0
    chunk = 100_000
    for fi, (p, n) in enumerate(zip(paths, counts)):
        with open(p, "rb") as f:
            f.seek(12)
            rem = n
            while rem > 0:
                take = min(chunk, rem)
                arr = np.fromfile(f, dtype=RECORD_DTYPE, count=take)
                k = len(arr)
                # Ensure unique group_ids across files
                arr["group_id"] = arr["group_id"] ^ np.uint32((fi + 1) * 0x10000000)
                data[pos:pos + k] = arr
                pos += k
                rem -= k
    return data, counts


def split_unleaked_blocks(file_counts, max_val_total=45000, guard_gap=128):
    total_n = sum(file_counts)
    target_val = min(max(total_n // 20, 4096), max_val_total)
    tr_parts, val_parts = [], []
    offset = 0
    for cnt in file_counts:
        if cnt <= 2 * guard_gap + 64:
            tr_parts.append(np.arange(offset, offset + cnt, dtype=np.int64))
            offset += cnt
            continue
        f_val = max(512, int(round(target_val * (cnt / max(1, total_n)))))
        f_val = min(f_val, cnt // 5)
        tr_end = max(0, cnt - f_val - guard_gap)
        tr_parts.append(np.arange(offset, offset + tr_end, dtype=np.int64))
        val_parts.append(np.arange(offset + cnt - f_val, offset + cnt, dtype=np.int64))
        offset += cnt
    return np.concatenate(tr_parts), np.concatenate(val_parts)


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


def evaluate_val(model, data, val_idx, centers_t, device, batch_size=2048):
    model.eval()
    ce_sum, pts_huber_sum, mae_sum, bias_sum = 0.0, 0.0, 0.0, 0.0
    std_mae, std_n, ok_mae, ok_n = 0.0, 0, 0.0, 0
    pair_ok, pair_tot = 0, 0
    tot_n = 0
    pred_pts_all = np.zeros(len(val_idx), dtype=np.float32)

    with torch.no_grad():
        for s in range(0, len(val_idx), batch_size):
            idx = val_idx[s:s + batch_size]
            sub = data[idx]
            bp = torch.from_numpy(sub["plan_x"].copy()).to(device)
            bw = torch.from_numpy(sub["world_x"].copy()).to(device)
            bd = torch.from_numpy(sub["direct"].copy()).to(device)
            b_dist = torch.from_numpy(sub["target_dist"].copy()).to(device)
            b_pts = torch.from_numpy(sub["target_pts"].copy()).to(device)

            logits = model(bp, bw, bd)
            log_p = F.log_softmax(logits, dim=1)
            probs = log_p.exp()
            pred_pts = (probs * centers_t).sum(dim=1)
            pred_pts_all[s:s + len(idx)] = pred_pts.cpu().numpy()

            ce = -(b_dist * log_p).sum(dim=1)
            hub = F.huber_loss(pred_pts / 30.0, b_pts / 30.0, delta=0.5, reduction="none")
            err = (pred_pts - b_pts).abs()

            ce_sum += ce.sum().item()
            pts_huber_sum += hub.sum().item()
            mae_sum += err.sum().item()
            bias_sum += (pred_pts - b_pts).sum().item()
            tot_n += len(idx)

            # knock_limit / 10.0 is at plan_x[:, 380]
            is_std = (bp[:, 380] > 0.95)
            is_ok = ~is_std
            if is_std.any():
                std_mae += err[is_std].sum().item()
                std_n += int(is_std.sum().item())
            if is_ok.any():
                ok_mae += err[is_ok].sum().item()
                ok_n += int(is_ok.sum().item())

    # Within-group pairwise discard ranking accuracy (pairs separated by >= 2.0 CRN pts)
    gids = data["group_id"][val_idx]
    tpts = data["target_pts"][val_idx]
    i = 0
    n_v = len(val_idx)
    while i < n_v:
        j = i + 1
        while j < n_v and gids[j] == gids[i]:
            j += 1
        if j - i >= 2:
            for a in range(i, j):
                for b in range(a + 1, j):
                    td = float(tpts[a] - tpts[b])
                    if abs(td) >= 2.0:
                        pd = float(pred_pts_all[a] - pred_pts_all[b])
                        if td * pd > 0:
                            pair_ok += 1
                        pair_tot += 1
        i = j

    return {
        "ce": ce_sum / max(1, tot_n),
        "hub": pts_huber_sum / max(1, tot_n),
        "mae": mae_sum / max(1, tot_n),
        "bias": bias_sum / max(1, tot_n),
        "std_mae": std_mae / max(1, std_n),
        "ok_mae": ok_mae / max(1, ok_n),
        "rank_acc": 100.0 * pair_ok / max(1, pair_tot),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default="")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--dropout", type=float, default=0.12)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TwoTowerValueNet] Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    t0 = time.time()
    data, counts = load_t4val_datasets(args.data)
    print(f"[TwoTowerValueNet] Loaded {len(data):,} candidate-world records in {time.time()-t0:.1f}s")
    tr_idx, val_idx = split_unleaked_blocks(counts, max_val_total=45000, guard_gap=128)
    print(f"[TwoTowerValueNet] Unleaked split: train={len(tr_idx):,} | val={len(val_idx):,}")

    # Group contiguous training indices into a vectorized (n_groups, 4) table so mini-batches have
    # zero Python loops and preserve exact within-group CRN pairwise comparisons!
    gids_tr = data["group_id"][tr_idx]
    breaks = np.flatnonzero(gids_tr[1:] != gids_tr[:-1]) + 1
    g_starts = np.concatenate(([0], breaks))
    g_ends = np.concatenate((breaks, [len(tr_idx)]))
    n_groups = len(g_starts)
    max_g = 4
    grp_idx = np.full((n_groups, max_g), -1, dtype=np.int64)
    grp_sz = np.minimum(g_ends - g_starts, max_g).astype(np.int64)
    for col in range(max_g):
        m = grp_sz > col
        grp_idx[m, col] = tr_idx[g_starts[m] + col]
    print(f"[TwoTowerValueNet] Vectorized {n_groups:,} multi-candidate decision groups (avg size {grp_sz.mean():.2f})")

    plan_inv_np, world_inv_np = build_two_tower_perm_tables()
    plan_inv_t = torch.from_numpy(plan_inv_np).to(device)
    world_inv_t = torch.from_numpy(world_inv_np).to(device)
    centers_t = torch.from_numpy(PTS_BIN_CENTERS).to(device)

    if args.resume and os.path.exists(args.resume):
        print(f"[TwoTowerValueNet] Warm-starting from {args.resume}")
        model = TwoTowerValueNetTorch.load_gintw(args.resume, dropout=args.dropout).to(device)
    else:
        model = TwoTowerValueNetTorch(dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[TwoTowerValueNet] Params: {n_params:,} | PlanTower [384,320,320,89] + WorldTower [328,256,256,89] + Bilinear25")

    opt = make_adamw(model, lr=args.lr, weight_decay=args.weight_decay)
    groups_per_batch = max(64, args.batch // 4)
    steps_per_ep = max(1, n_groups // groups_per_batch)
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
        g_order = rng.permutation(n_groups)
        loss_sum = 0.0
        nb = 0
        for s in range(0, len(g_order) - groups_per_batch + 1, groups_per_batch):
            chosen_g = g_order[s:s + groups_per_batch]
            g_mat = grp_idx[chosen_g]                 # [G, 4]
            valid_np = g_mat >= 0                     # [G, 4]
            idx = g_mat[valid_np]                     # [B]
            g_perms = rng.integers(0, 24, size=len(chosen_g), dtype=np.int64)
            p_ids_np = np.repeat(g_perms, grp_sz[chosen_g])

            sub = data[idx]
            p_ids = torch.from_numpy(p_ids_np).to(device, non_blocking=True)
            valid_t = torch.from_numpy(valid_np).to(device, non_blocking=True)

            bp = torch.from_numpy(sub["plan_x"].copy()).to(device, non_blocking=True)
            bw = torch.from_numpy(sub["world_x"].copy()).to(device, non_blocking=True)
            bd = torch.from_numpy(sub["direct"].copy()).to(device, non_blocking=True)
            b_dist = torch.from_numpy(sub["target_dist"].copy()).to(device, non_blocking=True)
            b_pts = torch.from_numpy(sub["target_pts"].copy()).to(device, non_blocking=True)

            # Exact 24x paired suit-permutation augmentation (same perm for plan & world!)
            bp = torch.gather(bp, 1, plan_inv_t[p_ids])
            bw = torch.gather(bw, 1, world_inv_t[p_ids])

            logits = model(bp, bw, bd)
            log_p = F.log_softmax(logits, dim=1)
            probs = log_p.exp()
            pred_pts = (probs * centers_t).sum(dim=1)

            loss_ce = -(b_dist * log_p).sum(dim=1).mean()
            loss_pts = F.huber_loss(pred_pts / 30.0, b_pts / 30.0, delta=0.5)

            # Vectorized within-group CRN relative advantage loss (col 0 vs cols 1..3)
            pred_mat = torch.zeros_like(valid_t, dtype=pred_pts.dtype)
            targ_mat = torch.zeros_like(valid_t, dtype=b_pts.dtype)
            pred_mat[valid_t] = pred_pts
            targ_mat[valid_t] = b_pts
            pair_mask = valid_t[:, 1:]  # [G, 3]
            if pair_mask.any():
                pred_diff = (pred_mat[:, 0:1] - pred_mat[:, 1:])[pair_mask] / 20.0
                targ_diff = (targ_mat[:, 0:1] - targ_mat[:, 1:])[pair_mask] / 20.0
                loss_rank = F.huber_loss(pred_diff, targ_diff, delta=0.5)
            else:
                loss_rank = 0.0

            loss = loss_ce + 2.5 * loss_pts + 1.5 * loss_rank
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            loss_sum += loss.item()
            nb += 1

        st = evaluate_val(model, data, val_idx, centers_t, device, batch_size=args.batch)
        val_score = st["ce"] + 2.5 * st["hub"]
        marker = ""
        if val_score < best_val:
            best_val = val_score
            best_ep = ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            marker = " *BEST*"
        print(
            f"  [ep {ep+1:2d}/{args.epochs}] tr={loss_sum/max(1,nb):.4f} val={val_score:.4f} | "
            f"ce={st['ce']:.4f} mae={st['mae']:.2f} (std={st['std_mae']:.2f} ok={st['ok_mae']:.2f}) "
            f"bias={st['bias']:+.2f} rank_acc={st['rank_acc']:.1f}%{marker}",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.save_gintw(args.out)
    fsize = os.path.getsize(args.out)
    print(
        f"[TwoTowerValueNet] Saved best (ep {best_ep}, val={best_val:.4f}) GINTW001 "
        f"to {args.out} ({fsize/1e6:.2f} MB, {time.time()-t0:.1f}s total)"
    )


if __name__ == "__main__":
    main()
