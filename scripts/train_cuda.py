#!/usr/bin/env python3
"""
CUDA GPU Trainer for Gin Against the House — Tier 3 ReBeL / Deep CFR Edition.
Reads binary datasets exported by `gin-train-tier3`, trains deep Residual SiLU MLPs
on NVIDIA CUDA (RTX 4080 with TF32 + AdamW + Cosine LR), and writes exact `GINNN001`
binary checkpoints directly loadable by the native Rust Apex engine.
"""

import argparse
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
VALUE_IN = 432
VALUE_OUT = 56
DW_BINS = 12


class ResSiLUMlp(nn.Module):
    """Exact PyTorch mirror of Rust `src/nn.rs::Mlp` (GINNN001 format)."""

    def __init__(self, dims):
        super().__init__()
        self.dims = list(dims)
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
            x = act + x if res else act
        return x

    def save_ginnn(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"GINNN001")
            f.write(struct.pack("<I", len(self.layers)))
            for lin, res in zip(self.layers, self.residuals):
                w = lin.weight.detach().cpu().numpy().astype("<f4")  # [out_dim, in_dim]
                b = lin.bias.detach().cpu().numpy().astype("<f4")    # [out_dim]
                out_d, in_d = w.shape
                f.write(struct.pack("<IIB", in_d, out_d, 1 if res else 0))
                f.write(w.tobytes())
                f.write(b.tobytes())

    @classmethod
    def load_ginnn(cls, path):
        with open(path, "rb") as f:
            magic = f.read(8)
            assert magic == b"GINNN001", f"Bad magic: {magic}"
            (n_layers,) = struct.unpack("<I", f.read(4))
            dims = []
            specs = []
            for li in range(n_layers):
                in_d, out_d, res_flag = struct.unpack("<IIB", f.read(9))
                if li == 0:
                    dims.append(in_d)
                dims.append(out_d)
                w = np.frombuffer(f.read(in_d * out_d * 4), dtype="<f4").reshape(out_d, in_d).copy()
                b = np.frombuffer(f.read(out_d * 4), dtype="<f4").copy()
                specs.append((w, b, bool(res_flag)))
        model = cls(dims)
        with torch.no_grad():
            for li, (w, b, res_flag) in enumerate(specs):
                model.layers[li].weight.copy_(torch.from_numpy(w))
                model.layers[li].bias.copy_(torch.from_numpy(b))
                model.residuals[li] = res_flag
        return model


def unpack_u64_52(masks_u64: np.ndarray) -> np.ndarray:
    """Vectorized unpack of N uint64 bitmasks into [N, 52] float32 array."""
    shifts = np.arange(52, dtype=np.uint64)[None, :]
    return ((masks_u64[:, None] >> shifts) & np.uint64(1)).astype(np.float32)


def load_belief_datasets(paths):
    dt = np.dtype([
        ("x", "<f4", (BELIEF_IN,)),
        ("unseen", "<u8"),
        ("opp", "<u8"),
        ("danger", "<u8"),
        ("bin", "u1"),
        ("dw", "u1"),
    ], align=False)
    xs, uns, opps, dangs, bins, dws = [], [], [], [], [], []
    for p in paths:
        with open(p, "rb") as f:
            (n,) = struct.unpack("<I", f.read(4))
            arr = np.fromfile(f, dtype=dt, count=n)
        xs.append(arr["x"])
        uns.append(arr["unseen"])
        opps.append(arr["opp"])
        dangs.append(arr["danger"])
        bins.append(arr["bin"])
        dws.append(arr["dw"])
    return (
        np.concatenate(xs, axis=0),
        np.concatenate(uns, axis=0),
        np.concatenate(opps, axis=0),
        np.concatenate(dangs, axis=0),
        np.concatenate(bins, axis=0),
        np.concatenate(dws, axis=0),
    )


def load_value_datasets(paths):
    dt = np.dtype([
        ("x", "<f4", (VALUE_IN,)),
        ("wp", "<f4"),
        ("pts", "<f4"),
        ("gin", "<f4"),
        ("ka", "<f4"),
        ("flags", "u1"),
        ("pmask", "<u8"),
        ("pprobs", "<f4", (52,)),
    ], align=False)
    chunks = []
    for p in paths:
        with open(p, "rb") as f:
            (n,) = struct.unpack("<I", f.read(4))
            chunks.append(np.fromfile(f, dtype=dt, count=n))
    return np.concatenate(chunks, axis=0)


def train_belief(args, device):
    t0 = time.time()
    x, unseen, opp, danger, dw_bin, dw = load_belief_datasets(args.data)
    n = len(x)
    print(f"[CUDA BeliefNet] Loaded {n:,} samples in {time.time()-t0:.1f}s")

    # Shuffle & split train/val
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)
    val_n = min(max(n // 20, 4096), 40000)
    val_idx = perm[:val_n]
    tr_idx = perm[val_n:]

    dims = [BELIEF_IN] + [int(d) for d in args.hidden.split(",")] + [BELIEF_OUT]
    if args.resume and os.path.exists(args.resume):
        print(f"[CUDA BeliefNet] Warm-starting from {args.resume}")
        model = ResSiLUMlp.load_ginnn(args.resume).to(device)
    else:
        model = ResSiLUMlp(dims).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[CUDA BeliefNet] Arch={model.dims} ({n_params:,} params) on {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_ep = max(1, len(tr_idx) // args.batch)
    total_steps = steps_per_ep * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.08, anneal_strategy="cos"
    )

    for ep in range(args.epochs):
        model.train()
        ep_perm = rng.permutation(tr_idx)
        loss_sum = 0.0
        nb = 0
        for s in range(0, len(ep_perm) - args.batch + 1, args.batch):
            idx = ep_perm[s:s + args.batch]
            bx = torch.from_numpy(x[idx]).to(device, non_blocking=True)
            b_un = torch.from_numpy(unpack_u64_52(unseen[idx])).to(device, non_blocking=True)
            b_op = torch.from_numpy(unpack_u64_52(opp[idx])).to(device, non_blocking=True)
            b_dg = torch.from_numpy(unpack_u64_52(danger[idx])).to(device, non_blocking=True)
            b_bin = torch.from_numpy(dw_bin[idx].astype(np.int64)).to(device, non_blocking=True)
            b_dw = torch.from_numpy((dw[idx].astype(np.float32) / 60.0)).to(device, non_blocking=True)

            out = model(bx)
            # 1. Masked hold BCE over unseen cards
            hold_bce = F.binary_cross_entropy_with_logits(out[:, :52], b_op, reduction="none")
            denom = b_un.sum(dim=1).clamp_min(1.0)
            loss_hold = ((hold_bce * b_un).sum(dim=1) / denom).mean()
            # 2. Card danger BCE
            loss_dang = F.binary_cross_entropy_with_logits(out[:, 52:104], b_dg)
            # 3. 12-bin deadwood Cross-Entropy
            loss_bin = F.cross_entropy(out[:, 104:116], b_bin)
            # 4. Scalar expected deadwood Huber
            loss_dw = F.huber_loss(out[:, 116], b_dw, delta=0.25)

            loss = loss_hold + 0.70 * loss_dang + 0.65 * loss_bin + 1.2 * loss_dw
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            loss_sum += loss.item()
            nb += 1

        # Validation
        model.eval()
        vh, vd, vb, vmae, vcnt = 0.0, 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for s in range(0, len(val_idx), args.batch):
                idx = val_idx[s:s + args.batch]
                bx = torch.from_numpy(x[idx]).to(device)
                b_un = torch.from_numpy(unpack_u64_52(unseen[idx])).to(device)
                b_op = torch.from_numpy(unpack_u64_52(opp[idx])).to(device)
                b_dg = torch.from_numpy(unpack_u64_52(danger[idx])).to(device)
                b_bin = torch.from_numpy(dw_bin[idx].astype(np.int64)).to(device)
                b_dw = torch.from_numpy(dw[idx].astype(np.float32)).to(device)
                out = model(bx)
                bs = len(idx)
                hb = F.binary_cross_entropy_with_logits(out[:, :52], b_op, reduction="none")
                vh += ((hb * b_un).sum(dim=1) / b_un.sum(dim=1).clamp_min(1.0)).sum().item()
                vd += F.binary_cross_entropy_with_logits(out[:, 52:104], b_dg, reduction="sum").item() / 52.0
                vb += F.cross_entropy(out[:, 104:116], b_bin, reduction="sum").item()
                vmae += (out[:, 116] * 60.0 - b_dw).abs().sum().item()
                vcnt += bs
        print(
            f"  [BeliefNet ep {ep+1:2d}/{args.epochs}] train={loss_sum/max(1,nb):.4f} | "
            f"val hold_bce={vh/vcnt:.4f} danger_bce={vd/vcnt:.4f} bin_ce={vb/vcnt:.4f} dw_mae={vmae/vcnt:.2f} pts"
        )

    model.save_ginnn(args.out)
    print(f"[CUDA BeliefNet] Saved GINNN001 checkpoint to {args.out} ({time.time()-t0:.1f}s total)")


def train_value(args, device):
    t0 = time.time()
    arr = load_value_datasets(args.data)
    n = len(arr)
    print(f"[CUDA ValueNet] Loaded {n:,} samples in {time.time()-t0:.1f}s")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)
    val_n = min(max(n // 20, 4096), 40000)
    val_idx = perm[:val_n]
    tr_idx = perm[val_n:]

    dims = [VALUE_IN] + [int(d) for d in args.hidden.split(",")] + [VALUE_OUT]
    if args.resume and os.path.exists(args.resume):
        print(f"[CUDA ValueNet] Warm-starting from {args.resume}")
        model = ResSiLUMlp.load_ginnn(args.resume).to(device)
    else:
        model = ResSiLUMlp(dims).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[CUDA ValueNet] Arch={model.dims} ({n_params:,} params) on {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_ep = max(1, len(tr_idx) // args.batch)
    total_steps = steps_per_ep * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.08, anneal_strategy="cos"
    )

    for ep in range(args.epochs):
        model.train()
        ep_perm = rng.permutation(tr_idx)
        loss_sum = 0.0
        nb = 0
        for s in range(0, len(ep_perm) - args.batch + 1, args.batch):
            idx = ep_perm[s:s + args.batch]
            sub = arr[idx]
            bx = torch.from_numpy(sub["x"].copy()).to(device, non_blocking=True)
            b_wp = torch.from_numpy(sub["wp"].copy()).to(device, non_blocking=True)
            b_pts = torch.from_numpy(sub["pts"].copy()).to(device, non_blocking=True)
            b_gin = torch.from_numpy(sub["gin"].copy()).to(device, non_blocking=True)
            b_ka = torch.from_numpy(sub["ka"].copy()).to(device, non_blocking=True)
            b_has_ka = torch.from_numpy(((sub["flags"] & 1) != 0).astype(np.float32)).to(device, non_blocking=True)
            b_has_pol = torch.from_numpy(((sub["flags"] & 2) != 0).astype(np.float32)).to(device, non_blocking=True)
            b_pmask = torch.from_numpy(unpack_u64_52(sub["pmask"])).to(device, non_blocking=True)
            b_pprobs = torch.from_numpy(sub["pprobs"].copy()).to(device, non_blocking=True)

            out = model(bx)
            loss_wp = F.binary_cross_entropy_with_logits(out[:, 0], b_wp)
            loss_pts = F.huber_loss(out[:, 1], b_pts, delta=0.5)
            loss_gin = F.binary_cross_entropy_with_logits(out[:, 2], b_gin)
            ka_err = F.huber_loss(out[:, 3], b_ka, delta=0.5, reduction="none")
            loss_ka = (ka_err * b_has_ka).sum() / b_has_ka.sum().clamp_min(1.0)

            # Masked softmax cross-entropy for CFR policy head
            pol_logits = out[:, 4:56].masked_fill(b_pmask < 0.5, -1e9)
            log_p = F.log_softmax(pol_logits, dim=1)
            pol_ce = -(b_pprobs * log_p.clamp_min(-30.0)).sum(dim=1)
            loss_pol = (pol_ce * b_has_pol).sum() / b_has_pol.sum().clamp_min(1.0)

            loss = 1.4 * loss_wp + 0.9 * loss_pts + 0.35 * loss_gin + 0.6 * loss_ka + 0.35 * loss_pol
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            loss_sum += loss.item()
            nb += 1

        # Validation
        model.eval()
        vbrier, vmae, vpol, vcnt = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for s in range(0, len(val_idx), args.batch):
                idx = val_idx[s:s + args.batch]
                sub = arr[idx]
                bx = torch.from_numpy(sub["x"].copy()).to(device)
                b_wp = torch.from_numpy(sub["wp"].copy()).to(device)
                b_pts = torch.from_numpy(sub["pts"].copy()).to(device)
                b_pmask = torch.from_numpy(unpack_u64_52(sub["pmask"])).to(device)
                b_pprobs = torch.from_numpy(sub["pprobs"].copy()).to(device)
                out = model(bx)
                wp_pred = torch.sigmoid(out[:, 0])
                vbrier += ((wp_pred - b_wp) ** 2).sum().item()
                vmae += ((out[:, 1] - b_pts) * 40.0).abs().sum().item()
                pol_logits = out[:, 4:56].masked_fill(b_pmask < 0.5, -1e9)
                log_p = F.log_softmax(pol_logits, dim=1)
                vpol += (-(b_pprobs * log_p.clamp_min(-30.0)).sum(dim=1)).sum().item()
                vcnt += len(idx)
        print(
            f"  [ValueNet  ep {ep+1:2d}/{args.epochs}] train={loss_sum/max(1,nb):.4f} | "
            f"val wp_brier={vbrier/vcnt:.4f} pts_mae={vmae/vcnt:.2f} pol_ce={vpol/vcnt:.4f}"
        )

    model.save_ginnn(args.out)
    print(f"[CUDA ValueNet] Saved GINNN001 checkpoint to {args.out} ({time.time()-t0:.1f}s total)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["belief", "value"], required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default="")
    ap.add_argument("--hidden", default="512,512,384")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    if args.task == "belief":
        train_belief(args, device)
    else:
        train_value(args, device)


if __name__ == "__main__":
    main()
