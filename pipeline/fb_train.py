#!/usr/bin/env python3
# Copyright 2026 Mingyu Jeong (rathmango)
# Licensed under the Apache License, Version 2.0.
# Adapted from Hyper Grey's and MASIHA's Apache-2.0 fb_train.py, originally derived from
# J.d'Arc's (Bo Chen's) GamAM-MLP Apache-2.0 entry, adding configurable filter leak
# shifts (ks), recency sampling, optional even-step L1 coarse_relu QAT matching, and
# strict train vs trainval split isolation.
"""Deterministic single-thread CPU QAT trainer for one GamAM-PoT3 filter bank."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, List, Sequence, Tuple

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arms import (  # noqa: E402
    SESSIONS,
    configure_torch_determinism,
    enforce_determinism,
    load_all_permitted_sessions,
)

enforce_determinism()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

P_DEFAULT = 20
H1_DEFAULT = 96
H2_DEFAULT = 48
KHP_DEFAULT = 11
DROP_DEFAULT = 0.12
WIN_QMAX = 7.0


@torch.jit.script
def leaky_f64_jit(x: torch.Tensor, k: int) -> torch.Tensor:
    T = x.shape[0]
    C = x.shape[1]
    g = 1.0 / float(1 << k)
    a = 1.0 - g
    y = torch.empty((T, C), dtype=torch.float64)
    s = torch.zeros((C,), dtype=torch.float64)
    for t in range(T):
        s = a * s + g * x[t]
        y[t] = s
    return y


def build_fb_basis(sp_bool: np.ndarray, ks: Sequence[int], qs: Sequence[int]) -> List[torch.Tensor]:
    sp_t = torch.from_numpy(np.ascontiguousarray(sp_bool, dtype=np.float64))
    casc = []
    cur = sp_t
    for k in ks[:4]:
        cur = leaky_f64_jit(cur, int(k))
        casc.append(cur)
    lp = leaky_f64_jit(sp_t, int(ks[4]))
    raw = [casc[0], casc[1], casc[3], lp]
    return [(raw[j] * (2.0 ** (8 - int(qs[j])))).to(torch.float32) for j in range(4)]


class FixedGridQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, qmax: float, unit: float) -> torch.Tensor:
        return torch.round((x / unit).clamp(-qmax, qmax)) * unit

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> Tuple[torch.Tensor, None, None]:
        return g, None, None


class PoT3GridQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, unit: float, spars: float) -> torch.Tensor:
        u = x / unit
        au = u.abs()
        sgn = torch.sign(u)
        q = torch.zeros_like(au)
        q = torch.where(au >= 0.5, torch.ones_like(au), q)
        q = torch.where(au >= 1.5, torch.full_like(au, 2.0), q)
        q = torch.where(au >= 3.0, torch.full_like(au, 4.0), q)
        if spars > 0.0:
            thr = torch.quantile(au.detach().flatten(), spars)
            q = torch.where(au < thr, torch.zeros_like(au), q)
        return sgn * q * unit

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> Tuple[torch.Tensor, None, None]:
        return g, None, None


class ZeroBiasReLUQ(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, coarse_even: bool) -> torch.Tensor:
        xc = torch.clamp(x, 0.0, 127.0 / 16.0)
        if coarse_even:
            q = torch.clamp(torch.floor(xc * 8.0 + 0.5) * 2.0, 0.0, 127.0) / 16.0
        else:
            q = torch.floor(xc * 16.0 + 0.5) / 16.0
        ctx.save_for_backward(x)
        return q

    @staticmethod
    def backward(ctx: Any, g: torch.Tensor) -> Tuple[torch.Tensor, None]:
        (x,) = ctx.saved_tensors
        m = ((x > 0.0) & (x < 127.0 / 16.0)).float()
        return g * (m + 0.02 * (1.0 - m)), None


def make_toeplitz(T_len: int, k: int) -> torch.Tensor:
    a = 1.0 - 2.0 ** (-k)
    g = 2.0 ** (-k)
    idx = torch.arange(T_len)
    diff = idx[:, None] - idx[None, :]
    return torch.where(diff >= 0, (a ** diff.clamp(min=0).float()) * g, torch.zeros(T_len, T_len))


class GamAMPoT3(nn.Module):
    def __init__(
        self,
        nS: int,
        P_ch: int = P_DEFAULT,
        H1_sz: int = H1_DEFAULT,
        H2_sz: int = H2_DEFAULT,
        k3: int = 3,
        k5: int = 5,
        drop: float = DROP_DEFAULT,
        L: int = 256,
        l1_coarse_qat: bool = False,
    ) -> None:
        super().__init__()
        D = 4 * P_ch
        self.drop = drop
        self.l1_coarse_qat = l1_coarse_qat
        self.W_in = nn.Parameter(torch.randn(nS, 96, P_ch) * (1.2 / math.sqrt(96)))
        self.W1 = nn.Parameter(torch.randn(D, H1_sz) * math.sqrt(2.0 / D) * 0.45)
        self.W2 = nn.Parameter(torch.randn(H1_sz, H2_sz) * math.sqrt(2.0 / H1_sz) * 0.45)
        self.Wd0 = nn.Parameter(torch.randn(nS, H2_sz, 2) * 0.15)
        self.Wd3 = nn.Parameter(torch.randn(nS, H2_sz, 2) * 0.15)
        self.Wd5 = nn.Parameter(torch.randn(nS, H2_sz, 2) * 0.15)
        self.Wb = nn.Parameter(torch.zeros(nS, D, 2))
        self.register_buffer("M_k3", make_toeplitz(L, k3), persistent=False)
        self.register_buffer("M_k5", make_toeplitz(L, k5), persistent=False)

    def forward_seq(self, X_scales: List[torch.Tensor], s_idx: int, spars_now: float = 0.0) -> torch.Tensor:
        Win = FixedGridQuant.apply(self.W_in[s_idx], WIN_QMAX, 1.0 / 16.0)
        f = torch.cat([Xj @ Win for Xj in X_scales], dim=-1)
        f = torch.clamp(f, -8.0, 127.0 / 16.0)
        f_d = F.dropout(f, p=self.drop * 0.4, training=self.training) if self.drop > 0 else f
        w1 = PoT3GridQuant.apply(self.W1, 1.0 / 16.0, spars_now)
        h1 = ZeroBiasReLUQ.apply(f_d @ w1, self.l1_coarse_qat)
        if self.drop > 0 and self.training:
            h1 = F.dropout(h1, p=self.drop, training=True)
        w2 = PoT3GridQuant.apply(self.W2, 1.0 / 16.0, spars_now)
        h2 = ZeroBiasReLUQ.apply(h1 @ w2, False)
        if self.drop > 0 and self.training:
            h2 = F.dropout(h2, p=self.drop, training=True)
        wd0 = FixedGridQuant.apply(self.Wd0[s_idx], 127.0, 1.0 / 64.0)
        wd3 = FixedGridQuant.apply(self.Wd3[s_idx], 127.0, 1.0 / 64.0)
        wd5 = FixedGridQuant.apply(self.Wd5[s_idx], 127.0, 1.0 / 64.0)
        wb = FixedGridQuant.apply(self.Wb[s_idx], 127.0, 1.0 / 64.0)
        return (h2 @ wd0) + torch.matmul(self.M_k3, h2 @ wd3) + torch.matmul(self.M_k5, h2 @ wd5) + (f @ wb)


def train_filter_bank(
    data_dir: Path,
    out_npz: Path,
    seed: int = 2,
    ks: Sequence[int] = (3, 4, 5, 6, 8),
    qs: Sequence[int] = (8, 7, 7, 6),
    steps: int = 2400,
    sparsity: float = 0.0,
    recency: float = 0.0,
    l1_coarse_qat: bool = False,
    rk_train: Tuple[int, int] = (3, 5),
    split: str = "trainval",
) -> Path:
    """Train one GamAM-PoT3 filter bank on permitted splits and save integer weights."""
    configure_torch_determinism()
    t0 = time.time()
    loaded = load_all_permitted_sessions(data_dir, split=split, include_val_for_eval=False)

    X_all: List[List[torch.Tensor]] = []
    Y_norm: List[torch.Tensor] = []
    for sb in loaded:
        sp_fit = sb["spikes_fit"]
        vel_fit = sb["vel_fit"]
        ys = vel_fit.std(0)
        if np.any(ys <= 0):
            raise ValueError(f"{sb['session']}: zero velocity standard deviation in permitted split")
        X_all.append(build_fb_basis(sp_fit, ks, qs))
        Y_norm.append(torch.from_numpy((vel_fit / ys).astype(np.float32)))

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    nS = len(SESSIONS)
    L, warm, B_sz = 256, 48, 16
    model = GamAMPoT3(
        nS,
        P_DEFAULT,
        H1_DEFAULT,
        H2_DEFAULT,
        k3=int(rk_train[0]),
        k5=int(rk_train[1]),
        drop=DROP_DEFAULT,
        L=L,
        l1_coarse_qat=bool(l1_coarse_qat),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=1.5e-4)
    gen = torch.Generator().manual_seed(1000 + int(seed))
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.train()
    for st in range(steps):
        sp_now = float(sparsity) * min(1.0, st / max(1.0, 0.5 * steps))
        opt.zero_grad()
        tot_loss = torch.tensor(0.0)
        for si in range(nS):
            width = float(Y_norm[si].shape[0] - L)
            if width <= 0:
                raise ValueError(f"{SESSIONS[si]}: permitted split shorter than L={L}")
            if recency > 0.0:
                u = torch.rand(B_sz, generator=gen).double()
                h_ = float(recency) / math.log(2.0)
                rec = (h_ * torch.log1p(u * math.expm1(width / h_)) / width).clamp(0, 1)
                starts = (rec * width).long()
            else:
                starts = torch.randint(0, int(width), (B_sz,), generator=gen)
            xb = [torch.stack([Xj[st0 : st0 + L] for st0 in starts]) for Xj in X_all[si]]
            yb = torch.stack([Y_norm[si][st0 : st0 + L] for st0 in starts])
            pred = model.forward_seq(xb, si, spars_now=sp_now)
            tot_loss = tot_loss + torch.mean((pred[:, warm:] - yb[:, warm:]) ** 2)
        tot_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    ema[k].mul_(0.99).add_(v, alpha=0.01)
                else:
                    ema[k].copy_(v)

    model.load_state_dict(ema)
    with torch.no_grad():
        Win_int = torch.round((model.W_in * 16.0).clamp(-WIN_QMAX, WIN_QMAX)).numpy().astype(np.int32)
        W1_int = (PoT3GridQuant.apply(model.W1, 1.0 / 16.0, float(sparsity)) * 16.0).round().numpy().astype(np.int32)
        W2_int = (PoT3GridQuant.apply(model.W2, 1.0 / 16.0, float(sparsity)) * 16.0).round().numpy().astype(np.int32)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    meta_dict = {
        "P": P_DEFAULT,
        "H1": H1_DEFAULT,
        "H2": H2_DEFAULT,
        "ks": [int(x) for x in ks],
        "qs": [int(x) for x in qs],
        "rk3": int(rk_train[0]),
        "rk5": int(rk_train[1]),
        "khp": KHP_DEFAULT,
        "seed": int(seed),
        "steps": int(steps),
        "win_qmax": WIN_QMAX,
        "sparsity": float(sparsity),
        "recency": float(recency),
        "l1_coarse_qat": bool(l1_coarse_qat),
        "split": split,
    }
    np.savez(
        out_npz,
        Win=Win_int,
        W1=W1_int,
        W2=W2_int,
        sessions=np.array(SESSIONS),
        meta_json=np.array(json.dumps(meta_dict)),
    )
    print(
        f"[FB] Saved {out_npz} in {time.time() - t0:.1f}s "
        f"(seed={seed}, ks={list(ks)}, steps={steps}, l1_coarse_qat={l1_coarse_qat}, split={split})",
        flush=True,
    )
    return out_npz


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True, help="Path to sandbox NPZ folder")
    ap.add_argument("--output", type=Path, required=True, help="Output filter-bank .npz path")
    ap.add_argument("--seed", type=int, default=2, help="Filter-bank RNG seed")
    ap.add_argument("--ks", default="3,4,5,6,8", help="Five comma-separated filter stage leak shifts")
    ap.add_argument("--qs", default="8,7,7,6", help="Four comma-separated feature quantization shifts")
    ap.add_argument("--steps", type=int, default=2400, help="QAT steps")
    ap.add_argument("--sparsity", type=float, default=0.0, help="PoT3 hidden sparsity fraction")
    ap.add_argument("--recency", type=float, default=0.0, help="Recency half-life in bins (0 = uniform)")
    ap.add_argument("--l1-coarse-qat", action="store_true", help="Match coarse_relu even-step quantization in L1 QAT")
    ap.add_argument("--rk-train", default="3,5", help="Two comma-separated auxiliary QAT readout shifts")
    ap.add_argument("--split", choices=("train", "trainval"), default="trainval")
    args = ap.parse_args()

    ks = [int(x) for x in args.ks.split(",")]
    qs = [int(x) for x in args.qs.split(",")]
    rk_t = tuple(int(x) for x in args.rk_train.split(","))
    if len(ks) != 5 or len(qs) != 4 or len(rk_t) != 2:
        raise ValueError(f"Expected 5 ks, 4 qs, and 2 rk_train values; got {ks}, {qs}, {rk_t}")

    train_filter_bank(
        data_dir=args.data_dir,
        out_npz=args.output,
        seed=args.seed,
        ks=ks,
        qs=qs,
        steps=args.steps,
        sparsity=args.sparsity,
        recency=args.recency,
        l1_coarse_qat=args.l1_coarse_qat,
        rk_train=(rk_t[0], rk_t[1]),
        split=args.split,
    )


if __name__ == "__main__":
    main()
