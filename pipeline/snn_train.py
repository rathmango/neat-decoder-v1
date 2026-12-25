#!/usr/bin/env python3
# Copyright 2026 Mingyu Jeong (rathmango)
# Licensed under the Apache License, Version 2.0.
# Adapted from Hyper Grey's, MASIHA's, Akshobhya's, and smallwave's Apache-2.0
# snn_train.py and warm_grid8.py, adding ramped per-member quantile sparsity QAT
# on the deployed grid-8 weight lattice and strict train vs trainval split isolation.
"""Deterministic single-thread CPU manual-BPTT SNN trainer + sparse grid-8 QAT continuation."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
import torch.nn.functional as F  # noqa: E402

N_IN = 96
THETA = 256
WMAX = 127.0
OUT_SCALE = 4096.0


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(65536)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


class SNNTrainer:
    """K recurrent LIF members trained side by side on 1 CPU thread via exact manual BPTT."""

    def __init__(
        self,
        seeds: Sequence[int],
        H: int = 80,
        k1_spec: str = "4,5,6",
        k2_spec: Sequence[int] = (4, 6, 8),
        drop: float = 0.1,
        w_init: float = 40.0,
        ema_decay: float = 0.99,
        wd: float = 3e-4,
        aug: float = 0.3,
        clamp_w: bool = True,
        spk_pen: float = 0.0,
        spk_target: float = 0.0,
    ) -> None:
        configure_torch_determinism()
        K = len(seeds)
        nS = len(SESSIONS)
        self.K, self.H, self.nS = K, H, nS
        self.drop_p = float(drop)
        self.ema_decay = float(ema_decay)
        self.wd = float(wd)
        self.aug = float(aug)
        self.clamp_w = bool(clamp_w)
        self.spk_pen = float(spk_pen)
        self.spk_target = float(spk_target)

        self.k2 = torch.tensor([list(k2_spec)] * K, dtype=torch.float32)
        self.R = self.k2.shape[1]
        self.alpha = 1.0 - 2.0 ** (-self.k2)
        self.cr = 2.0 ** (-(self.k2 - self.k2[:, :1]))

        k1_parts = [[int(x) for x in part.split(",")] for part in k1_spec.split(";")]
        k1_parts = k1_parts * K if len(k1_parts) == 1 else k1_parts
        if len(k1_parts) != K:
            raise ValueError(f"Expected 1 or {K} semicolon-separated k1 groups, got {k1_spec!r}")
        self.k1 = torch.tensor(
            [[kp[(j * len(kp)) // H] for j in range(H)] for kp in k1_parts],
            dtype=torch.float32,
        )
        self.inv_kd = 2.0 ** (-self.k1)
        self.ck = 1.0 - self.inv_kd

        w1_l, wr_l, w2_l = [], [], []
        for s in seeds:
            g = torch.Generator().manual_seed(int(s))
            w1_l.append(torch.randn(N_IN, H, generator=g) * w_init)
            wr_l.append(torch.randn(H, H, generator=g) * w_init)
            w2_l.append(torch.randn(nS, H, 2 * self.R, generator=g) * w_init)

        self.P: Dict[str, torch.Tensor] = {
            "w1": torch.stack(w1_l),
            "wr": torch.stack(wr_l),
            "w2": torch.stack(w2_l),
            "bias": torch.zeros(K, nS, H),
            "g": torch.ones(K, nS, 2),
            "b": torch.zeros(K, nS, 2),
        }
        self.gen = torch.Generator().manual_seed(1000 + int(seeds[0]))
        self.m = {n: torch.zeros_like(p) for n, p in self.P.items()}
        self.v = {n: torch.zeros_like(p) for n, p in self.P.items()}
        self.ema = {n: p.clone() for n, p in self.P.items()}
        self.step_no = 0
        self.grid = False
        self.w1_spars_now = 0.0
        self.wr_spars_now = 0.0

    def quant(self, P: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q1 = lambda w: torch.round(w.clamp(-WMAX, WMAX))
        if self.grid:
            def q8_sp(w: torch.Tensor, sp: float) -> torch.Tensor:
                wq = torch.round(w.clamp(-120.0, 120.0) / 8.0) * 8.0
                if sp > 0.0:
                    out = []
                    for k in range(w.shape[0]):
                        au = w[k].abs().detach().flatten()
                        thr = torch.quantile(au, sp)
                        out.append(torch.where(w[k].abs() < thr, torch.zeros_like(wq[k]), wq[k]))
                    return torch.stack(out, 0)
                return wq

            return (
                q8_sp(P["w1"], self.w1_spars_now),
                q8_sp(P["wr"], self.wr_spars_now),
                q1(P["w2"]),
                q1(P["bias"]),
            )
        return q1(P["w1"]), q1(P["wr"]), q1(P["w2"]), q1(P["bias"])

    def filt(self, D: torch.Tensor, adjoint: bool = False) -> torch.Tensor:
        K, B, T, C = D.shape
        j = torch.arange(T, dtype=D.dtype)
        al = self.alpha.to(D.dtype).repeat_interleave(2, dim=1).reshape(K * C, 1)
        if adjoint:
            w = al ** j[None, :]
            pad = (0, T - 1)
        else:
            w = al ** (T - 1 - j)[None, :]
            pad = (T - 1, 0)
        x = D.permute(1, 0, 3, 2).reshape(B, K * C, T)
        y = F.conv1d(F.pad(x, pad), w[:, None, :], groups=K * C)
        return y.reshape(B, K, C, T).permute(1, 0, 3, 2)

    def combine(self, Yc: torch.Tensor) -> torch.Tensor:
        K, B, T, _ = Yc.shape
        return (Yc.reshape(K, B, T, self.R, 2) * self.cr.to(Yc.dtype)[:, None, None, :, None]).sum(3)

    def spread(self, GY: torch.Tensor) -> torch.Tensor:
        K, B, T, _ = GY.shape
        return (GY[:, :, :, None, :] * self.cr.to(GY.dtype)[:, None, None, :, None]).reshape(K, B, T, 2 * self.R)

    def forward(
        self,
        P: Dict[str, torch.Tensor],
        x: torch.Tensor,
        sess: torch.Tensor,
        train: bool,
        keep: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        W1, Wr, W2, Bi = self.quant(P)
        K, B, T, _ = x.shape
        cur = torch.einsum("kbti,kih->kbth", x, W1) + Bi[:, sess][:, :, None, :]
        v = torch.zeros(K, B, self.H, dtype=x.dtype)
        s = torch.zeros(K, B, self.H, dtype=x.dtype)
        inv_kd = self.inv_kd[:, None, :]
        Sl, VLl = [], []
        for t in range(T):
            drive = torch.baddbmm(cur[:, :, t], s, Wr)
            u = torch.addcmul(v, drive, keep[:, :, t]) if keep is not None else v + drive
            vl = u - torch.floor(u * inv_kd)
            s = (vl >= THETA).to(vl.dtype)
            v = vl - vl * s
            Sl.append(s)
            if train:
                VLl.append(vl)
        S = torch.stack(Sl, 2)
        W2s = W2[:, sess]
        D = torch.einsum("kbth,kbhc->kbtc", S, W2s)
        Y = self.combine(self.filt(D))
        pred = P["g"][:, sess][:, :, None, :] * Y / OUT_SCALE + P["b"][:, sess][:, :, None, :]
        return pred, S, (torch.stack(VLl, 2) if train else None), Y, (W1, Wr, W2s)

    def grads(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        sess: torch.Tensor,
        warm: int = 64,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        P = self.P
        K, B, T, _ = x.shape
        H, nS = self.H, self.nS
        keep = None
        if self.drop_p > 0:
            keep = (torch.rand(K, B, T, H, generator=self.gen) >= self.drop_p).to(x.dtype) / (1.0 - self.drop_p)
        if self.aug > 0:
            p = 1.0 - self.aug * torch.rand(K, B, 1, N_IN, generator=self.gen)
            x = x * (torch.rand(K, B, T, N_IN, generator=self.gen) < p).to(x.dtype) / (1.0 - self.aug / 2.0)
        pred, S, VL, Y, (W1, Wr, W2s) = self.forward(P, x, sess, True, keep)
        err = pred - y
        err[:, :, :warm] = 0
        n = B * (T - warm) * 2
        loss = (err * err).sum(dim=(1, 2, 3)) / n
        rate = S.sum(3).mean(dim=(1, 2))
        Gp = 2.0 * err / n
        onehot = F.one_hot(sess, nS).to(x.dtype)
        g_g = torch.einsum("kbtc,bs->ksc", Gp * Y / OUT_SCALE, onehot)
        g_b = torch.einsum("kbtc,bs->ksc", Gp, onehot)
        GY = Gp * P["g"][:, sess][:, :, None, :] / OUT_SCALE
        GD = self.filt(self.spread(GY), adjoint=True)
        g_w2 = torch.einsum("kbth,kbtc,bs->kshc", S, GD, onehot)
        GS = torch.einsum("kbtc,kbhc->kbth", GD, W2s)
        if self.spk_pen > 0.0:
            ex = (rate - self.spk_target).clamp(min=0.0)
            loss = loss + self.spk_pen * (ex * ex)
            GS = GS + (2.0 * self.spk_pen * ex / (B * T))[:, None, None, None]
        assert VL is not None
        X = (VL - THETA) / THETA
        SG = 1.0 / ((5.0 * X.abs() + 1.0) ** 2 * THETA)
        ck = self.ck[:, None, :]
        gv = torch.zeros(K, B, H, dtype=x.dtype)
        gdr = torch.zeros(K, B, H, dtype=x.dtype)
        WrT = Wr.transpose(1, 2).contiguous()
        out = [torch.empty(0)] * T
        for t in range(T - 1, -1, -1):
            gs = torch.baddbmm(GS[:, :, t], gdr, WrT)
            s, vl = S[:, :, t], VL[:, :, t]
            dvl = gv - gv * s + (gs - gv * vl) * SG[:, :, t]
            gv = dvl * ck
            gdr = gv * keep[:, :, t] if keep is not None else gv
            out[t] = gdr
        GDR = torch.stack(out, 2)
        g_w1 = torch.einsum("kbti,kbth->kih", x, GDR)
        g_bias = torch.einsum("kbth,bs->ksh", GDR, onehot)
        g_wr = torch.einsum("kbth,kbtj->khj", S[:, :, :-1], GDR[:, :, 1:])
        inr = lambda w: (w.abs() <= WMAX).to(w.dtype)
        G = {
            "w1": g_w1 * inr(P["w1"]),
            "wr": g_wr * inr(P["wr"]),
            "w2": g_w2 * inr(P["w2"]),
            "bias": g_bias * inr(P["bias"]),
            "g": g_g,
            "b": g_b,
        }
        return loss, rate, G

    def adam(self, G: Dict[str, torch.Tensor], lr_w: float, lr_gb: float = 1e-2) -> None:
        b1, b2, eps = 0.9, 0.999, 1e-8
        self.step_no += 1
        c1, c2 = 1.0 - b1 ** self.step_no, 1.0 - b2 ** self.step_no
        for n, p in self.P.items():
            g = G[n]
            self.m[n].mul_(b1).add_(g, alpha=1.0 - b1)
            self.v[n].mul_(b2).addcmul_(g, g, value=1.0 - b2)
            lr = lr_gb if n in ("g", "b") else lr_w
            p.addcdiv_(self.m[n] / c1, (self.v[n] / c2).sqrt_().add_(eps), value=-lr)
            if self.wd > 0 and n in ("w1", "wr"):
                p.mul_(1.0 - lr * self.wd)
            if self.clamp_w and n in ("w1", "wr", "w2", "bias"):
                p.clamp_(-WMAX, WMAX)
        d = min(self.ema_decay, self.step_no / (9.0 + self.step_no))
        for n, p in self.P.items():
            self.ema[n].mul_(d).add_(p, alpha=1.0 - d)


def _prepare_snn_tensors(
    data_dir: Path,
    split: str,
    existing_norms: Optional[List[Dict[str, torch.Tensor]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, torch.Tensor]]]:
    loaded = load_all_permitted_sessions(data_dir, split=split, include_val_for_eval=False)
    sess_tensors: List[Dict[str, Any]] = []
    norms: List[Dict[str, torch.Tensor]] = []
    for idx, sb in enumerate(loaded):
        X = sb["spikes_fit"].astype(np.float32)
        V = sb["vel_fit"].astype(np.float32)
        if existing_norms is not None:
            mu = existing_norms[idx]["mu"].numpy().astype(np.float32)
            sd = existing_norms[idx]["sd"].numpy().astype(np.float32)
        else:
            mu = np.round(V.astype(np.float64).mean(0), 8).astype(np.float32)
            sd = np.round(V.astype(np.float64).std(0), 8).astype(np.float32)
        Vn = ((V - mu) / sd).astype(np.float32)
        sess_tensors.append({"Xd": torch.from_numpy(X), "Yd": torch.from_numpy(Vn), "n": len(X)})
        norms.append({"mu": torch.from_numpy(mu), "sd": torch.from_numpy(sd)})
    return sess_tensors, norms


def run_stage1_base(
    data_dir: Path,
    raw_out: Path,
    seeds: Sequence[int],
    H: int = 80,
    k1_spec: str = "4,5,6",
    k2_spec: Sequence[int] = (4, 6, 8),
    steps: int = 3000,
    L: int = 512,
    chunks: int = 11,
    recency: float = 120000.0,
    split: str = "trainval",
    spk_pen: float = 0.0,
    spk_target: float = 0.0,
) -> Path:
    """Run Stage 1 manual-BPTT SNN base training and write `raw_out` checkpoint."""
    configure_torch_determinism()
    t0 = time.time()
    sess_tensors, norms = _prepare_snn_tensors(data_dir, split=split)
    trainer = SNNTrainer(
        seeds=seeds,
        H=H,
        k1_spec=k1_spec,
        k2_spec=k2_spec,
        spk_pen=spk_pen,
        spk_target=spk_target,
    )
    K = trainer.K
    warm_bins = 64

    for step in range(steps):
        xs, ys, idx = [], [], []
        for i, s in enumerate(sess_tensors):
            width = float(s["n"] - L)
            if width <= 0:
                raise ValueError(f"Session {SESSIONS[i]} has fewer bins ({s['n']}) than chunk length {L}")
            u = torch.rand(K, chunks, generator=trainer.gen)
            if recency > 0:
                h_ = recency / math.log(2.0)
                u = (h_ * torch.log1p(u.double() * math.expm1(width / h_)) / width).clamp(0, 1).to(u.dtype)
            starts = (u * width).long()
            rows = starts[:, :, None] + torch.arange(L)[None, None]
            xs.append(s["Xd"][rows])
            ys.append(s["Yd"][rows])
            idx.append(torch.full((chunks,), i, dtype=torch.long))
        loss, rate, G = trainer.grads(torch.cat(xs, 1), torch.cat(ys, 1), torch.cat(idx), warm=warm_bins)
        lr = 2.0 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps))))
        trainer.adam(G, lr_w=lr, lr_gb=1e-2)
        if (step + 1) % 500 == 0 or step == steps - 1:
            loss_str = " ".join(f"{v:.4f}" for v in loss.tolist())
            rate_str = " ".join(f"{v:.2f}" for v in rate.tolist())
            print(f"[SNN Stage 1] step {step + 1:4d}/{steps} | loss [{loss_str}] | spk/bin [{rate_str}] ({time.time() - t0:.1f}s)", flush=True)

    raw_ema = {n: p.cpu().clone() for n, p in trainer.ema.items()}
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "raw_params": raw_ema,
            "k1": trainer.k1.cpu(),
            "k2": trainer.k2.cpu(),
            "norm": norms,
            "meta": {
                "seeds": [int(x) for x in seeds],
                "H": int(H),
                "k1_spec": k1_spec,
                "k2_spec": [int(x) for x in k2_spec],
                "steps": int(steps),
                "L": int(L),
                "chunks": int(chunks),
                "recency": float(recency),
                "split": split,
                "spk_pen": float(spk_pen),
                "spk_target": float(spk_target),
                "stage1_elapsed_sec": round(time.time() - t0, 2),
            },
        },
        raw_out,
    )
    print(f"[SNN Stage 1] Saved {raw_out} (sha256={file_sha256(raw_out)[:16]}...)", flush=True)
    return raw_out


def run_stage2_sparse_grid8(
    data_dir: Path,
    raw_ckpt_path: Path,
    out_ckpt_path: Path,
    warm_seed: int = 13801,
    qat_steps: int = 600,
    qat_lr: float = 0.3,
    w1_sparsity: float = 0.55,
    wr_sparsity: float = 0.55,
    L: int = 512,
    warm_chunks: int = 8,
    split: str = "trainval",
    spk_pen: float = 0.0,
    spk_target: float = 0.0,
) -> Path:
    """Run Stage 2 sparsity-aware grid-8 QAT continuation from a saved Stage 1 `raw_ckpt_path`."""
    configure_torch_determinism()
    t0 = time.time()
    ck = torch.load(raw_ckpt_path, map_location="cpu", weights_only=True)
    meta = dict(ck["meta"])
    if meta.get("split") != split:
        raise ValueError(f"Split mismatch between Stage 1 checkpoint ({meta.get('split')}) and Stage 2 ({split})")

    sess_tensors, _ = _prepare_snn_tensors(data_dir, split=split, existing_norms=ck["norm"])
    cont = SNNTrainer(
        seeds=meta["seeds"],
        H=int(meta["H"]),
        k1_spec=str(meta["k1_spec"]),
        k2_spec=meta["k2_spec"],
        spk_pen=spk_pen,
        spk_target=spk_target,
    )
    torch.testing.assert_close(cont.k1, ck["k1"], rtol=0, atol=0)
    torch.testing.assert_close(cont.k2, ck["k2"], rtol=0, atol=0)
    for name, param in cont.P.items():
        param.copy_(ck["raw_params"][name])
        cont.ema[name].copy_(ck["raw_params"][name])
    cont.gen.manual_seed(int(warm_seed))
    cont.grid = True
    warm_bins = 64

    for step in range(qat_steps):
        ramp = min(1.0, (step + 1) / max(1.0, 0.55 * qat_steps))
        cont.w1_spars_now = float(w1_sparsity) * ramp
        cont.wr_spars_now = float(wr_sparsity) * ramp
        xs, ys, idx = [], [], []
        for i, s in enumerate(sess_tensors):
            width = float(s["n"] - L)
            u = torch.rand(cont.K, warm_chunks, generator=cont.gen).to(torch.float64)
            scale = 120000.0 / math.log(2.0)
            rec = (scale * torch.log1p(u * math.expm1(width / scale)) / width).clamp(0, 1).to(torch.float32)
            starts = (rec * width).long()
            rows = starts[..., None] + torch.arange(L)
            xs.append(s["Xd"][rows])
            ys.append(s["Yd"][rows])
            idx.append(torch.full((warm_chunks,), i, dtype=torch.long))
        loss, rate, G = cont.grads(torch.cat(xs, 1), torch.cat(ys, 1), torch.cat(idx), warm=warm_bins)
        denom = max(1, qat_steps - 1)
        lr_scale = 0.1 + 0.9 * (1.0 + math.cos(math.pi * step / denom)) / 2.0
        cont.adam(G, lr_w=lr_scale * qat_lr, lr_gb=lr_scale * 0.0015)
        if (step + 1) % 200 == 0 or step == qat_steps - 1:
            loss_str = " ".join(f"{v:.4f}" for v in loss.tolist())
            rate_str = " ".join(f"{v:.2f}" for v in rate.tolist())
            print(
                f"[SNN Stage 2 Grid8-QAT] step {step + 1:4d}/{qat_steps} | "
                f"sp=({cont.w1_spars_now:.2f},{cont.wr_spars_now:.2f}) | loss [{loss_str}] | spk/bin [{rate_str}] ({time.time() - t0:.1f}s)",
                flush=True,
            )

    cont.w1_spars_now = float(w1_sparsity)
    cont.wr_spars_now = float(wr_sparsity)
    qw1, qwr, _, qbi = cont.quant(cont.ema)
    final_params = {n: p.cpu().clone() for n, p in cont.ema.items()}
    final_params["w1_q8"] = qw1.cpu()
    final_params["wr_q8"] = qwr.cpu()
    final_params["bias_q"] = qbi.cpu()

    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    updated_meta = {
        **meta,
        "warm_seed": int(warm_seed),
        "qat_steps": int(qat_steps),
        "qat_lr": float(qat_lr),
        "w1_sparsity": float(w1_sparsity),
        "wr_sparsity": float(wr_sparsity),
        "qat_spk_pen": float(spk_pen),
        "qat_spk_target": float(spk_target),
        "stage2_elapsed_sec": round(time.time() - t0, 2),
        "raw_sha256": file_sha256(raw_ckpt_path),
    }
    torch.save(
        {
            "params": final_params,
            "raw_params": {k: v.cpu() for k, v in ck["raw_params"].items()},
            "k1": ck["k1"].cpu(),
            "k2": ck["k2"].cpu(),
            "norm": ck["norm"],
            "meta": updated_meta,
        },
        out_ckpt_path,
    )
    nnz_w1 = int((qw1 != 0).sum().item())
    nnz_wr = int((qwr != 0).sum().item())
    print(
        f"[SNN Stage 2 Grid8-QAT] Saved {out_ckpt_path} (nnz W1={nnz_w1}, Wr={nnz_wr}, "
        f"sha256={file_sha256(out_ckpt_path)[:16]}...)",
        flush=True,
    )
    return out_ckpt_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True, help="Path to sandbox NPZ folder")
    ap.add_argument("--out", type=Path, required=True, help="Output checkpoint path (.pt)")
    ap.add_argument("--raw-out", type=Path, default=None, help="Optional Stage-1 raw checkpoint path")
    ap.add_argument("--from-stage1", type=Path, default=None, help="Skip Stage 1 and continue from existing raw checkpoint")
    ap.add_argument("--stage1-only", action="store_true", help="Run Stage 1 only and write --out as raw checkpoint")
    ap.add_argument("--seeds", default="801,802,803", help="Comma-separated member seeds")
    ap.add_argument("--warm-seed", type=int, default=13801, help="Stage 2 QAT RNG seed")
    ap.add_argument("--H", type=int, default=80, help="Neurons per member")
    ap.add_argument("--k1", default="4,5,6", help="Leak shift specification (e.g. '4,5,6' or '3,4,5;4,5,6;5,6,7')")
    ap.add_argument("--k2", default="4,6,8", help="Training readout integrator shifts")
    ap.add_argument("--steps", type=int, default=3000, help="Stage 1 base training steps")
    ap.add_argument("--qat-steps", type=int, default=600, help="Stage 2 sparse grid-8 QAT continuation steps")
    ap.add_argument("--w1-sparsity", type=float, default=0.55, help="Target W1 sparsity fraction in [0, 1)")
    ap.add_argument("--wr-sparsity", type=float, default=0.55, help="Target Wr sparsity fraction in [0, 1)")
    ap.add_argument("--spk_pen", "--spk-pen", dest="spk_pen", type=float, default=0.0, help="Quadratic excess-spike penalty weight")
    ap.add_argument("--spk_target", "--spk-target", dest="spk_target", type=float, default=0.0, help="Target spikes/bin/member threshold for excess-spike penalty")
    ap.add_argument("--L", type=int, default=512, help="Chunk length in bins")
    ap.add_argument("--chunks", type=int, default=11, help="Chunks per session per Stage 1 step")
    ap.add_argument("--recency", type=float, default=120000.0, help="Recency half-life in bins")
    ap.add_argument("--split", choices=("train", "trainval"), default="trainval")
    args = ap.parse_args()

    seeds = [int(x) for x in args.seeds.split(",")]
    k2 = [int(x) for x in args.k2.split(",")]

    if args.stage1_only:
        run_stage1_base(
            data_dir=args.data_dir,
            raw_out=args.out,
            seeds=seeds,
            H=args.H,
            k1_spec=args.k1,
            k2_spec=k2,
            steps=args.steps,
            L=args.L,
            chunks=args.chunks,
            recency=args.recency,
            split=args.split,
            spk_pen=args.spk_pen,
            spk_target=args.spk_target,
        )
        return

    if args.from_stage1 is not None:
        raw_path = args.from_stage1
    else:
        raw_path = args.raw_out if args.raw_out is not None else args.out.with_name(args.out.stem + "_raw.pt")
        run_stage1_base(
            data_dir=args.data_dir,
            raw_out=raw_path,
            seeds=seeds,
            H=args.H,
            k1_spec=args.k1,
            k2_spec=k2,
            steps=args.steps,
            L=args.L,
            chunks=args.chunks,
            recency=args.recency,
            split=args.split,
            spk_pen=args.spk_pen,
            spk_target=args.spk_target,
        )

    run_stage2_sparse_grid8(
        data_dir=args.data_dir,
        raw_ckpt_path=raw_path,
        out_ckpt_path=args.out,
        warm_seed=args.warm_seed,
        qat_steps=args.qat_steps,
        w1_sparsity=args.w1_sparsity,
        wr_sparsity=args.wr_sparsity,
        L=args.L,
        split=args.split,
        spk_pen=args.spk_pen,
        spk_target=args.spk_target,
    )


if __name__ == "__main__":
    main()
