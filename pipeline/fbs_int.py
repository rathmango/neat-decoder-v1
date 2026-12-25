# Copyright 2026 Mingyu Jeong (rathmango)
# Licensed under the Apache License, Version 2.0.
# Modified from Hyper Grey's and MASIHA's Apache-2.0 fbs_int.py (built on smallwave's
# intfb.py and J.d'Arc's GamAM-MLP, Apache-2.0) to support configurable per-bank
# filter leak shifts (ks) and 3-tap / 4-tap shared temporal readout integrators.
"""Bit-exact int64 reference model of rtl/neat_fb.v and neat_fb_readout."""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

DEFAULT_K: Tuple[int, int, int, int, int] = (3, 4, 5, 6, 8)
DEFAULT_QS: Tuple[int, int, int, int] = (8, 7, 7, 6)
TAPS: Tuple[int, int, int, int] = (0, 1, 3, 4)
F_BITS = 8
DEFAULT_DB: Tuple[int, int, int, int] = (2, 2, 1, 2)
DEFAULT_RK: Tuple[int, int] = (4, 7)


def imm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact integer matrix product through float64 (all partial sums << 2^53)."""
    return np.rint(np.asarray(a, dtype=np.float64) @ np.asarray(b, dtype=np.float64)).astype(np.int64)


@torch.jit.script
def _filters_jit(d: torch.Tensor, k0: int, k1: int, k2: int, k3: int, k4: int, f_bits: int) -> torch.Tensor:
    T = d.shape[0]
    C = d.shape[1]
    z0 = torch.zeros(C, dtype=torch.int64)
    z1 = torch.zeros(C, dtype=torch.int64)
    z2 = torch.zeros(C, dtype=torch.int64)
    z3 = torch.zeros(C, dtype=torch.int64)
    z4 = torch.zeros(C, dtype=torch.int64)
    S = torch.empty((5, T, C), dtype=torch.int64)
    dF = d << f_bits
    for t in range(T):
        x = dF[t]
        z0 = z0 + x - (z0 >> k0)
        s0 = z0 >> k0
        S[0, t] = s0
        z1 = z1 + s0 - (z1 >> k1)
        s1 = z1 >> k1
        S[1, t] = s1
        z2 = z2 + s1 - (z2 >> k2)
        s2 = z2 >> k2
        S[2, t] = s2
        z3 = z3 + s2 - (z3 >> k3)
        S[3, t] = z3 >> k3
        z4 = z4 + x - (z4 >> k4)
        S[4, t] = z4 >> k4
    return S


def filters(d: np.ndarray, ks: Sequence[int] = DEFAULT_K) -> np.ndarray:
    """Run the 5-stage causal filter recurrences (4 cascaded + 1 parallel slow stage) from reset."""
    k0, k1, k2, k3, k4 = (int(x) for x in ks)
    dt = torch.from_numpy(np.ascontiguousarray(d, dtype=np.int64))
    return _filters_jit(dt, k0, k1, k2, k3, k4, F_BITS).numpy()


def features(S: np.ndarray, qs: Sequence[int] = DEFAULT_QS) -> Tuple[np.ndarray, int]:
    """Quantize selected filter stages (0, 1, 3, 4) into signed 8-bit features [-128, 127]."""
    out = []
    clips = 0
    for j, q in zip(TAPS, qs):
        m = F_BITS - (8 - int(q))
        v = (S[j] + (1 << (m - 1))) >> m
        clips += int(((v > 127) | (v < -128)).sum())
        out.append(np.clip(v, -128, 127))
    return np.concatenate(out, axis=1), clips


@torch.jit.script
def _sent_block_jit(v: torch.Tensor, n_int: int) -> torch.Tensor:
    T = v.shape[0]
    C = v.shape[1]
    o = torch.empty_like(v)
    s = torch.zeros(C, dtype=torch.int64)
    for t in range(T):
        x = v[t]
        s = torch.where(torch.abs(x - s) >= n_int, x, s)
        o[t] = s
    return o


def sent(f: np.ndarray, db: Sequence[int] = DEFAULT_DB) -> np.ndarray:
    """Apply dead-band thresholds per feature block relative to reset state 0."""
    if len(db) != 4 or f.shape[1] % len(db) != 0:
        raise ValueError(f"Expected 4-block dead-band tuple dividing feature width {f.shape[1]}, got db={list(db)}")
    C = f.shape[1] // len(db)
    g = np.ascontiguousarray(f, dtype=np.int64).copy()
    for b, n in enumerate(db):
        n_int = int(n)
        if n_int > 1:
            vt = torch.from_numpy(g[:, b * C : (b + 1) * C])
            g[:, b * C : (b + 1) * C] = _sent_block_jit(vt, n_int).numpy()
    return g


def replay(
    spikes: np.ndarray,
    Win: np.ndarray,
    W1: np.ndarray,
    W2: np.ndarray,
    ks: Sequence[int] = DEFAULT_K,
    qs: Sequence[int] = DEFAULT_QS,
    db: Sequence[int] = DEFAULT_DB,
    l1_coarse: bool = True,
    stats: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Replay hidden layer 2 activations h2 (T, H2) in [0, 127] from reset."""
    x = np.asarray(spikes) > 0
    d = imm(x, Win)
    S = filters(d, ks=ks)
    f_raw, fc = features(S, qs=qs)
    f_sent = sent(f_raw, db=db)
    a1 = imm(f_sent, W1)
    if l1_coarse:
        h1_even = ((a1 + 16) >> 5) * 2
        h1 = np.where(a1 < 0, 0, np.where(h1_even > 127, 127, h1_even))
    else:
        h1 = np.clip((a1 + 8) >> 4, 0, 127)
    a2 = imm(h1, W2)
    h2 = np.clip((a2 + 8) >> 4, 0, 127)
    if stats is not None:
        ch = lambda v: float((v[1:] != v[:-1]).sum(1).mean()) if len(v) > 1 else 0.0
        stats.update(
            drive=int(np.abs(d).max()) if d.size else 0,
            filt=int(np.abs(S).max()) if S.size else 0,
            f_clips=fc,
            a1=int(np.abs(a1).max()) if a1.size else 0,
            a2=int(np.abs(a2).max()) if a2.size else 0,
            h1=int(h1.max()) if h1.size else 0,
            h2=int(h2.max()) if h2.size else 0,
            changed=(round(ch(f_sent), 2), round(ch(h1), 2), round(ch(h2), 2)),
        )
    return h2


def replay_dual(
    spikes: np.ndarray,
    Win_a: np.ndarray,
    W1_a: np.ndarray,
    W2_a: np.ndarray,
    Win_b: np.ndarray,
    W1_b: np.ndarray,
    W2_b: np.ndarray,
    ks_a: Sequence[int] = DEFAULT_K,
    ks_b: Sequence[int] = DEFAULT_K,
    qs_a: Sequence[int] = DEFAULT_QS,
    qs_b: Sequence[int] = DEFAULT_QS,
    fb_db_a: Sequence[int] = DEFAULT_DB,
    fb_db_b: Optional[Sequence[int]] = None,
    l1_coarse: bool = True,
    stats_a: Optional[Dict[str, Any]] = None,
    stats_b: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Replay both filter banks with independent dead-band tuples `fb_db_a` and `fb_db_b`."""
    eff_db_b = fb_db_a if fb_db_b is None else fb_db_b
    h_a = replay(spikes, Win_a, W1_a, W2_a, ks=ks_a, qs=qs_a, db=fb_db_a, l1_coarse=l1_coarse, stats=stats_a)
    h_b = replay(spikes, Win_b, W1_b, W2_b, ks=ks_b, qs=qs_b, db=eff_db_b, l1_coarse=l1_coarse, stats=stats_b)
    return h_a, h_b


@torch.jit.script
def _readout_dots_jit(
    dots_sum: torch.Tensor,
    scales_t: torch.Tensor,
    rks_t: torch.Tensor,
    hp: int,
) -> Tuple[torch.Tensor, int, int]:
    n_taps = dots_sum.shape[0]
    T = dots_sum.shape[1]
    Y = torch.zeros((T, 2), dtype=torch.int64)
    z = torch.zeros((n_taps - 1, 2), dtype=torch.int64)
    lp = torch.zeros(2, dtype=torch.int64)
    max_z = 0
    max_y = 0
    s0 = int(scales_t[0].item())
    n_int = n_taps - 1
    for t in range(T):
        yx = int(dots_sum[0, t, 0].item()) >> s0
        yy = int(dots_sum[0, t, 1].item()) >> s0
        for j in range(n_int):
            rk = int(rks_t[j].item())
            sj = int(scales_t[j + 1].item())
            zx = int(z[j, 0].item()) + int(dots_sum[j + 1, t, 0].item()) - (int(z[j, 0].item()) >> rk)
            zy = int(z[j, 1].item()) + int(dots_sum[j + 1, t, 1].item()) - (int(z[j, 1].item()) >> rk)
            z[j, 0] = zx
            z[j, 1] = zy
            yx = yx + (zx >> sj)
            yy = yy + (zy >> sj)
            az = abs(zx) if abs(zx) >= abs(zy) else abs(zy)
            if az > max_z:
                max_z = az
        ay = abs(yx) if abs(yx) >= abs(yy) else abs(yy)
        if ay > max_y:
            max_y = ay
        if hp > 0:
            ox = yx - (int(lp[0].item()) >> hp)
            oy = yy - (int(lp[1].item()) >> hp)
            lp[0] = int(lp[0].item()) + ox
            lp[1] = int(lp[1].item()) + oy
        else:
            ox = yx
            oy = yy
        Y[t, 0] = ox
        Y[t, 1] = oy
    return Y, max_z, max_y


def readout_dots(
    dots_sum: np.ndarray,
    scales: Sequence[int],
    rks: Sequence[int],
    hp: int,
    stats: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Shared temporal readout integrators + high-pass filter over summed bank dot products.

    `dots_sum` has shape `(n_taps, T, 2)`, `scales` has length `n_taps`, and `rks` has length
    `n_taps - 1` (e.g., `rks=(4, 7)` for 3-tap `(0, 4, 7)` or `rks=(2, 4, 7)` for 4-tap `(0, 2, 4, 7)`).
    """
    n_taps, _, _ = dots_sum.shape
    s_list = [int(v) for v in scales]
    rk_list = [int(v) for v in rks]
    if len(s_list) != n_taps or len(rk_list) != n_taps - 1:
        raise ValueError(f"Mismatched filter readout shapes: n_taps={n_taps}, scales={s_list}, rks={rk_list}")

    Y_t, max_z, max_y = _readout_dots_jit(
        torch.from_numpy(np.ascontiguousarray(dots_sum, dtype=np.int64)),
        torch.tensor(s_list, dtype=torch.int64),
        torch.tensor(rk_list, dtype=torch.int64),
        int(hp),
    )
    if stats is not None:
        stats["u"] = int(np.abs(dots_sum).max()) if dots_sum.size else 0
        stats["z_max"] = int(max_z)
        stats["y"] = int(max_y)
    return Y_t.numpy()


def readout(
    h2_concat: np.ndarray,
    V_concat: np.ndarray,
    scales: Sequence[int],
    filter_taps: Sequence[int],
    hp: int,
    stats: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Compute dual-bank readout output (T, 2) from concatenated H2 activations (T, 2*H2)."""
    n_taps = len(filter_taps)
    if V_concat.shape[0] != n_taps:
        raise ValueError(f"Expected V_concat leading dim {n_taps}, got {V_concat.shape}")
    dots_sum = np.stack([imm(h2_concat, V_concat[j]) for j in range(n_taps)], axis=0)
    rks = [int(t) for t in filter_taps[1:]]
    return readout_dots(dots_sum, scales=scales, rks=rks, hp=hp, stats=stats)


def check_widths(
    st: Dict[str, Any],
    aib: int = 13,
    sb: int = 16,
    aw: int = 16,
    ub: int = 24,
    yb: int = 29,
) -> None:
    """Assert that every simulated filter-bank and readout state stays strictly inside RTL bit widths."""
    lim: Dict[str, int] = {
        "drive": 1 << (aib - 1),
        "filt": 1 << (sb - 1),
        "a1": 1 << (aw - 1),
        "a2": 1 << (aw - 1),
    }
    if "u" in st:
        # Each bank's ur is UB=24 bits signed; summed u is UB+1=25 bits signed; integrators z & y are YB=29 bits signed.
        lim.update(
            u=1 << ub,
            z_max=1 << (yb - 1),
            y=1 << (yb - 1),
        )
    bad = {k: (st[k], limit) for k, limit in lim.items() if k in st and int(st[k]) >= limit}
    if bad:
        raise ValueError(f"Filter-bank RTL register width overflow detected: {bad}")
