# Copyright 2026 Mingyu Jeong (rathmango)
# Licensed under the Apache License, Version 2.0.
# Adapted from Hyper Grey's, MASIHA's, Akshobhya's, and smallwave's Apache-2.0 snn_m2.py.
"""Bit-exact integer reference model of rtl/neat_snn.v + fast TorchScript raster replay."""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import torch


def sat(x: np.ndarray, m: int) -> np.ndarray:
    return np.clip(x, -m - 1, m)


class M2:
    """Reference step-by-step integer model of rtl/neat_snn.v."""

    def __init__(
        self,
        W1: np.ndarray,
        Wr: np.ndarray,
        B: np.ndarray,
        W2: np.ndarray,
        k1: Sequence[int] | int = 4,
        k2: Sequence[int] = (3, 5),
        s2: Sequence[int] = (0, 0),
        theta: int = 256,
        v_bits: int = 14,
        hp: int = 11,
        w_bits: int = 12,
    ) -> None:
        self.W1 = np.asarray(W1, dtype=np.int64)
        self.Wr = np.asarray(Wr, dtype=np.int64)
        self.B = np.asarray(B, dtype=np.int64)
        self.W2 = np.asarray(W2, dtype=np.int64)
        self.H = self.W1.shape[1]
        self.R = self.W2.shape[0]
        self.k2 = np.asarray(k2, dtype=np.int64).reshape(self.R, 1)
        self.s2 = np.asarray(s2, dtype=np.int64).reshape(self.R, 1)
        self.o_max = (1 << (int(w_bits) + 3 + self.k2)) - 1
        self.theta = int(theta)
        self.hp = int(hp)
        self.k1 = np.broadcast_to(np.asarray(k1, dtype=np.int64), (self.H,)).copy()
        self.v_max = (1 << (int(v_bits) - 1)) - 1
        self.reset()

    def reset(self) -> None:
        self.v = np.zeros(self.H, dtype=np.int64)
        self.o = np.zeros((self.R, 2), dtype=np.int64)
        self.lp = np.zeros(2, dtype=np.int64)

    def hidden_step(self, active: np.ndarray) -> np.ndarray:
        v = self.v
        for c in active:
            v = sat(v + self.W1[c], self.v_max)
        v = sat(v + self.B, self.v_max)
        vl = v - (v >> self.k1)
        s = vl >= self.theta
        v = np.where(s, 0, vl)
        for k in np.flatnonzero(s):
            v = sat(v + self.Wr[k], self.v_max)
        self.v = v
        return s

    def readout_step(self, s: np.ndarray) -> np.ndarray:
        o = self.o - (self.o >> self.k2)
        for k in np.flatnonzero(s):
            o = np.clip(o + self.W2[:, k, :], -self.o_max - 1, self.o_max)
        self.o = o
        y = (o >> self.s2).sum(0)
        if self.hp > 0:
            out = y - (self.lp >> self.hp)
            self.lp = self.lp + out
            return out
        return y

    def run(self, spikes_bool: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.reset()
        T = spikes_bool.shape[0]
        Y = np.zeros((T, 2), dtype=np.int64)
        n = np.zeros(T, dtype=np.int64)
        raster = np.zeros((T, self.H), dtype=np.uint8)
        for t in range(T):
            s = self.hidden_step(np.flatnonzero(spikes_bool[t]))
            Y[t] = self.readout_step(s)
            n[t] = int(s.sum())
            raster[t] = s
        return Y, n, raster


@torch.jit.script
def _replay_snn_raster_jit(
    spikes_u8: torch.Tensor,
    W1: torch.Tensor,
    Wr: torch.Tensor,
    B: torch.Tensor,
    k1: torch.Tensor,
    v_max: int,
) -> torch.Tensor:
    T = spikes_u8.shape[0]
    H = W1.shape[1]
    v = torch.zeros(H, dtype=torch.int64)
    raster = torch.zeros((T, H), dtype=torch.uint8)
    lo = -v_max - 1
    z = torch.zeros(H, dtype=torch.int64)
    for t in range(T):
        active = torch.nonzero(spikes_u8[t]).squeeze(-1)
        for i in range(active.shape[0]):
            v = torch.clamp(v + W1[active[i]], lo, v_max)
        v = torch.clamp(v + B, lo, v_max)
        vl = v - (v >> k1)
        s = vl >= 256
        v = torch.where(s, z, vl)
        fired = torch.nonzero(s).squeeze(-1)
        for i in range(fired.shape[0]):
            v = torch.clamp(v + Wr[fired[i]], lo, v_max)
        raster[t] = s.to(torch.uint8)
    return raster


def replay_raster(
    spikes_bool: np.ndarray,
    W1: np.ndarray,
    Wr: np.ndarray,
    B: np.ndarray,
    k1: np.ndarray,
    v_bits: int = 14,
) -> np.ndarray:
    """Bit-exact spike raster replay (T, H) uint8 from reset, accelerated via TorchScript."""
    v_max = (1 << (int(v_bits) - 1)) - 1
    r_t = _replay_snn_raster_jit(
        torch.from_numpy(np.ascontiguousarray(spikes_bool, dtype=np.uint8)),
        torch.from_numpy(np.ascontiguousarray(W1, dtype=np.int64)),
        torch.from_numpy(np.ascontiguousarray(Wr, dtype=np.int64)),
        torch.from_numpy(np.ascontiguousarray(B, dtype=np.int64)),
        torch.from_numpy(np.ascontiguousarray(k1, dtype=np.int64)),
        int(v_max),
    )
    return r_t.numpy()


@torch.jit.script
def _readout_only_jit(
    raster_u8: torch.Tensor,
    W2_i: torch.Tensor,
    k2_c: torch.Tensor,
    s2_c: torch.Tensor,
    o_max: torch.Tensor,
    hp: int,
) -> torch.Tensor:
    T = raster_u8.shape[0]
    R = W2_i.shape[0]
    o_lo = -o_max - 1
    o = torch.zeros((R, 2), dtype=torch.int64)
    lp = torch.zeros(2, dtype=torch.int64)
    Y = torch.zeros((T, 2), dtype=torch.int64)
    for t in range(T):
        o = o - (o >> k2_c)
        fired = torch.nonzero(raster_u8[t]).squeeze(-1)
        for i in range(fired.shape[0]):
            o = torch.min(torch.max(o + W2_i[:, fired[i], :], o_lo), o_max)
        y = (o >> s2_c).sum(0)
        if hp > 0:
            y = y - (lp >> hp)
            lp = lp + y
        Y[t] = y
    return Y


def readout_only(
    raster: np.ndarray,
    W2: np.ndarray,
    k2: Sequence[int],
    s2: Sequence[int],
    hp: int = 11,
    w_bits: int = 12,
) -> np.ndarray:
    """Bit-exact SNN readout leaky integrators + high-pass filter on spike raster (T, H)."""
    W2_i = np.ascontiguousarray(W2, dtype=np.int64)
    R = W2_i.shape[0]
    k2_c = np.asarray(k2, dtype=np.int64).reshape(R, 1)
    s2_c = np.asarray(s2, dtype=np.int64).reshape(R, 1)
    o_max = (1 << (int(w_bits) + 3 + k2_c)) - 1
    return _readout_only_jit(
        torch.from_numpy(np.ascontiguousarray(raster, dtype=np.uint8)),
        torch.from_numpy(W2_i),
        torch.from_numpy(k2_c),
        torch.from_numpy(s2_c),
        torch.from_numpy(o_max.astype(np.int64)),
        int(hp),
    ).numpy()


def r2_neurobench_axes(pred: np.ndarray, label: np.ndarray) -> Tuple[float, float, float]:
    """Compute NeuroBench R^2 per axis (x, y) and mean R^2."""
    pred_f = np.asarray(pred, dtype=np.float64)
    lab_f = np.asarray(label, dtype=np.float64)
    r = []
    for i in range(2):
        var = float(np.var(lab_f[:, i]))
        ss = float(np.sum((lab_f[:, i] - pred_f[:, i]) ** 2))
        r.append(1.0 - ss / (var * len(lab_f)) if var > 0 else float("nan"))
    return r[0], r[1], float(np.mean(r))


def r2_neurobench(pred: np.ndarray, label: np.ndarray) -> float:
    return r2_neurobench_axes(pred, label)[2]
