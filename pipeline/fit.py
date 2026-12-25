#!/usr/bin/env python3
# Copyright 2026 Mingyu Jeong (rathmango)
# Licensed under the Apache License, Version 2.0.
# Adapted from Hyper Grey's Apache-2.0 fit.py, forward_refit.py, dual_refit.py, and thin.py,
# adding post-prune exact-raster readout refitting, 3-tap / 4-tap filter readout support,
# asymmetric dual-bank filter timescales, optional mean-drive bias compensation, and strict
# train vs trainval split isolation.
"""Prune SNN weights, refit grouped temporal-covariance directional readout on exact integer spikes, and export models."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arms import (  # noqa: E402
    ARM_CONFIGS,
    DEFAULT_ARM,
    SESSIONS,
    configure_torch_determinism,
    enforce_determinism,
    load_all_permitted_sessions,
)

enforce_determinism()

import numpy as np  # noqa: E402
import torch  # noqa: E402

import fbs_int  # noqa: E402
import membrane_bound  # noqa: E402
from recipe import SETTINGS  # noqa: E402
import snn_int  # noqa: E402

HIGHPASS = 11
BLOCK_SZ = 4096
STRIDE = 4


def extract_snn_arrays(ck: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble joint 3-member SNN matrices (W1, Wr, k1, biases) on the grid-8 / int8 lattice."""
    params = ck["params"]
    k1_t = ck["k1"]
    K, _, H = params["w1"].shape
    nS = params["bias"].shape[1]
    if "w1_q8" in params and "wr_q8" in params and "bias_q" in params:
        w1_raw = params["w1_q8"].numpy()
        wr_raw = params["wr_q8"].numpy()
        bi_raw = params["bias_q"].numpy()
    else:
        w1_raw = ((params["w1"].clamp(-120.0, 120.0) / 8.0).round() * 8.0).numpy()
        wr_raw = ((params["wr"].clamp(-120.0, 120.0) / 8.0).round() * 8.0).numpy()
        bi_raw = params["bias"].clamp(-127.0, 127.0).round().numpy()

    w1 = np.hstack([w1_raw[k] for k in range(K)]).astype(np.int64)
    wr = np.zeros((K * H, K * H), dtype=np.int64)
    for k in range(K):
        wr[k * H : (k + 1) * H, k * H : (k + 1) * H] = wr_raw[k].astype(np.int64)
    leaks = k1_t.reshape(-1).numpy().astype(np.int64)
    biases = np.stack([np.concatenate([bi_raw[k, s] for k in range(K)]) for s in range(nS)]).astype(np.int64)

    w1 = np.clip(np.rint(w1 / 8.0) * 8, -120, 120).astype(np.int64)
    wr = np.clip(np.rint(wr / 8.0) * 8, -120, 120).astype(np.int64)
    biases = np.clip(np.rint(biases), -127, 127).astype(np.int64)
    return w1, wr, leaks, biases


def load_fb_bank(path: Path) -> Dict[str, Any]:
    with np.load(path, allow_pickle=False) as src:
        bank = {k: src[k] for k in ("Win", "W1", "W2", "meta_json")}
        if tuple(src["sessions"]) != tuple(SESSIONS):
            raise ValueError(f"{path}: filter bank session order mismatch")
    meta = json.loads(str(bank["meta_json"]))
    if bank["Win"].shape != (len(SESSIONS), 96, 20):
        raise ValueError(f"{path}: unexpected Win shape {bank['Win'].shape}")
    if bank["W1"].shape != (80, 96) or bank["W2"].shape != (96, 48):
        raise ValueError(f"{path}: unexpected W1/W2 shapes {bank['W1'].shape}, {bank['W2'].shape}")
    if np.any(np.abs(bank["Win"].astype(np.int64)) > 7):
        raise ValueError(f"{path}: Win out of 4-bit [-7, 7] bounds")
    for key in ("W1", "W2"):
        if not np.isin(bank[key], (-4, -2, -1, 0, 1, 2, 4)).all():
            raise ValueError(f"{path}: {key} contains non-PoT3 values")
    bank["meta"] = meta
    return bank


def trace_hp(block: np.ndarray, shift: int, level: np.ndarray, integral: np.ndarray) -> np.ndarray:
    output = np.empty(block.shape, dtype=np.float64)
    decay = 1.0 - 2.0 ** (-shift) if shift else 0.0
    hp = 2.0 ** (-HIGHPASS)
    for row, values in enumerate(block):
        level *= decay
        level += values
        value = level - hp * integral
        integral += value
        output[row] = value
    return output


def feature_windows(
    raster: np.ndarray,
    hidden: np.ndarray,
    labels: np.ndarray,
    filter_taps: Sequence[int],
    spike_taps: Sequence[int],
    n_windows: int,
    direction_sd: Optional[np.ndarray] = None,
) -> List[Tuple[Any, ...]]:
    """Accumulate subsampled temporal-trace Gram and cross-covariance windows from reset."""
    n_snn = raster.shape[1]
    n_filt = hidden.shape[1]
    n_feat = len(spike_taps) * n_snn + len(filter_taps) * n_filt
    f_lvl = np.zeros((len(filter_taps), n_filt), dtype=np.float64)
    f_int = np.zeros_like(f_lvl)
    s_lvl = np.zeros((len(spike_taps), n_snn), dtype=np.float64)
    s_int = np.zeros_like(s_lvl)
    edges = np.linspace(0, len(labels), n_windows + 1, dtype=int)
    rows_out: List[Tuple[Any, ...]] = []

    for start, stop in zip(edges[:-1], edges[1:]):
        gram = np.zeros((n_feat, n_feat), dtype=np.float64)
        cross = np.zeros((n_feat, 2), dtype=np.float64)
        f_sum = np.zeros(n_feat, dtype=np.float64)
        y_sum = np.zeros(2, dtype=np.float64)
        tilted = np.zeros((n_feat + 3, n_feat + 3), dtype=np.float64) if direction_sd is not None else None
        bins = 0
        for lo in range(start, stop, BLOCK_SZ):
            hi = min(lo + BLOCK_SZ, stop)
            fb_blk, sp_blk = hidden[lo:hi], raster[lo:hi]
            groups = [trace_hp(fb_blk, int(tap), f_lvl[i], f_int[i]) for i, tap in enumerate(filter_taps)]
            groups.extend(trace_hp(sp_blk, int(tap), s_lvl[i], s_int[i]) for i, tap in enumerate(spike_taps))
            sl = slice((-lo) % STRIDE, None, STRIDE)
            feats = np.concatenate([g[sl] for g in groups], axis=1)
            yb = labels[lo:hi][sl]
            gram += feats.T @ feats
            cross += feats.T @ yb
            f_sum += feats.sum(0)
            y_sum += yb.sum(0)
            if tilted is not None:
                vx, vy = (yb / direction_sd).T
                ux, uy = vx * vx, vy * vy
                emph = 1.0 + (ux - uy) / (0.4 + ux + uy)
                aug = np.column_stack((feats, yb, np.ones(len(feats))))
                w_aug = aug * np.sqrt(emph[:, None])
                tilted += w_aug.T @ w_aug
            bins += len(feats)
        rows_out.append((bins, gram, cross, f_sum, y_sum, tilted))
    return rows_out


def solve_directional_readout(
    windows: List[Tuple[Any, ...]],
    n_fit: int,
    filter_taps: Sequence[int],
    spike_taps: Sequence[int],
    n_fb_cols: int = 96,
    n_snn_cols: int = 240,
    age: float = 1.7,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve grouped temporal-covariance directional ridge regression for 3-tap or 4-tap readout."""
    sizes = np.array([m[0] for m in windows], dtype=np.float64)
    center = (sizes.cumsum() - sizes / 2.0) / sizes.sum() - 0.5
    factors = np.exp(age * center)
    count = sum(w * m[0] for w, m in zip(factors, windows))
    gram = sum(w * m[1] for w, m in zip(factors, windows))
    cross = sum(w * m[2] for w, m in zip(factors, windows))
    xs = sum(w * m[3] for w, m in zip(factors, windows))
    ys = sum(w * m[4] for w, m in zip(factors, windows))

    has_tilt = (n_fit > 350000) and (windows[0][5] is not None)
    unweighted = None
    tilted = None
    if has_tilt:
        unweighted = np.zeros_like(windows[0][5])
        unweighted[:-3, :-3] = gram
        unweighted[:-3, -3:-1] = cross
        unweighted[:-3, -1] = xs
        unweighted[-1, :-3] = xs
        unweighted[-1, -3:-1] = ys
        unweighted[-1, -1] = count
        tilted = sum(w * m[5] for w, m in zip(factors, windows))
        tilted *= count / tilted[-1, -1]

    gram = gram - np.outer(xs, xs / count)
    cross = cross - np.outer(xs, ys / count)

    pressure_f, corr_f, pressure_s, corr_s, floor = SETTINGS(n_fit)
    diag = gram.diagonal().clip(1e-12)
    penalty = np.zeros_like(gram)

    nf_tot = len(filter_taps) * n_fb_cols
    taps = np.arange(nf_tot).reshape(len(filter_taps), n_fb_cols)
    spike_ids = nf_tot + np.arange(len(spike_taps) * n_snn_cols).reshape(len(spike_taps), n_snn_cols)
    half_fb = n_fb_cols // 2

    for group, pressure, corr, is_snn in (
        (taps[:, :half_fb], pressure_f, corr_f, False),
        (taps[:, half_fb:], pressure_f, corr_f, False),
        (spike_ids, pressure_s, corr_s, True),
    ):
        for i, x in enumerate(group):
            live = diag[x][diag[x] > 1e-9]
            minimum = floor * float(np.median(live)) if len(live) else 0.0
            penalty[x, x] = pressure * np.maximum(diag[x], minimum)
            for j, y in enumerate(group):
                if i != j:
                    penalty[x, y] = pressure * corr * gram[x, y]
        strength = None
        if n_fit > 350000:
            strength = np.repeat(np.diag(gram)[group[0], None], 2, axis=1)
            exponent = 0.7
        elif n_fit > 160000 and is_snn:
            strength = (cross[group] ** 2 / np.diag(gram)[group, None].clip(1e-9)).sum(0)
            exponent = 0.55
        if strength is not None:
            relative = strength / strength.mean(0).clip(1e-12)
            factors_by_cell = (0.25 + relative.mean(1)) ** (-exponent)
            factors_by_cell /= factors_by_cell.mean()
            for first in group:
                for second in group:
                    penalty[first, second] *= factors_by_cell

    if 160000 < n_fit <= 350000:
        penalty *= 1.6

    if has_tilt and unweighted is not None and tilted is not None:
        sol = []
        for j, sign in enumerate((1.0, -1.0)):
            moment = unweighted + (0.35 * sign) * (tilted - unweighted)
            g = moment[:-3, :-3] - np.outer(moment[:-3, -1], moment[-1, :-3] / moment[-1, -1])
            c = moment[:-3, j - 3] - moment[:-3, -1] * (moment[-1, j - 3] / moment[-1, -1])
            sol.append(np.linalg.solve(g + penalty, c))
        coef = np.column_stack(sol)
    else:
        coef = np.linalg.solve(gram + penalty, cross)

    return (
        coef[nf_tot:].reshape(len(spike_taps), n_snn_cols, 2),
        coef[:nf_tot].reshape(len(filter_taps), n_fb_cols, 2),
    )


def quantize_joint(
    spiking: np.ndarray,
    filtered: np.ndarray,
    spike_scales: np.ndarray,
    filter_scales: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    spike_w = spiking * (2.0 ** spike_scales[:, None, None])
    filt_w = filtered * (2.0 ** filter_scales[:, None, None])
    max_s = np.maximum(np.abs(spike_w).max(axis=(0, 1)), 1e-12)
    max_f = np.maximum(np.abs(filt_w).max(axis=(0, 1)), 1e-12)
    shifts = np.rint(np.log2(max_f / max_s * 2047.0 / 127.0) + 2.0).clip(0, 15).astype(np.int64)
    gain = np.maximum(max_f / 127.0, max_s * (2.0 ** (shifts - 2.0)) / 2047.0)
    q_spike = np.rint(spike_w * (2.0 ** (shifts - 2.0)) / gain).clip(-2047, 2047).astype(np.int16)
    q_filt = np.rint(filt_w / gain).clip(-127, 127).astype(np.int8)
    return q_spike, q_filt, shifts


def check_filter_state_bounds(weights: np.ndarray, filter_taps: Sequence[int], filter_scales: np.ndarray) -> None:
    """Prove worst-case [0, 127] activations across both banks fit inside 29-bit signed RTL states."""
    w64 = weights.astype(np.int64)
    factor = (1 << np.asarray(filter_taps, dtype=np.int64))[:, None]
    lower = 127 * np.minimum(w64, 0).sum(1, dtype=np.int64) * factor
    upper = 127 * np.maximum(w64, 0).sum(1, dtype=np.int64) * factor + factor - 1
    for lo, hi in (
        (lower, upper),
        ((lower >> filter_scales[:, None]).sum(0), (upper >> filter_scales[:, None]).sum(0)),
    ):
        if np.any(lo < -(1 << 28)) or np.any(hi >= (1 << 28)):
            raise ValueError(f"Exceeded 29-bit filter readout state bounds: lo={lo}, hi={hi}")


def calibration(outputs: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    raw = outputs.astype(np.float64)
    if np.any(raw.var(0) <= 0):
        raise ValueError("Cannot calibrate a constant raw decoder output")
    mean_raw, mean_labels = raw.mean(0), labels.mean(0)
    centered = raw - mean_raw
    gain = np.round((centered * (labels - mean_labels)).sum(0) / (centered ** 2).sum(0), 12)
    offset = np.round(mean_labels - mean_raw * gain, 12)
    return gain, offset


def run_fit(
    snn_ckpt_path: Path,
    fb_a_path: Path,
    fb_b_path: Path,
    data_dir: Path,
    out_dir: Path,
    arm: str = DEFAULT_ARM,
    split: str = "trainval",
    fb_db_a_override: Optional[Sequence[int]] = None,
    fb_db_b_override: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Prune SNN, refit readout on exact integer spikes of permitted split, verify bounds, and write models."""
    configure_torch_determinism()
    t0 = time.time()
    cfg = ARM_CONFIGS[arm]
    ck = torch.load(snn_ckpt_path, map_location="cpu", weights_only=True)
    w1_0, wr_0, k1, biases_0 = extract_snn_arrays(ck)
    fb_a = load_fb_bank(fb_a_path)
    fb_b = load_fb_bank(fb_b_path)

    ks_a = tuple(int(x) for x in fb_a["meta"]["ks"])
    qs_a = tuple(int(x) for x in fb_a["meta"]["qs"])
    ks_b = tuple(int(x) for x in fb_b["meta"]["ks"])
    qs_b = tuple(int(x) for x in fb_b["meta"]["qs"])
    if tuple(ks_a) != tuple(cfg.fb_ks_a) or tuple(ks_b) != tuple(cfg.fb_ks_b):
        raise ValueError(f"Filter bank ks mismatch for arm {arm}: got {ks_a}/{ks_b}, expected {cfg.fb_ks_a}/{cfg.fb_ks_b}")
    if qs_a != cfg.fb_qs or qs_b != cfg.fb_qs:
        raise ValueError(f"Filter bank qs mismatch for arm {arm}: got {qs_a}/{qs_b}, expected {cfg.fb_qs}")

    filter_taps = cfg.filter_taps
    filter_scales = np.asarray(cfg.filter_scales, dtype=np.int64)
    spike_taps = cfg.spike_taps
    spike_scales = np.asarray(cfg.spike_scales, dtype=np.int64)
    fb_db_a = tuple(int(x) for x in (fb_db_a_override if fb_db_a_override is not None else cfg.fb_db_a))
    fb_db_b = tuple(int(x) for x in (fb_db_b_override if fb_db_b_override is not None else cfg.fb_db_b))
    if len(fb_db_a) != 4 or len(fb_db_b) != 4:
        raise ValueError(f"Expected 4-element fb_db_a/fb_db_b tuples, got {fb_db_a} / {fb_db_b}")

    # Strictly load permitted blocks ONLY (`ind_val` is untouched when split == "train")
    loaded = load_all_permitted_sessions(data_dir, split=split, include_val_for_eval=False)
    block_defs: List[Tuple[str, int]] = [("train", 8), ("val", 4)] if split == "trainval" else [("train", 8)]

    # Step 1: Replay pre-prune SNN and both filter banks from reset on each permitted block
    per_sess_fb_blocks: List[List[np.ndarray]] = []
    per_sess_sp_blocks: List[List[np.ndarray]] = []
    per_sess_vel_blocks: List[List[np.ndarray]] = []
    rates_x: List[np.ndarray] = []
    rates_s: List[np.ndarray] = []

    for si, sb in enumerate(loaded):
        fb_blks: List[np.ndarray] = []
        sp_blks: List[np.ndarray] = []
        vel_blks: List[np.ndarray] = []
        tot_bins = 0
        sum_x = np.zeros(96, dtype=np.int64)
        sum_s = np.zeros(w1_0.shape[1], dtype=np.int64)

        for blk_name, _ in block_defs:
            sp_blk = sb[f"spikes_{blk_name}"]
            vel_blk = sb[f"vel_{blk_name}"]
            r_blk = snn_int.replay_raster(sp_blk, w1_0, wr_0, biases_0[si], k1, v_bits=14)
            st_a: Dict[str, Any] = {}
            st_b: Dict[str, Any] = {}
            h_a, h_b = fbs_int.replay_dual(
                sp_blk,
                fb_a["Win"][si], fb_a["W1"], fb_a["W2"],
                fb_b["Win"][si], fb_b["W1"], fb_b["W2"],
                ks_a=ks_a, ks_b=ks_b, qs_a=qs_a, qs_b=qs_b,
                fb_db_a=fb_db_a, fb_db_b=fb_db_b,
                l1_coarse=True, stats_a=st_a, stats_b=st_b,
            )
            fbs_int.check_widths(st_a)
            fbs_int.check_widths(st_b)
            sp_blks.append(sp_blk)
            fb_blks.append(np.column_stack([h_a.astype(np.uint8), h_b.astype(np.uint8)]))
            vel_blks.append(vel_blk)
            sum_x += np.count_nonzero(sp_blk, axis=0)
            sum_s += r_blk.sum(axis=0, dtype=np.int64)
            tot_bins += len(sp_blk)

        per_sess_sp_blocks.append(sp_blks)
        per_sess_fb_blocks.append(fb_blks)
        per_sess_vel_blocks.append(vel_blks)
        rates_x.append(sum_x / float(tot_bins))
        rates_s.append(sum_s / float(tot_bins))

    # Step 2: Apply shared pruning mask + optional mean-drive bias compensation
    idle_pre = np.sum(rates_s, axis=0) == 0
    w1_p = w1_0.copy()
    wr_p = wr_0.copy()
    w1_p[np.abs(w1_p) <= cfg.input_cut] = 0
    wr_p[np.abs(wr_p) <= cfg.recurrent_cut] = 0
    w1_p[:, idle_pre] = 0
    wr_p[:, idle_pre] = 0
    wr_p[idle_pre, :] = 0

    # Any neuron with zero incoming synaptic connections (input or recurrent) carries zero neural signal;
    # disconnect it cleanly so it cannot act as an unmodulated bias oscillator or violate gen_rtl.py's bias check.
    no_incoming = ~(np.any(w1_p != 0, axis=0) | np.any(wr_p != 0, axis=0))
    if np.any(no_incoming):
        w1_p[:, no_incoming] = 0
        wr_p[:, no_incoming] = 0
        wr_p[no_incoming, :] = 0

    disconnected = ~(np.any(w1_p != 0, axis=0) | np.any(wr_p != 0, axis=0) | np.any(wr_p != 0, axis=1))
    biases_p = biases_0.copy()
    for si in range(len(SESSIONS)):
        b_f = biases_0[si].astype(np.float64)
        if cfg.compensate_prune:
            b_f = np.rint(b_f + (rates_x[si] @ (w1_0 - w1_p) + rates_s[si] @ (wr_0 - wr_p))).clip(-127, 127)
        b_f[idle_pre | disconnected] = 0
        biases_p[si] = b_f.astype(np.int64)

    # Step 3: Post-prune exact integer raster replay & post-prune silent neuron cleanup
    per_sess_rasters: List[List[np.ndarray]] = []
    post_spike_totals = np.zeros(w1_p.shape[1], dtype=np.int64)
    for si in range(len(SESSIONS)):
        r_list = [
            snn_int.replay_raster(sp_blk, w1_p, wr_p, biases_p[si], k1, v_bits=14)
            for sp_blk in per_sess_sp_blocks[si]
        ]
        for r_blk in r_list:
            post_spike_totals += r_blk.sum(axis=0, dtype=np.int64)
        per_sess_rasters.append(r_list)

    # Disconnect any neuron that never fired in any session after pruning (preserves exact spike rasters of all live neurons!)
    idle_post = post_spike_totals == 0
    if np.any(idle_post & ~disconnected):
        w1_p[:, idle_post] = 0
        wr_p[:, idle_post] = 0
        wr_p[idle_post, :] = 0
        disconnected2 = ~(np.any(w1_p != 0, axis=0) | np.any(wr_p != 0, axis=0) | np.any(wr_p != 0, axis=1))
        biases_p[:, idle_post | disconnected2] = 0

    # Verify positive membrane bound safety mask (`membrane_bound.py`)
    max_v, v_hi_safe = membrane_bound.positive_bound(w1_p, wr_p, membrane_bits=14)
    if max_v is None:
        raise ValueError("Invalid pruned SNN weight bounds in membrane_bound.positive_bound")

    # Step 4: Fit joint directional temporal-covariance readout, verify register widths, calibrate affine
    out_dir.mkdir(parents=True, exist_ok=True)
    fb_bundle: Dict[str, Any] = {
        "W1": fb_a["W1"].astype(np.int8),
        "W2": fb_a["W2"].astype(np.int8),
        "meta_json": fb_a["meta_json"],
        "W1_alt": fb_b["W1"].astype(np.int8),
        "W2_alt": fb_b["W2"].astype(np.int8),
        "meta_json_alt": fb_b["meta_json"],
        "S": filter_scales,
        "filter_taps": np.asarray(filter_taps, dtype=np.int64),
        "db": np.asarray(fb_db_a, dtype=np.int64),
        "db_a": np.asarray(fb_db_a, dtype=np.int64),
        "db_b": np.asarray(fb_db_b, dtype=np.int64),
        "arm": np.array(arm),
        "emit_4tap_macros": np.array(bool(cfg.emit_4tap_macros)),
        "emit_asym_fb_macros": np.array(bool(cfg.emit_asym_fb_macros)),
    }

    fit_summary: Dict[str, Any] = {
        "arm": arm,
        "label": cfg.label,
        "split": split,
        "fb_db_a": list(fb_db_a),
        "fb_db_b": list(fb_db_b),
        "snn_nnz_w1": int(np.count_nonzero(w1_p)),
        "snn_nnz_wr": int(np.count_nonzero(wr_p)),
        "snn_nnz_total": int(np.count_nonzero(w1_p) + np.count_nonzero(wr_p)),
        "live_neurons": int(np.sum(np.any(w1_p != 0, axis=0) | np.any(wr_p != 0, axis=0) | np.any(wr_p != 0, axis=1))),
        "v_hi_safe_count": int(v_hi_safe.sum()),
        "positive_membrane_bound_max": int(max_v.max()),
        "sessions": {},
    }

    for si, s_name in enumerate(SESSIONS):
        vel_concat = np.vstack(per_sess_vel_blocks[si])
        n_fit = len(vel_concat)
        sd_dir = vel_concat.std(0) if n_fit > 350000 else None

        moments: List[Tuple[Any, ...]] = []
        for r_blk, fb_blk, vel_blk, (_, n_win) in zip(
            per_sess_rasters[si],
            per_sess_fb_blocks[si],
            per_sess_vel_blocks[si],
            block_defs,
        ):
            moments.extend(
                feature_windows(
                    raster=r_blk,
                    hidden=fb_blk,
                    labels=vel_blk,
                    filter_taps=filter_taps,
                    spike_taps=spike_taps,
                    n_windows=n_win,
                    direction_sd=sd_dir,
                )
            )

        ws, wf = solve_directional_readout(
            moments,
            n_fit=n_fit,
            filter_taps=filter_taps,
            spike_taps=spike_taps,
            n_fb_cols=96,
            n_snn_cols=w1_p.shape[1],
            age=1.7,
        )
        q_spike, q_filt, q_mix = quantize_joint(ws, wf, spike_scales, filter_scales)
        check_filter_state_bounds(q_filt, filter_taps, filter_scales)

        raw_chunks: List[np.ndarray] = []
        for r_blk, fb_blk in zip(per_sess_rasters[si], per_sess_fb_blocks[si]):
            y_snn = snn_int.readout_only(r_blk, q_spike, spike_taps, spike_scales, hp=HIGHPASS, w_bits=12)
            ro_stats: Dict[str, Any] = {}
            y_fb = fbs_int.readout(
                fb_blk, q_filt, scales=filter_scales, filter_taps=filter_taps, hp=HIGHPASS, stats=ro_stats
            )
            fbs_int.check_widths({"drive": 0, "filt": 0, "a1": 0, "a2": 0, **ro_stats})
            raw_chunks.append(y_fb + ((y_snn << 2) >> q_mix))

        raw_fit = np.vstack(raw_chunks)
        gain, offset = calibration(raw_fit, vel_concat)
        pred_fit = raw_fit.astype(np.float64) * gain[None, :] + offset[None, :]
        rx, ry, r_fit = snn_int.r2_neurobench_axes(pred_fit, vel_concat)

        sess_dir = out_dir / s_name
        sess_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            sess_dir / "model.npz",
            W1=w1_p.astype(np.int8),
            Wr=wr_p.astype(np.int8),
            B=biases_p[si].astype(np.int8),
            W2=q_spike.astype(np.int16),
            k1=k1.astype(np.int64),
            k2=np.asarray(spike_taps, dtype=np.int64),
            s2=spike_scales.astype(np.int64),
            hp=np.int64(HIGHPASS),
            v_bits=np.int64(14),
            w_bits=np.int64(12),
            a=gain,
            b=offset,
            Q=q_mix.astype(np.int64),
        )

        fb_bundle[f"{s_name}__Win"] = fb_a["Win"][si].astype(np.int8)
        fb_bundle[f"{s_name}__Win_alt"] = fb_b["Win"][si].astype(np.int8)
        fb_bundle[f"{s_name}__V"] = q_filt.astype(np.int8)
        fb_bundle[f"{s_name}__a"] = gain
        fb_bundle[f"{s_name}__Q"] = q_mix.astype(np.int64)

        fit_summary["sessions"][s_name] = {
            "fit_bins": int(n_fit),
            "fit_r2_x": round(rx, 6),
            "fit_r2_y": round(ry, 6),
            "fit_r2": round(r_fit, 6),
            "Q": [int(q_mix[0]), int(q_mix[1])],
            "affine": {"x": [float(gain[0]), float(offset[0])], "y": [float(gain[1]), float(offset[1])]},
        }
        print(
            f"[FIT {arm} {split}] {s_name}: bins={n_fit} | fit_R2={r_fit:.4f} | Q={q_mix.tolist()}",
            flush=True,
        )

    np.savez(out_dir / "fb.npz", **fb_bundle)
    fit_summary["elapsed_sec"] = round(time.time() - t0, 2)
    (out_dir / "fit_meta.json").write_text(json.dumps(fit_summary, indent=2) + "\n")
    print(
        f"[FIT {arm} {split}] Exported models to {out_dir} "
        f"(live={fit_summary['live_neurons']}/240, SNN nnz={fit_summary['snn_nnz_total']}, "
        f"v_hi_safe={fit_summary['v_hi_safe_count']}/240)",
        flush=True,
    )
    return fit_summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snn", type=Path, required=True, help="Trained SNN checkpoint (.pt)")
    ap.add_argument("--fb-a", type=Path, required=True, help="Trained primary filter bank (.npz)")
    ap.add_argument("--fb-b", type=Path, required=True, help="Trained secondary filter bank (.npz)")
    ap.add_argument("--data-dir", type=Path, required=True, help="Path to sandbox NPZ folder")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output models directory")
    ap.add_argument("--arm", choices=tuple(ARM_CONFIGS.keys()), default=DEFAULT_ARM)
    ap.add_argument("--split", choices=("train", "trainval"), default="trainval")
    ap.add_argument("--fb-db-a", default=None, help="Optional comma-separated 4-int dead-band override for fb_a")
    ap.add_argument("--fb-db-b", default=None, help="Optional comma-separated 4-int dead-band override for fb_b")
    args = ap.parse_args()

    db_a_ovr = tuple(int(x) for x in args.fb_db_a.split(",")) if args.fb_db_a else None
    db_b_ovr = tuple(int(x) for x in args.fb_db_b.split(",")) if args.fb_db_b else None

    run_fit(
        snn_ckpt_path=args.snn,
        fb_a_path=args.fb_a,
        fb_b_path=args.fb_b,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        arm=args.arm,
        split=args.split,
        fb_db_a_override=db_a_ovr,
        fb_db_b_override=db_b_ovr,
    )


if __name__ == "__main__":
    main()
