# Copyright 2026 Mingyu Jeong (rathmango)
# Licensed under the Apache License, Version 2.0.
# Adapts configuration constants from Apache-2.0 work by Hyper Grey, MASIHA,
# Akshobhya, smallwave, and J.d'Arc (Bo Chen).
"""Pre-registered arm specifications, seed sets, determinism setup, and sandbox data guards."""
from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.dont_write_bytecode = True


def enforce_determinism() -> None:
    """Force single-thread CPU / Intel AVX2 determinism across Python, NumPy, and PyTorch."""
    sys.dont_write_bytecode = True
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if platform.machine().lower() in ("x86_64", "amd64"):
        os.environ["ATEN_CPU_CAPABILITY"] = "avx2"
        os.environ["MKL_CBWR"] = "AVX2"
        os.environ["MKL_ENABLE_INSTRUCTIONS"] = "AVX2"
        os.environ["ONEDNN_MAX_CPU_ISA"] = "AVX2"
        os.environ["OPENBLAS_CORETYPE"] = "Haswell"
    os.environ["SNN_DEVICE"] = "cpu"


enforce_determinism()

import numpy as np  # noqa: E402
import torch  # noqa: E402


def configure_torch_determinism() -> None:
    """Lock PyTorch thread counts and deterministic algorithm mode."""
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True, warn_only=True)


DEFAULT_ARM = "4a"
DEFAULT_SPLIT = "trainval"
DEFAULT_SEED_SET = "s0"

SESSIONS: Tuple[str, ...] = (
    "indy_20160622_01",
    "indy_20160630_01",
    "indy_20170131_02",
)

SEED_SETS: Dict[str, Dict[str, Any]] = {
    "s0": {
        "snn_seeds": (801, 802, 803),
        "warm_seed": 13801,
        "fb_a_seed": 2,
        "fb_b_seed": 17,
    },
    "s1": {
        "snn_seeds": (811, 812, 813),
        "warm_seed": 13811,
        "fb_a_seed": 23,
        "fb_b_seed": 37,
    },
    "s2": {
        "snn_seeds": (821, 822, 823),
        "warm_seed": 13821,
        "fb_a_seed": 41,
        "fb_b_seed": 53,
    },
}


@dataclass(frozen=True)
class ArmConfig:
    """Complete pre-registered specification of a Spec 003 / Spec 004 training + RTL-gen arm."""

    arm_id: str
    label: str
    snn_h: int
    snn_k1: str
    snn_k2: Tuple[int, ...]
    snn_steps: int
    qat_steps: int
    w1_sparsity: float
    wr_sparsity: float
    fb_ks_a: Tuple[int, int, int, int, int]
    fb_ks_b: Tuple[int, int, int, int, int]
    fb_qs: Tuple[int, int, int, int]
    fb_steps: int
    fb_recency: float
    fb_l1_coarse_qat: bool
    fb_rk_train: Tuple[int, int]
    fb_sparsity: float
    fb_db: Tuple[int, int, int, int]
    filter_taps: Tuple[int, ...]
    filter_scales: Tuple[int, ...]
    spike_taps: Tuple[int, ...]
    spike_scales: Tuple[int, ...]
    input_cut: int
    recurrent_cut: int
    compensate_prune: bool
    post_prune_refit: bool
    emit_4tap_macros: bool
    emit_asym_fb_macros: bool
    fb_db_b: Optional[Tuple[int, int, int, int]] = None
    snn_spk_pen: float = 0.0
    snn_spk_target: float = 0.0

    def __post_init__(self) -> None:
        if self.fb_db_b is None:
            object.__setattr__(self, "fb_db_b", self.fb_db)

    @property
    def fb_db_a(self) -> Tuple[int, int, int, int]:
        return self.fb_db


ArmSpec = ArmConfig


ARM_CONFIGS: Dict[str, ArmConfig] = {
    "3a": ArmConfig(
        arm_id="3a",
        label="F1_SNN_SparseQAT55",
        snn_h=80,
        snn_k1="4,5,6",
        snn_k2=(4, 6, 8),
        snn_steps=3000,
        qat_steps=600,
        w1_sparsity=0.55,
        wr_sparsity=0.55,
        fb_ks_a=(3, 4, 5, 6, 8),
        fb_ks_b=(3, 4, 5, 6, 8),
        fb_qs=(8, 7, 7, 6),
        fb_steps=2400,
        fb_recency=0.0,
        fb_l1_coarse_qat=False,
        fb_rk_train=(3, 5),
        fb_sparsity=0.0,
        fb_db=(2, 2, 1, 2),
        filter_taps=(0, 4, 7),
        filter_scales=(0, 2, 4),
        spike_taps=(3, 5),
        spike_scales=(0, 0),
        input_cut=0,
        recurrent_cut=8,
        compensate_prune=False,
        post_prune_refit=True,
        emit_4tap_macros=False,
        emit_asym_fb_macros=False,
    ),
    "3b": ArmConfig(
        arm_id="3b",
        label="F5_F1_AsymFB_DivK1_4Tap_SparseQAT55",
        snn_h=80,
        snn_k1="3,4,5;4,5,6;5,6,7",
        snn_k2=(4, 6, 8),
        snn_steps=3000,
        qat_steps=600,
        w1_sparsity=0.55,
        wr_sparsity=0.55,
        fb_ks_a=(2, 3, 5, 6, 8),
        fb_ks_b=(3, 4, 5, 7, 9),
        fb_qs=(8, 7, 7, 6),
        fb_steps=3200,
        fb_recency=120000.0,
        fb_l1_coarse_qat=True,
        fb_rk_train=(4, 7),
        fb_sparsity=0.0,
        fb_db=(2, 2, 1, 2),
        filter_taps=(0, 2, 4, 7),
        filter_scales=(0, 1, 2, 4),
        spike_taps=(3, 5),
        spike_scales=(0, 0),
        input_cut=0,
        recurrent_cut=8,
        compensate_prune=False,
        post_prune_refit=True,
        emit_4tap_macros=True,
        emit_asym_fb_macros=True,
    ),
    "3c": ArmConfig(
        arm_id="3c",
        label="Asym_W1_70_Wr_50_BiasComp_SparseQAT",
        snn_h=80,
        snn_k1="4,5,6",
        snn_k2=(4, 6, 8),
        snn_steps=3000,
        qat_steps=600,
        w1_sparsity=0.70,
        wr_sparsity=0.50,
        fb_ks_a=(3, 4, 5, 6, 8),
        fb_ks_b=(3, 4, 5, 6, 8),
        fb_qs=(8, 7, 7, 6),
        fb_steps=2400,
        fb_recency=0.0,
        fb_l1_coarse_qat=False,
        fb_rk_train=(3, 5),
        fb_sparsity=0.0,
        fb_db=(2, 2, 1, 2),
        filter_taps=(0, 4, 7),
        filter_scales=(0, 2, 4),
        spike_taps=(3, 5),
        spike_scales=(0, 0),
        input_cut=0,
        recurrent_cut=8,
        compensate_prune=True,
        post_prune_refit=True,
        emit_4tap_macros=False,
        emit_asym_fb_macros=False,
    ),
    "4a": ArmConfig(
        arm_id="4a",
        label="AsymFB_NoK2_4Tap_DivK1_SpkPen0",
        snn_h=80,
        snn_k1="3,4,5;4,5,6;5,6,7",
        snn_k2=(4, 6, 8),
        snn_steps=3000,
        qat_steps=600,
        w1_sparsity=0.55,
        wr_sparsity=0.55,
        fb_ks_a=(3, 4, 5, 6, 8),
        fb_ks_b=(3, 4, 5, 7, 9),
        fb_qs=(8, 7, 7, 6),
        fb_steps=3200,
        fb_recency=120000.0,
        fb_l1_coarse_qat=True,
        fb_rk_train=(4, 7),
        fb_sparsity=0.0,
        fb_db=(2, 2, 1, 2),
        filter_taps=(0, 2, 4, 7),
        filter_scales=(0, 1, 2, 4),
        spike_taps=(3, 5),
        spike_scales=(0, 0),
        input_cut=0,
        recurrent_cut=8,
        compensate_prune=False,
        post_prune_refit=True,
        emit_4tap_macros=True,
        emit_asym_fb_macros=True,
        fb_db_b=(2, 2, 1, 2),
        snn_spk_pen=0.0,
        snn_spk_target=0.0,
    ),
    "4b": ArmConfig(
        arm_id="4b",
        label="AsymFB_NoK2_4Tap_DivK1_SpkPen005",
        snn_h=80,
        snn_k1="3,4,5;4,5,6;5,6,7",
        snn_k2=(4, 6, 8),
        snn_steps=3000,
        qat_steps=600,
        w1_sparsity=0.55,
        wr_sparsity=0.55,
        fb_ks_a=(3, 4, 5, 6, 8),
        fb_ks_b=(3, 4, 5, 7, 9),
        fb_qs=(8, 7, 7, 6),
        fb_steps=3200,
        fb_recency=120000.0,
        fb_l1_coarse_qat=True,
        fb_rk_train=(4, 7),
        fb_sparsity=0.0,
        fb_db=(2, 2, 1, 2),
        filter_taps=(0, 2, 4, 7),
        filter_scales=(0, 1, 2, 4),
        spike_taps=(3, 5),
        spike_scales=(0, 0),
        input_cut=0,
        recurrent_cut=8,
        compensate_prune=False,
        post_prune_refit=True,
        emit_4tap_macros=True,
        emit_asym_fb_macros=True,
        fb_db_b=(2, 2, 1, 2),
        snn_spk_pen=0.005,
        snn_spk_target=1.8,
    ),
    "4c": ArmConfig(
        arm_id="4c",
        label="AsymFB_K2DB4_4Tap_DivK1_SpkPen005",
        snn_h=80,
        snn_k1="3,4,5;4,5,6;5,6,7",
        snn_k2=(4, 6, 8),
        snn_steps=3000,
        qat_steps=600,
        w1_sparsity=0.55,
        wr_sparsity=0.55,
        fb_ks_a=(2, 3, 5, 6, 8),
        fb_ks_b=(3, 4, 5, 7, 9),
        fb_qs=(8, 7, 7, 6),
        fb_steps=3200,
        fb_recency=120000.0,
        fb_l1_coarse_qat=True,
        fb_rk_train=(4, 7),
        fb_sparsity=0.0,
        fb_db=(4, 2, 1, 2),
        filter_taps=(0, 2, 4, 7),
        filter_scales=(0, 1, 2, 4),
        spike_taps=(3, 5),
        spike_scales=(0, 0),
        input_cut=0,
        recurrent_cut=8,
        compensate_prune=False,
        post_prune_refit=True,
        emit_4tap_macros=True,
        emit_asym_fb_macros=True,
        fb_db_b=(2, 2, 1, 2),
        snn_spk_pen=0.005,
        snn_spk_target=1.8,
    ),
    "4d": ArmConfig(
        arm_id="4d",
        label="AsymFB_NoK2_4Tap_DivK1_MildSpkHinge",
        snn_h=80,
        snn_k1="3,4,5;4,5,6;5,6,7",
        snn_k2=(4, 6, 8),
        snn_steps=3000,
        qat_steps=600,
        w1_sparsity=0.55,
        wr_sparsity=0.55,
        fb_ks_a=(3, 4, 5, 6, 8),
        fb_ks_b=(3, 4, 5, 7, 9),
        fb_qs=(8, 7, 7, 6),
        fb_steps=3200,
        fb_recency=120000.0,
        fb_l1_coarse_qat=True,
        fb_rk_train=(4, 7),
        fb_sparsity=0.0,
        fb_db=(2, 2, 1, 2),
        filter_taps=(0, 2, 4, 7),
        filter_scales=(0, 1, 2, 4),
        spike_taps=(3, 5),
        spike_scales=(0, 0),
        input_cut=0,
        recurrent_cut=8,
        compensate_prune=False,
        post_prune_refit=True,
        emit_4tap_macros=True,
        emit_asym_fb_macros=True,
        fb_db_b=(2, 2, 1, 2),
        snn_spk_pen=0.0015,
        snn_spk_target=2.6,
    ),
    "4e": ArmConfig(
        arm_id="4e",
        label="AsymFB_NoK2_4Tap_DivK1_MildSpkHinge_FBSp25",
        snn_h=80,
        snn_k1="3,4,5;4,5,6;5,6,7",
        snn_k2=(4, 6, 8),
        snn_steps=3000,
        qat_steps=600,
        w1_sparsity=0.55,
        wr_sparsity=0.55,
        fb_ks_a=(3, 4, 5, 6, 8),
        fb_ks_b=(3, 4, 5, 7, 9),
        fb_qs=(8, 7, 7, 6),
        fb_steps=3200,
        fb_recency=120000.0,
        fb_l1_coarse_qat=True,
        fb_rk_train=(4, 7),
        fb_sparsity=0.25,
        fb_db=(2, 2, 1, 2),
        filter_taps=(0, 2, 4, 7),
        filter_scales=(0, 1, 2, 4),
        spike_taps=(3, 5),
        spike_scales=(0, 0),
        input_cut=0,
        recurrent_cut=8,
        compensate_prune=False,
        post_prune_refit=True,
        emit_4tap_macros=True,
        emit_asym_fb_macros=True,
        fb_db_b=(2, 2, 1, 2),
        snn_spk_pen=0.0015,
        snn_spk_target=2.6,
    ),
}


def contiguous_bounds(ind: np.ndarray) -> Tuple[int, int]:
    """Return (start, stop) for a strictly consecutive index array."""
    if ind.ndim != 1 or len(ind) == 0 or not np.all(np.diff(ind) == 1):
        raise ValueError("Expected non-empty contiguous 1D split index array")
    return int(ind[0]), int(ind[-1]) + 1


def load_permitted_session(
    data_dir: Path,
    session: str,
    split: str,
    include_val_for_eval: bool = False,
) -> Dict[str, Any]:
    """Load strictly permitted splits from test-blanked sandbox NPZ (`test_labels_hidden == True`).

    Hard leakage guard:
      - Refuses any NPZ where `test_labels_hidden` is missing or False.
      - Never touches `ind_test` or slices beyond `ind_val[-1] + 1`.
      - When `split == "train"` and `include_val_for_eval == False`, slices ONLY `ind_train`
        so `ind_val` spikes and velocities never even enter memory during training or fitting.
    """
    if split not in ("train", "trainval"):
        raise ValueError(f"Unsupported split {split!r}; expected 'train' or 'trainval'")
    path = Path(data_dir) / f"{session}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing sandbox session file: {path}")

    with np.load(path, allow_pickle=False) as d:
        if "test_labels_hidden" not in d:
            raise ValueError(f"SECURITY GUARD: refusing non-sandbox dataset without hidden test labels: {path}")
        _tlh = d["test_labels_hidden"]
        if _tlh.ndim != 0 or _tlh.dtype != np.bool_ or not bool(_tlh.item()):
            raise ValueError(f"SECURITY GUARD: refusing non-sandbox dataset without hidden test labels: {path}")
        tr_lo, tr_hi = contiguous_bounds(d["ind_train"])
        va_lo, va_hi = contiguous_bounds(d["ind_val"])
        if tr_lo != 0 or tr_hi != va_lo:
            raise ValueError(f"{session}: expected contiguous ind_train [0..T) followed immediately by ind_val")

        fit_hi = va_hi if split == "trainval" else tr_hi
        read_hi = va_hi if (split == "trainval" or include_val_for_eval) else tr_hi

        spikes_raw = d["spikes"][:read_hi]
        vel_raw = d["vel"][:read_hi]
        if spikes_raw.ndim != 2 or spikes_raw.shape[1] != 96 or vel_raw.shape != (read_hi, 2):
            raise ValueError(f"{session}: unexpected spikes/vel shapes {spikes_raw.shape}, {vel_raw.shape}")

        spikes_bool = np.ascontiguousarray(spikes_raw > 0, dtype=np.bool_)
        vel_f64 = np.ascontiguousarray(vel_raw, dtype=np.float64)
        if not np.isfinite(vel_f64).all():
            raise ValueError(f"{session}: non-finite velocity values in permitted range [0:{read_hi})")

    out: Dict[str, Any] = {
        "session": session,
        "tr": (tr_lo, tr_hi),
        "va": (va_lo, va_hi),
        "fit": (0, fit_hi),
        "spikes_fit": spikes_bool[:fit_hi],
        "vel_fit": vel_f64[:fit_hi],
    }
    if split == "trainval" or include_val_for_eval:
        out["spikes_train"] = spikes_bool[tr_lo:tr_hi]
        out["vel_train"] = vel_f64[tr_lo:tr_hi]
        out["spikes_val"] = spikes_bool[va_lo:va_hi]
        out["vel_val"] = vel_f64[va_lo:va_hi]
    else:
        out["spikes_train"] = spikes_bool[tr_lo:tr_hi]
        out["vel_train"] = vel_f64[tr_lo:tr_hi]
    return out


def load_all_permitted_sessions(
    data_dir: Path,
    split: str,
    include_val_for_eval: bool = False,
) -> List[Dict[str, Any]]:
    """Load all three challenge sessions with strict sandbox and split guards."""
    return [load_permitted_session(data_dir, s, split, include_val_for_eval=include_val_for_eval) for s in SESSIONS]
