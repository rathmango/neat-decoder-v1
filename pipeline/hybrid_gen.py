#!/usr/bin/env python3
# Copyright 2026 Mingyu Jeong (rathmango)
# Licensed under the Apache License, Version 2.0.
# Modified from Hyper Grey's and MASIHA's Apache-2.0 hybrid_gen.py (built on smallwave's
# SNN-FB), supporting both the default 3-tap Hyper Grey #3 format (ZERO extra macros)
# and Arm 3b's optional 4-tap readout + asymmetric per-bank filter shift macros.
"""Generate rtl/gen/<session>/{neat_config.vh,neat_weights.vh,neat_weights.hex,affine.json}."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fbs_int as FI  # noqa: E402
from gen_rtl import generate_snn_part  # noqa: E402
from shared_filter_roms import fb_roms  # noqa: E402

SNN_BASE = 0x0400
Q_ADDR = 0x0800
FB2_BASE = 0x0C00


def fb_image(Win: np.ndarray, V: np.ndarray) -> List[Tuple[int, int]]:
    """Pack filter-bank Win (96, 20) in [-7, 7] (288 words) + readout V (ntaps, 48, 2) (72 or 96 words)."""
    out: List[Tuple[int, int]] = []
    nin, P = Win.shape
    wpr = (4 * P + 31) // 32
    for r in range(nin):
        bits = 0
        for c in range(P):
            bits |= (int(Win[r, c]) & 0xF) << (4 * c)
        for w in range(wpr):
            out.append((wpr * r + w, (bits >> (32 * w)) & 0xFFFFFFFF))

    ntaps = V.shape[0]
    nbytes_per_nrn = 2 * ntaps
    by = np.stack([V[t // 2][:, t % 2] for t in range(nbytes_per_nrn)], axis=1).reshape(-1).astype(np.int64) & 0xFF
    if len(by) % 4 != 0:
        by = np.concatenate([by, np.zeros(-len(by) % 4, dtype=np.int64)])
    base = wpr * nin
    for j in range(len(by) // 4):
        word = (
            int(by[4 * j])
            | (int(by[4 * j + 1]) << 8)
            | (int(by[4 * j + 2]) << 16)
            | (int(by[4 * j + 3]) << 24)
        )
        out.append((base + j, word))
    return out


def check_codes(array: np.ndarray, shape: Tuple[int, ...], lower: int, upper: int, label: str) -> None:
    if array.shape != shape or not np.issubdtype(array.dtype, np.integer) or np.any((array < lower) | (array > upper)):
        raise ValueError(f"Expected {label} codes of shape {shape} in [{lower}, {upper}], got {array.shape}")


def load_filters(models_dir: Path, session: str) -> Dict[str, Any]:
    with np.load(models_dir / "fb.npz", allow_pickle=False) as stored:
        meta_a = json.loads(str(stored["meta_json"]))
        meta_b = json.loads(str(stored["meta_json_alt"]))
        for m in (meta_a, meta_b):
            if m["P"] != 20 or m["H1"] != 96 or m["H2"] != 48 or tuple(m["qs"]) != tuple(FI.DEFAULT_QS) or m["khp"] != 11:
                raise ValueError(f"Unexpected filter bank geometry in fb.npz: {m}")

        emit_4tap = bool(stored["emit_4tap_macros"]) if "emit_4tap_macros" in stored else False
        emit_asym = bool(stored["emit_asym_fb_macros"]) if "emit_asym_fb_macros" in stored else False
        filter_taps = tuple(int(x) for x in stored["filter_taps"]) if "filter_taps" in stored else (0, 4, 7)
        db_a = (
            tuple(int(x) for x in stored["db_a"])
            if "db_a" in stored
            else (tuple(int(x) for x in stored["db"]) if "db" in stored else FI.DEFAULT_DB)
        )
        db_b = tuple(int(x) for x in stored["db_b"]) if "db_b" in stored else db_a
        if len(db_a) != 4 or len(db_b) != 4:
            raise ValueError(f"Expected 4-element dead-band tuples db_a/db_b, got {db_a}/{db_b}")
        ntaps = len(filter_taps)
        if emit_4tap and ntaps != 4:
            raise ValueError(f"emit_4tap_macros=True requires 4 filter taps, got {filter_taps}")
        if not emit_4tap and ntaps != 3:
            raise ValueError(f"Default 3-tap mode requires 3 filter taps, got {filter_taps}")

        shifts = stored["S"].astype(np.int64)
        check_codes(shifts, (ntaps,), 0, 24, "shared filter readout shifts")
        readout = stored[f"{session}__V"].astype(np.int64)
        check_codes(readout, (ntaps, 96, 2), -128, 127, "filter readout")

        banks = []
        for suffix, table in zip(("", "_alt"), np.split(readout, 2, axis=1)):
            projection = stored[f"{session}__Win{suffix}"].astype(np.int64)
            w1 = stored[f"W1{suffix}"].astype(np.int64)
            w2 = stored[f"W2{suffix}"].astype(np.int64)
            check_codes(projection, (96, 20), -7, 7, "filter projection")
            for matrix, shape in ((w1, (80, 96)), (w2, (96, 48))):
                if matrix.shape != shape or not np.isin(matrix, (-4, -2, -1, 0, 1, 2, 4)).all():
                    raise ValueError("Unexpected filter hidden weight codes or shape")
            banks.append((w1, w2, fb_image(projection, table)))

    return {
        "H1": 96,
        "H2": 48,
        "khp": 11,
        "ks_a": tuple(int(x) for x in meta_a["ks"]),
        "ks_b": tuple(int(x) for x in meta_b["ks"]),
        "db": db_a,
        "db_a": db_a,
        "db_b": db_b,
        "filter_taps": filter_taps,
        "shifts": shifts,
        "emit_4tap": emit_4tap,
        "emit_asym": emit_asym,
        "banks": banks,
    }


def format_fb_config_lines(fb_info: Dict[str, Any]) -> List[str]:
    """Emit filter-bank `define lines (including per-bank NEAT_FB1_DB0..3 and NEAT_FB2_DB0..3)."""
    S = [int(x) for x in fb_info["shifts"]]
    lines = [
        f"`define NEAT_FB_H1 {fb_info['H1']}",
        f"`define NEAT_FB_H2 {fb_info['H2']}",
    ]
    if fb_info["emit_4tap"]:
        taps = fb_info["filter_taps"]
        lines.extend([
            "`define NEAT_FB_4TAP 1",
            f"`define NEAT_FB_RK2 {int(taps[1])}",
            f"`define NEAT_FB_RK3 {int(taps[2])}",
            f"`define NEAT_FB_RK5 {int(taps[3])}",
            f"`define NEAT_FB_S0 {S[0]}",
            f"`define NEAT_FB_S2 {S[1]}",
            f"`define NEAT_FB_S3 {S[2]}",
            f"`define NEAT_FB_S5 {S[3]}",
        ])
    else:
        lines.extend([
            f"`define NEAT_FB_S0 {S[0]}",
            f"`define NEAT_FB_S3 {S[1]}",
            f"`define NEAT_FB_S5 {S[2]}",
        ])
    lines.append(f"`define NEAT_FB_KHP {fb_info['khp']}")
    db_a = fb_info.get("db_a", fb_info["db"])
    db_b = fb_info.get("db_b", db_a)
    for b_idx, db_val in enumerate(db_a):
        lines.append(f"`define NEAT_FB_DB{b_idx} {int(db_val)}")
    for b_idx, db_val in enumerate(db_a):
        lines.append(f"`define NEAT_FB1_DB{b_idx} {int(db_val)}")
    for b_idx, db_val in enumerate(db_b):
        lines.append(f"`define NEAT_FB2_DB{b_idx} {int(db_val)}")

    if fb_info["emit_asym"]:
        for idx, k_val in enumerate(fb_info["ks_a"]):
            lines.append(f"`define NEAT_FB1_K{idx} {int(k_val)}")
        for idx, k_val in enumerate(fb_info["ks_b"]):
            lines.append(f"`define NEAT_FB2_K{idx} {int(k_val)}")
    return lines


def generate_hybrid_session(models_dir: Path, session: str, out_dir: Path) -> None:
    parts_dir = models_dir / "parts" / session / "snn"
    generate_snn_part(models_dir / session / "model.npz", parts_dir, rom_mode="cells")
    fb_info = load_filters(models_dir, session)
    cfg_fb_lines = format_fb_config_lines(fb_info)

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_text = (
        "// GENERATED by pipeline/hybrid_gen.py: the constants of the spiking part, then those of the filter-bank part\n"
        "`ifndef NEAT_CONFIG_VH\n`define NEAT_CONFIG_VH\n"
        + (parts_dir / "neat_config.vh").read_text()
        + "// the filter-bank part\n"
        + "\n".join(cfg_fb_lines)
        + "\n`endif\n"
    )
    weights_text = (
        "// GENERATED by pipeline/hybrid_gen.py: hardwired SNN and filter weights\n"
        + (parts_dir / "neat_weights.vh").read_text()
        + fb_roms(fb_info["banks"][0][0], fb_info["banks"][0][1], "neat_fb")
        + fb_roms(fb_info["banks"][1][0], fb_info["banks"][1][1], "neat_fb2")
    )

    if "`include" in cfg_text or "`include" in weights_text:
        raise ValueError("Generated header files must not contain `include directives (evaluate/subm.py)")

    (out_dir / "neat_config.vh").write_text(cfg_text)
    (out_dir / "neat_weights.vh").write_text(weights_text)

    image = ["// @address data: filter banks at 0000 and 0c00, SNN at 0400, mix shifts at 0800"]
    n_fb_a = 0
    n_snn = 0
    for addr, word in fb_info["banks"][0][2]:
        if addr >= SNN_BASE:
            raise ValueError(f"Filter bank A address overflow: 0x{addr:04x}")
        image.append(f"@{addr:04x} {word:08x}")
        n_fb_a += 1
    for line in (parts_dir / "neat_weights.hex").read_text().splitlines():
        if line.startswith("@"):
            addr = int(line[1:5], 16)
            if addr >= Q_ADDR - SNN_BASE:
                raise ValueError(f"SNN configuration address overflow: 0x{addr:04x}")
            image.append(f"@{SNN_BASE + addr:04x} {line[6:]}")
            n_snn += 1
    with np.load(models_dir / session / "model.npz", allow_pickle=False) as m_snn:
        Q = [int(x) for x in m_snn["Q"]]
    if not all(0 <= q <= 15 for q in Q):
        raise ValueError(f"Invalid mixing shifts Q={Q}")
    image.append(f"@{Q_ADDR:04x} {Q[0] | (Q[1] << 8):08x}")
    for addr, word in fb_info["banks"][1][2]:
        if addr >= 0x0400:
            raise ValueError(f"Filter bank B address overflow: 0x{addr:04x}")
        image.append(f"@{FB2_BASE + addr:04x} {word:08x}")

    (out_dir / "neat_weights.hex").write_text("\n".join(image) + "\n")
    aff = json.loads((parts_dir / "affine.json").read_text())
    aff["Q"] = Q
    (out_dir / "affine.json").write_text(json.dumps(aff, indent=1) + "\n")
    print(
        f"[GEN] wrote {out_dir}: image {n_fb_a} + {n_snn} + 1 + {len(fb_info['banks'][1][2])} words, Q={Q}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", type=Path, help="Trained models directory")
    ap.add_argument("session", help="Session identifier")
    ap.add_argument("out", type=Path, help="Output directory rtl/gen/<session>")
    args = ap.parse_args()
    generate_hybrid_session(args.models, args.session, args.out)


if __name__ == "__main__":
    main()
