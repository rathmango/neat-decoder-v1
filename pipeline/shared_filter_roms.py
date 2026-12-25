# Copyright 2026 Mingyu Jeong (rathmango)
# Licensed under the Apache License, Version 2.0.
# Adapted from Hyper Grey's Apache-2.0 shared_filter_roms.py (built on smallwave's SNN-FB).
"""Emit exact PoT filter ROMs with one row decoder per group of at most 24 columns."""
from __future__ import annotations

import numpy as np

from factor_rom import bank_lines

BANK_WIDTH = 24


def pot_codes(weights: np.ndarray) -> np.ndarray:
    if not np.isin(weights, (-4, -2, -1, 0, 1, 2, 4)).all():
        raise ValueError("Filter ROM contains a non-power-of-two coefficient")
    magnitudes = np.abs(weights)
    return np.where(magnitudes == 4, 3, magnitudes) + np.where(weights < 0, 4, 0)


def fb_roms(W1: np.ndarray, W2: np.ndarray, name: str) -> str:
    """Emit paired row-address Sky130 factored ROM modules for 3-bit signed PoT filter layers."""
    lines = [
        f"// {name}: layer 1 {W1.shape[0]} x {W1.shape[1]} and layer 2 {W2.shape[0]} x {W2.shape[1]} weight codes; "
        f"non-zero {np.count_nonzero(W1)} and {np.count_nonzero(W2)}"
    ]
    for layer, matrix in enumerate((W1, W2), start=1):
        rows, columns = matrix.shape
        upper_bits = (rows + 15) // 16
        inputs = f"input wire [{upper_bits - 1}:0] ra, input wire [15:0] rb"
        codes = pot_codes(matrix)
        groups = []
        for start in range(0, columns, BANK_WIDTH):
            bank = codes[:, start : start + BANK_WIDTH]
            width = bank.shape[1]
            module = f"{name}_shared_l{layer}_b{start // BANK_WIDTH}"
            lines.extend(bank_lines(module, bank, upper_bits, bits_per_code=3))
            groups.append(
                f"  {module} u{start // BANK_WIDTH} (.ra(ra), .rb(rb), .w(w[{3 * (start + width) - 1}:{3 * start}]));"
            )
        lines.append(f"module {name}_rom_l{layer} ({inputs}, output wire [{3 * columns - 1}:0] w);")
        lines.extend(groups)
        lines.append("endmodule")
    return "\n".join(lines) + "\n"
