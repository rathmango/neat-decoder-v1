# Copyright 2026 Mingyu Jeong (rathmango)
# Licensed under the Apache License, Version 2.0.
# Adapted from Hyper Grey's Apache-2.0 membrane_bound.py.
"""Prove which SNN membranes cannot overflow positively under the challenge bin protocol."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


def positive_bound(
    inputs: np.ndarray,
    recurrent: np.ndarray,
    membrane_bits: int,
    threshold: int = 256,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Upper bound from all positive incoming weights and any signed 8-bit bias."""
    inputs_arr = np.asarray(inputs)
    recurrent_arr = np.asarray(recurrent)
    neurons = inputs_arr.shape[1] if inputs_arr.ndim == 2 else 0
    fallback = np.zeros(neurons, dtype=bool)
    valid = (
        inputs_arr.shape == (96, neurons)
        and recurrent_arr.shape == (neurons, neurons)
        and np.issubdtype(inputs_arr.dtype, np.integer)
        and np.issubdtype(recurrent_arr.dtype, np.integer)
        and 8 < membrane_bits < 31
        and 0 < threshold < (1 << (membrane_bits - 1))
    )
    if not valid or np.any((inputs_arr < -128) | (inputs_arr > 127)) or np.any((recurrent_arr < -128) | (recurrent_arr > 127)):
        return None, fallback

    limit = (1 << (membrane_bits - 1)) - 1
    maximum = (
        (threshold - 1)
        + 127
        + np.maximum(inputs_arr, 0).sum(axis=0, dtype=np.int64)
        + np.maximum(recurrent_arr, 0).sum(axis=0, dtype=np.int64)
    )
    return maximum, maximum <= limit


def config_lines(inputs: np.ndarray, recurrent: np.ndarray, membrane_bits: int) -> List[str]:
    maximum, safe = positive_bound(inputs, recurrent, membrane_bits)
    mask = sum(int(bit) << index for index, bit in enumerate(safe))
    extent = int(maximum.max()) if maximum is not None and maximum.size else "unavailable"
    return [
        f"// Positive membrane bound {extent}; {int(safe.sum())}/{safe.size} omit the upper clamp.",
        "`define NEAT_V_HI_SAFE " + (f"{safe.size}'h{mask:x}" if safe.size else "1'b0"),
    ]
