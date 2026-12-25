# Copyright 2026 Mingyu Jeong (rathmango)
# Licensed under the Apache License, Version 2.0.
# Adapted from Hyper Grey's Apache-2.0 recipe.py.
"""Recording-length regularization schedule for the grouped temporal-covariance directional readout."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def SETTINGS(n_fit: int, ref_bins: float = 260000.0) -> Tuple[float, float, float, float, float]:
    """Compute filter/spiking ridge pressures, off-diagonal covariance correlation, and variance floor."""
    rel = float(ref_bins) / float(n_fit)
    f_scale = float(np.clip(rel ** 3, 0.5, 4.0))
    s_scale = float(np.clip(rel, 0.5, 4.0))
    return 0.3 * f_scale, 0.97, 0.3 * s_scale, 0.97, 0.03
