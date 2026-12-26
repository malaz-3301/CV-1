import math

import numpy as np


def calculate_psnr(reference, processed, max_value=255.0):
    if reference is None or processed is None:
        raise ValueError("Images cannot be None.")
    if reference.shape != processed.shape or reference.size == 0:
        raise ValueError("Images must have identical nonempty shapes.")
    if reference.dtype != np.uint8 or processed.dtype != np.uint8:
        raise TypeError("Both images must have uint8 data type.")
    if max_value <= 0:
        raise ValueError("max_value must be positive.")
    mse = np.mean((reference.astype(np.float64) - processed.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * math.log10(max_value ** 2 / mse)
