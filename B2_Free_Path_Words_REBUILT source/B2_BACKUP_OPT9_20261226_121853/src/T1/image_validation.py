import numpy as np


def validate_image(image, *, grayscale=False):
    if image is None:
        raise ValueError("Input image cannot be None.")
    if not isinstance(image, np.ndarray):
        raise TypeError("Input must be a NumPy array.")
    if image.size == 0:
        raise ValueError("Input image is empty.")
    if image.dtype != np.uint8:
        raise TypeError("Input image must have uint8 data type.")
    if image.ndim == 2:
        return image
    if not grayscale and image.ndim == 3 and image.shape[2] == 3:
        return image
    raise ValueError("Expected a grayscale image." if grayscale else "Expected grayscale or BGR image.")


def validate_odd_size(size, minimum=1):
    if not isinstance(size, int) or isinstance(size, bool) or size < minimum or size % 2 == 0:
        raise ValueError(f"Kernel size must be an odd integer of at least {minimum}.")
