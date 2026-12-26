import numpy as np

if __package__:
    from .image_validation import validate_image
else:
    from image_validation import validate_image


def add_gaussian_noise(image, mean=0.0, sigma=15.0, seed=42):
    validate_image(image)
    if sigma < 0:
        raise ValueError("sigma must be non-negative.")
    rng = np.random.default_rng(seed)
    noise = rng.normal(mean, sigma, image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_salt_pepper_noise(image, amount=0.01, salt_ratio=0.5, seed=43):
    validate_image(image)
    if not 0 <= amount <= 1 or not 0 <= salt_ratio <= 1:
        raise ValueError("amount and salt_ratio must be between 0 and 1.")
    result = image.copy()
    count = round(amount * image.shape[0] * image.shape[1])
    rng = np.random.default_rng(seed)
    indices = rng.choice(image.shape[0] * image.shape[1], size=count, replace=False)
    rows, cols = np.unravel_index(indices, image.shape[:2])
    salt = round(count * salt_ratio)
    result[rows[:salt], cols[:salt]] = 255
    result[rows[salt:], cols[salt:]] = 0
    return result
