import cv2

if __package__:
    from .image_validation import validate_image, validate_odd_size
else:
    from image_validation import validate_image, validate_odd_size


def gaussian_filter(image, kernel_size=(5, 5), sigma_x=0):
    validate_image(image)
    if len(kernel_size) != 2:
        raise ValueError("Gaussian kernel must contain two dimensions.")
    for size in kernel_size:
        validate_odd_size(size)
    if sigma_x < 0:
        raise ValueError("sigma_x cannot be negative.")
    return cv2.GaussianBlur(image, kernel_size, sigmaX=sigma_x)


def median_filter(image, kernel_size=5):
    validate_image(image)
    validate_odd_size(kernel_size, 3)
    return cv2.medianBlur(image, kernel_size)


def bilateral_filter(image, diameter=9, sigma_color=75, sigma_space=75):
    validate_image(image)
    if not isinstance(diameter, int) or diameter <= 0:
        raise ValueError("Diameter must be a positive integer.")
    if sigma_color <= 0 or sigma_space <= 0:
        raise ValueError("Bilateral sigma values must be positive.")
    return cv2.bilateralFilter(image, d=diameter, sigmaColor=sigma_color, sigmaSpace=sigma_space)
