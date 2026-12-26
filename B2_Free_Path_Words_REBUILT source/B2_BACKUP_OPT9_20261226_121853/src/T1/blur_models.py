import math

import cv2
import numpy as np

if __package__:
    from .image_validation import validate_image, validate_odd_size
else:
    from image_validation import validate_image, validate_odd_size


def create_motion_blur_kernel(kernel_size=15, angle=0):
    validate_odd_size(kernel_size, 3)
    if not isinstance(angle, (int, float)):
        raise TypeError("angle must be numeric.")
    if not math.isfinite(angle):
        raise ValueError("angle must be finite.")
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    center = kernel_size // 2
    radians = math.radians(angle)
    dx, dy = center * math.cos(radians), center * math.sin(radians)
    start = (round(center - dx), round(center - dy))
    end = (round(center + dx), round(center + dy))
    cv2.line(kernel, start, end, color=1.0, thickness=1, lineType=cv2.LINE_8)
    return kernel / kernel.sum()


def motion_blur(image, kernel_size=15, angle=0):
    validate_image(image)
    kernel = create_motion_blur_kernel(kernel_size, angle)
    return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REFLECT101)
