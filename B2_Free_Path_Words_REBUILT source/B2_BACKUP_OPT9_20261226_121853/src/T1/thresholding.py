import cv2

if __package__:
    from .image_validation import validate_image, validate_odd_size
else:
    from image_validation import validate_image, validate_odd_size


def otsu_threshold(image):
    validate_image(image, grayscale=True)
    threshold, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary, threshold


def adaptive_gaussian_threshold(image, block_size=31, C=10):
    validate_image(image, grayscale=True)
    validate_odd_size(block_size, 3)
    if not isinstance(C, (int, float)):
        raise TypeError("C must be numeric.")
    return cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block_size, C)
