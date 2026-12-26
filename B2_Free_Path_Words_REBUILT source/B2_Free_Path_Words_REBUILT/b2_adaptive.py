import src.T4.runtime
import src.T4.tracking as t
import cv2
import numpy as np

original = t.calculate_blur_score
kernel = np.ones((5, 5), np.uint8)

def adaptive_blur(gray, corners=None):
    if corners is None:
        return original(gray, corners)

    x, y, w, h = cv2.boundingRect(
        np.asarray(corners, np.float32)
    )

    left, top = max(0, x-3), max(0, y-3)
    right = min(gray.shape[1], x+w+3)
    bottom = min(gray.shape[0], y+h+3)

    if right <= left or bottom <= top:
        return 0.0

    region = gray[top:bottom, left:right]
    mask = t.create_grid_mask(
        region, np.asarray(corners)-[left, top]
    )

    if mask is None:
        return 0.0

    mask = cv2.erode(mask, kernel)

    lap = cv2.Laplacian(region, cv2.CV_16S)
    gx = cv2.Sobel(region, cv2.CV_16S, 1, 0, ksize=3)
    gy = cv2.Sobel(region, cv2.CV_16S, 0, 1, ksize=3)

    _, sl = cv2.meanStdDev(lap, mask=mask)
    _, sx = cv2.meanStdDev(gx, mask=mask)
    _, sy = cv2.meanStdDev(gy, mask=mask)

    gradient = float(sx[0,0]**2 + sy[0,0]**2)

    if gradient < 500.0:
        return 0.0

    normalized = float(sl[0,0]**2)/(gradient+1e-9)
    return 100.0 * normalized / 0.022

if __name__ == "__main__":
    import src.T4.settings as s
    import src.T4.recognition as r

    s.MIN_BLUR_SCORE = 100.0
    t.MIN_BLUR_SCORE = 100.0
    r.MIN_BLUR_SCORE = 100.0

    t.calculate_blur_score = adaptive_blur

    import b2_live
    b2_live.main()
