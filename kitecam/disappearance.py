"""Compare the centre with nearby background at the same height in both frames."""
import cv2
import numpy as np


def contrast(crop):
    # A horizontal comparison discounts shorelines crossing the whole crop.
    # Use a narrow patch so a small kite doesn't vanish into the background.
    n = crop.shape[0] // 2
    r = max(2, round(n * 0.12))
    d = 3 * r
    strip = crop[n-r:n+r, n-4*r:n+4*r]
    strip = cv2.blur(strip, (max(3, r // 2 | 1),) * 2).astype(np.float32)
    centre = strip[:, d:d+2*r]
    left = strip[:, :2*r].mean(axis=1, keepdims=True)
    right = strip[:, -2*r:].mean(axis=1, keepdims=True)
    return float(np.sqrt(np.mean((centre - (left + right) * 0.5) ** 2)))


def disappeared(crop, previous):
    """Conservative screen for a clear earlier object and weak current detail."""
    now = contrast(crop)
    if now >= 16:
        return False
    before = contrast(previous)
    return before >= 25 and now < 0.4 * before
