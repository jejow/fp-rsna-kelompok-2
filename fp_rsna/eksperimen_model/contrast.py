"""Local contrast ablation on prepared 224×224 radiographs."""
import cv2
import numpy as np


def clahe_blend(gray):
    gray = np.asarray(gray)
    if gray.ndim != 3 or gray.dtype != np.uint8:
        raise ValueError("Expected a batch of uint8 grayscale radiographs")
    op = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return np.stack([cv2.addWeighted(img, 0.6, op.apply(img), 0.4, 0) for img in gray])

