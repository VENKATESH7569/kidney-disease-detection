"""Image preprocessing steps.

These are the NumPy equivalents of the OpenCV steps used in the
original college project: resize, normalise, and augmentation.
"""

from __future__ import annotations

import numpy as np


def resize_bilinear(image: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Resize a 2D grayscale image with bilinear interpolation.

    Equivalent of ``cv2.resize(img, (out_w, out_h), INTER_LINEAR)``.
    """
    if image.ndim != 2:
        raise ValueError("expected a 2D grayscale image")
    in_h, in_w = image.shape
    if (in_h, in_w) == (out_h, out_w):
        return image.astype(np.float32, copy=True)
    ys = np.linspace(0, in_h - 1, out_h)
    xs = np.linspace(0, in_w - 1, out_w)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    top = image[np.ix_(y0, x0)] * (1 - wx) + image[np.ix_(y0, x1)] * wx
    bottom = image[np.ix_(y1, x0)] * (1 - wx) + image[np.ix_(y1, x1)] * wx
    return (top * (1 - wy) + bottom * wy).astype(np.float32)


def normalise(image: np.ndarray) -> np.ndarray:
    """Scale pixel values to roughly zero mean / unit variance."""
    mean, std = float(image.mean()), float(image.std())
    if std < 1e-6:
        return np.zeros_like(image, dtype=np.float32)
    return ((image - mean) / std).astype(np.float32)


def augment(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random horizontal/vertical flips (label-preserving here)."""
    out = image
    if rng.random() < 0.5:
        out = np.fliplr(out)
    if rng.random() < 0.5:
        out = np.flipud(out)
    return np.ascontiguousarray(out, dtype=np.float32)


def prepare_batch(X: np.ndarray, size: int = 32,
                  rng: np.random.Generator | None = None) -> np.ndarray:
    """Resize + normalise a batch to (N, size, size, 1) for the CNN.

    If ``rng`` is given, each image is also randomly flipped
    (training-time augmentation).
    """
    out = np.empty((len(X), size, size, 1), dtype=np.float32)
    for i, img in enumerate(X):
        resized = resize_bilinear(img, size, size)
        if rng is not None:
            resized = augment(resized, rng)
        out[i, :, :, 0] = normalise(resized)
    return out
