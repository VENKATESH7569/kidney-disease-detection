"""Synthetic CT-like kidney image generation.

IMPORTANT: every image here is synthetic and generated from simple
geometric patterns. There is no real patient data in this project.
The patterns are inspired by how the four classes are described in
imaging literature (a dark fluid-filled cyst, a bright calcified
stone, an irregular tumour mass, and a normal kidney), but they are
NOT medically realistic and must not be used for diagnosis.
"""

from __future__ import annotations

import numpy as np

CLASSES = ["Normal", "Cyst", "Stone", "Tumor"]
IMAGE_SIZE = 64


def _bean_mask(rng: np.random.Generator, size: int = IMAGE_SIZE):
    """Return (mask, cx, cy, rx, ry) for a rotated kidney-bean ellipse."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    cx = size / 2 + rng.uniform(-3, 3)
    cy = size / 2 + rng.uniform(-3, 3)
    rx = rng.uniform(18, 22)
    ry = rng.uniform(12, 15)
    angle = rng.uniform(-0.35, 0.35)
    dx, dy = xx - cx, yy - cy
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    xr = dx * cos_a + dy * sin_a
    yr = -dx * sin_a + dy * cos_a
    # Slight bean indentation: pinch one side.
    pinch = 1.0 - 0.18 * np.exp(-((yr / (ry * 0.7)) ** 2)) * (xr > 0)
    dist = (xr / (rx * pinch)) ** 2 + (yr / ry) ** 2
    mask = dist <= 1.0
    return mask, cx, cy, rx, ry, xx, yy


def _smooth_disk(xx, yy, cx, cy, radius, softness=1.5):
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    return 1.0 / (1.0 + np.exp((dist - radius) / softness))


def generate_image(label: int, rng: np.random.Generator,
                   size: int = IMAGE_SIZE) -> np.ndarray:
    """Generate one synthetic grayscale image for a class label 0-3."""
    if label not in range(len(CLASSES)):
        raise ValueError(f"label must be 0-{len(CLASSES) - 1}, got {label}")
    mask, cx, cy, rx, ry, xx, yy = _bean_mask(rng, size)

    # Dark background with slight noise, mid-grey kidney tissue.
    img = rng.normal(0.06, 0.02, (size, size))
    tissue = rng.uniform(0.40, 0.50) + rng.normal(0, 0.03, (size, size))
    # Gentle radial shading inside the kidney.
    radial = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    tissue = tissue - 0.08 * radial
    img = np.where(mask, tissue, img)

    # Lighter renal pelvis near the centre (present in every class).
    pelvis = _smooth_disk(xx, yy, cx + rng.uniform(-2, 2),
                          cy + rng.uniform(-2, 2), rng.uniform(4, 6))
    img = img + mask * pelvis * 0.15

    def inside_point(scale=0.45):
        return (cx + rng.uniform(-rx, rx) * scale,
                cy + rng.uniform(-ry, ry) * scale)

    name = CLASSES[label]
    if name == "Cyst":
        # Dark, round, fluid-filled region.
        px, py = inside_point()
        cyst = _smooth_disk(xx, yy, px, py, rng.uniform(5, 8))
        img = img * (1 - mask * cyst) + 0.12 * mask * cyst
    elif name == "Stone":
        # One to three tiny, very bright calcified specks.
        for _ in range(rng.integers(1, 4)):
            px, py = inside_point(0.55)
            stone = _smooth_disk(xx, yy, px, py, rng.uniform(1.2, 2.2),
                                 softness=0.6)
            img = img * (1 - mask * stone) + 0.98 * mask * stone
    elif name == "Tumor":
        # Irregular brighter mass with a noisy edge.
        px, py = inside_point(0.35)
        base_r = rng.uniform(7, 10)
        theta = np.arctan2(yy - py, xx - px)
        wobble = 1.0 + 0.25 * np.sin(3 * theta + rng.uniform(0, 6.28)) \
            + 0.15 * np.sin(5 * theta + rng.uniform(0, 6.28))
        dist = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
        tumor = 1.0 / (1.0 + np.exp((dist - base_r * wobble) / 1.2))
        texture = rng.uniform(0.68, 0.80) + rng.normal(0, 0.05, (size, size))
        img = img * (1 - mask * tumor) + texture * mask * tumor
    # Normal: nothing added.

    # Global brightness/contrast jitter + sensor noise.
    img = img * rng.uniform(0.9, 1.1) + rng.uniform(-0.03, 0.03)
    img = img + rng.normal(0, 0.015, (size, size))
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def generate_dataset(per_class: int = 250, seed: int = 42,
                     size: int = IMAGE_SIZE):
    """Generate a balanced dataset. Returns X (N,size,size), y (N,)."""
    rng = np.random.default_rng(seed)
    images, labels = [], []
    for label in range(len(CLASSES)):
        for _ in range(per_class):
            images.append(generate_image(label, rng, size))
            labels.append(label)
    X = np.stack(images)
    y = np.array(labels, dtype=np.int64)
    order = rng.permutation(len(y))
    return X[order], y[order]


def train_test_split(X, y, test_fraction: float = 0.2, seed: int = 7):
    """Stratified split so every class is represented in both sets."""
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for label in np.unique(y):
        idx = np.where(y == label)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_fraction)))
        test_idx.extend(idx[:n_test])
        train_idx.extend(idx[n_test:])
    train_idx, test_idx = np.array(train_idx), np.array(test_idx)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]
