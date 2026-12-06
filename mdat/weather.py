"""Synthetic adverse-weather generators for road scenes: fog, low light ("dark") and rain.

All of them take a ``density`` in [0, 1] (0 = the image unchanged, 1 = the strongest setting) and
use only numpy + OpenCV, so they are fast, deterministic for a given ``seed`` and resolution
independent. Inputs/outputs are uint8 images of shape (H, W, 3).

* ``fog``  - see :mod:`mdat.fog` (scattering model, or the paper's Algorithms 1-3).
* ``dark`` - low-light capture, in the spirit of the ExDark dataset: the exposure drops, mid-tones are
  crushed (gamma), colours desaturate towards a cool cast and the sensor noise grows with the
  darkness (shot + read noise).
* ``rain`` - slanted rain streaks (random sparse drops stretched along a line), a grey veil, lower
  exposure and a slight blur, similar to rainy street-scene datasets.

These are *approximations*: the paper evaluates on the real ExDark and Roboflow "Rainy" datasets,
which are not synthetic. They let the same VOC images be tested under three kinds of degradation.
"""
from __future__ import annotations

import cv2
import numpy as np

from .fog import add_fog

CONDITIONS = ("fog", "dark", "rain")


def add_lowlight(img: np.ndarray, density: float, seed: int | None = None) -> np.ndarray:
    """Darken ``img`` like a night / low-exposure shot. ``density`` 1 is a very dark scene."""
    d = float(np.clip(density, 0.0, 1.0))
    if d <= 0.0:
        return img.copy()
    rng = np.random.default_rng(seed)
    f = img.astype(np.float32) / 255.0
    out = np.power(f, 1.0 + 1.6 * d) * (1.0 - 0.65 * d)              # gamma crush + exposure drop
    gray = out.mean(axis=2, keepdims=True)
    out = gray + (out - gray) * (1.0 - 0.45 * d)                      # night colours are washed out
    cast = np.array([1.0 + 0.06 * d, 1.0, 1.0 - 0.06 * d], np.float32)  # BGR: slightly cool (more blue)
    out = out * cast
    sigma = 0.004 + 0.02 * d + 0.03 * d * np.sqrt(np.clip(out, 0.0, 1.0))   # read noise + shot noise
    out = out + rng.standard_normal(out.shape).astype(np.float32) * sigma
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _streak_kernel(length: int, angle_deg: float) -> np.ndarray:
    size = length | 1
    k = np.zeros((size, size), np.float32)
    c = size // 2
    dx, dy = np.sin(np.deg2rad(angle_deg)), np.cos(np.deg2rad(angle_deg))
    p1 = (int(round(c - dx * c)), int(round(c - dy * c)))
    p2 = (int(round(c + dx * c)), int(round(c + dy * c)))
    cv2.line(k, p1, p2, 1.0, 1, cv2.LINE_AA)
    return k


def add_rain(img: np.ndarray, density: float, seed: int | None = None) -> np.ndarray:
    """Add slanted rain streaks, a grey veil and a darker, slightly blurred look."""
    d = float(np.clip(density, 0.0, 1.0))
    if d <= 0.0:
        return img.copy()
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    scale = max(h, w) / 500.0                                          # VOC images are ~500 px wide
    f = img.astype(np.float32) / 255.0
    base = cv2.GaussianBlur(f, (0, 0), sigmaX=0.2 + 0.7 * d * scale)    # rain softens detail
    veil = 0.62                                                         # overcast grey
    out = base * (1.0 - 0.25 * d) * (1.0 - 0.2 * d) + veil * (0.25 * d)
    p = (0.0008 + 0.006 * d) / scale                                    # seeds/pixel; streaks are longer at high res
    seeds = (rng.random((h, w)) < p).astype(np.float32) * rng.uniform(0.5, 1.0, (h, w)).astype(np.float32)
    length = max(9, int(round((14 + 22 * d) * scale)))
    angle = float(rng.uniform(-18.0, 18.0))
    streaks = cv2.filter2D(seeds, -1, _streak_kernel(length, angle))
    streaks = cv2.GaussianBlur(streaks, (0, 0), sigmaX=0.5)
    out = out + (0.45 + 0.35 * d) * np.clip(streaks, 0.0, 1.0)[..., None]
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


def degrade(img: np.ndarray, condition: str, density: float, *, fog_method: str = "scattering",
            seed: int | None = None) -> np.ndarray:
    """Apply one of the conditions in :data:`CONDITIONS` at ``density`` in [0, 1]."""
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("expected an HxWx3 image")
    if condition == "fog":
        return add_fog(img, density, method=fog_method, seed=seed)
    if condition == "dark":
        return add_lowlight(img, density, seed=seed)
    if condition == "rain":
        return add_rain(img, density, seed=seed)
    raise ValueError(f"unknown condition {condition!r}; use one of {CONDITIONS}")
