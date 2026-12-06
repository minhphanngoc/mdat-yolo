"""Synthetic fog for road scenes (numpy + OpenCV only, vectorised, deterministic).

Two generators are provided; both take a `density` in [0, 1] (0 = unchanged image).

* ``scattering`` (default) - the atmospheric scattering model used by many foggy-VOC recipes::

        I(x) = J(x) * t(x) + A * (1 - t(x)),   t(x) = exp(-beta * d(x))

  Depth ``d(x)`` is the usual image-centre heuristic (largest at the centre, shrinking
  towards the borders), normalised so results do not depend on image resolution.

* ``mask`` - an *approximation* of the paper's description (a fog mask with density F_D,
  a column band [F_start, F_end], per-pixel random intensity, a fog colour and alpha
  blending). The paper's pseudo-code and parameters were not available to me, so treat
  this as paper-*style*, not a faithful copy.

* ``paper`` - the paper's Algorithms 1-3 (Biswas et al., Sci Rep 16, 12624, 2026), read literally:
  a mask that is zero outside a column band [F_start, F_end] (a fraction F_R of the width) and
  ``Random(0, 255) * F_D`` inside it (Alg. 2); then, per masked pixel, a second draw
  ``F_I = Random(0, mask)`` and a blend with the fog colour F_c (Alg. 1 and 3). The pseudo-code
  does not say whether alpha weights the image or the fog; here it is the fog opacity
  (``F_I / 255``), otherwise a *higher* density would give *less* fog. F_c, F_R and the
  calibration gain below are not given in the paper, so they are my choices.

Inputs/outputs are uint8 images of shape (H, W, 3); channel order does not matter.
"""
from __future__ import annotations

import cv2
import numpy as np

AIRLIGHT = 0.6      # atmospheric light A (0..1)
BETA_MIN = 0.005    # scattering coefficient at density -> 0
BETA_MAX = 0.095    # scattering coefficient at density = 1
CENTER_DEPTH_DROP = 0.55  # how much the depth proxy shrinks from centre to corner
DEPTH_SCALE = float(np.sqrt(500.0))  # fixed (VOC-sized) depth scale => same look at any resolution


def scattering_beta(density: float) -> float:
    """Scattering coefficient for a density in [0, 1]."""
    return BETA_MIN + (BETA_MAX - BETA_MIN) * float(np.clip(density, 0.0, 1.0))


def _depth_proxy(h: int, w: int) -> np.ndarray:
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    rho = np.hypot(ys - (h - 1) / 2.0, xs - (w - 1) / 2.0) / (0.5 * np.hypot(h, w))
    return DEPTH_SCALE * (1.0 - CENTER_DEPTH_DROP * rho)


def transmission_map(h: int, w: int, density: float) -> np.ndarray:
    """t(x) in (0, 1]; 1 means no fog."""
    return np.exp(-scattering_beta(density) * _depth_proxy(h, w)).astype(np.float32)


def _scattering_fog(img: np.ndarray, density: float, airlight: float) -> np.ndarray:
    h, w = img.shape[:2]
    t = transmission_map(h, w, density)[..., None]
    f = img.astype(np.float32) / 255.0
    return f * t + airlight * (1.0 - t)


def _mask_fog(img: np.ndarray, density: float, seed: int | None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    # Smooth per-pixel random intensity in [0.5, 1].
    noise = rng.random((h // 16 + 2, w // 16 + 2)).astype(np.float32)
    noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    intensity = 0.5 + 0.5 * np.clip(noise, 0.0, 1.0)
    # Soft column band [F_start, F_end].
    f_start, f_end = rng.uniform(0.0, 0.3), rng.uniform(0.7, 1.0)
    cols = np.arange(w, dtype=np.float32) / max(w - 1, 1)
    band = ((cols >= f_start) & (cols <= f_end)).astype(np.float32)
    band = cv2.GaussianBlur(band[None, :], (0, 0), sigmaX=max(w * 0.05, 1.0))[0]
    band = 0.35 + 0.65 * band / max(float(band.max()), 1e-6)
    alpha = np.clip(0.9 * density * intensity * band[None, :], 0.0, 0.95)[..., None]
    fog_color = 0.78
    f = img.astype(np.float32) / 255.0
    return f * (1.0 - alpha) + fog_color * alpha


PAPER_FOG_COLOR = 0.78   # F_c, light grey-white (not given in the paper)
PAPER_REGION = 1.0       # F_R: fraction of the image width covered by the fog band (not given)
PAPER_GAIN = 2.0         # scales opacity so density 0.25..1.0 reads as light..dense (my calibration)


def _paper_fog(img: np.ndarray, density: float, seed: int | None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    width = max(1, int(round(w * PAPER_REGION)))
    start = int(rng.integers(0, w - width + 1))
    mask = np.zeros((h, w), np.float32)                                    # Algorithm 2
    mask[:, start:start + width] = rng.random((h, width), dtype=np.float32) * 255.0 * density
    f_i = rng.random((h, w), dtype=np.float32) * mask                      # Algorithm 1: Random(0, mask)
    alpha = np.clip(PAPER_GAIN * f_i / 255.0, 0.0, 1.0)[..., None]         # Algorithm 3 (fog opacity)
    f = img.astype(np.float32) / 255.0
    return f * (1.0 - alpha) + PAPER_FOG_COLOR * alpha


def add_fog(
    img: np.ndarray,
    density: float,
    method: str = "scattering",
    seed: int | None = None,
    airlight: float = AIRLIGHT,
) -> np.ndarray:
    """Return a fogged copy of ``img`` (uint8 HxWx3)."""
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("expected an HxWx3 image")
    density = float(np.clip(density, 0.0, 1.0))
    if density <= 0.0:
        return img.copy()
    if method == "scattering":
        out = _scattering_fog(img, density, airlight)
    elif method == "mask":
        out = _mask_fog(img, density, seed)
    elif method == "paper":
        out = _paper_fog(img, density, seed)
    else:
        raise ValueError(f"unknown fog method {method!r}; use 'scattering', 'mask' or 'paper'")
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
