import numpy as np
import pytest

from mdat.fog import add_fog, scattering_beta, transmission_map


def _img(h=120, w=160, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_zero_density_is_identity_copy():
    img = _img()
    out = add_fog(img, 0.0)
    assert np.array_equal(out, img) and out is not img


@pytest.mark.parametrize("method", ["scattering", "mask", "paper"])
def test_shape_dtype_and_range(method):
    out = add_fog(_img(), 0.6, method=method, seed=1)
    assert out.shape == (120, 160, 3) and out.dtype == np.uint8


@pytest.mark.parametrize("method", ["scattering", "mask", "paper"])
def test_more_density_means_less_contrast(method):
    img = _img()
    stds = [add_fog(img, d, method=method, seed=3).astype(float).std() for d in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert all(a > b for a, b in zip(stds, stds[1:])), stds


def test_scattering_is_deterministic_and_channel_agnostic():
    img = _img()
    assert np.array_equal(add_fog(img, 0.5), add_fog(img, 0.5))
    rgb = add_fog(img, 0.5)
    bgr = add_fog(img[..., ::-1].copy(), 0.5)
    assert np.array_equal(rgb[..., ::-1], bgr)


def test_mask_fog_depends_on_seed_only():
    img = _img()
    assert np.array_equal(add_fog(img, 0.5, "mask", seed=5), add_fog(img, 0.5, "mask", seed=5))
    assert not np.array_equal(add_fog(img, 0.5, "mask", seed=5), add_fog(img, 0.5, "mask", seed=6))


def test_resolution_independent_transmission():
    # Same density -> comparable centre transmission regardless of image size.
    t_small = transmission_map(100, 150, 0.5)[50, 75]
    t_big = transmission_map(600, 900, 0.5)[300, 450]
    assert abs(float(t_small) - float(t_big)) < 0.15


def test_beta_monotonic_and_clipped():
    assert scattering_beta(0.2) < scattering_beta(0.8)
    assert scattering_beta(-1) == scattering_beta(0) and scattering_beta(5) == scattering_beta(1)


def test_bad_inputs():
    with pytest.raises(ValueError):
        add_fog(_img(), 0.5, method="nope")
    with pytest.raises(ValueError):
        add_fog(np.zeros((10, 10), np.uint8), 0.5)
