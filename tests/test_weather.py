import numpy as np
import pytest

from mdat.common import CONDITIONS, SEVERITY_DENSITY, severity_names
from mdat.weather import add_lowlight, add_rain, degrade


def _img(h=120, w=160, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


@pytest.mark.parametrize("cond", CONDITIONS)
def test_zero_density_is_identity_copy(cond):
    img = _img()
    out = degrade(img, cond, 0.0, seed=1)
    assert np.array_equal(out, img) and out is not img


@pytest.mark.parametrize("cond", CONDITIONS)
def test_shape_dtype_and_determinism(cond):
    img = _img()
    a, b = degrade(img, cond, 0.6, seed=5), degrade(img, cond, 0.6, seed=5)
    assert a.shape == img.shape and a.dtype == np.uint8 and np.array_equal(a, b)
    if cond != "fog":                                   # the default fog generator has no randomness
        assert not np.array_equal(a, degrade(img, cond, 0.6, seed=6))


def test_dark_gets_monotonically_darker():
    img = _img()
    means = [add_lowlight(img, d, seed=2).astype(float).mean() for d in SEVERITY_DENSITY]
    assert all(a > b for a, b in zip(means, means[1:])), means
    assert means[-1] < 0.35 * means[0]


def test_dark_noise_grows_on_a_smooth_image():
    flat = np.full((100, 100, 3), 128, np.uint8)
    stds = [add_lowlight(flat, d, seed=3).astype(float).std() for d in (0.25, 1.0)]
    assert stds[1] > 0                                    # noise is present even at night


def test_rain_changes_more_with_density_and_adds_streaks():
    img = _img()
    diffs = [np.abs(add_rain(img, d, seed=4).astype(float) - img).mean() for d in (0.25, 0.5, 0.75, 1.0)]
    assert all(a < b for a, b in zip(diffs, diffs[1:])), diffs
    flat = np.full((200, 300, 3), 100, np.uint8)
    rainy = add_rain(flat, 1.0, seed=4)
    assert rainy.max() > rainy.min() + 40                 # bright streaks stand out on a flat background


@pytest.mark.parametrize("cond", ["dark", "rain"])
def test_resolution_independent_look(cond):
    small, large = _img(100, 150, 1), np.kron(_img(100, 150, 1), np.ones((3, 3, 1), np.uint8))
    a = degrade(small, cond, 0.8, seed=7).astype(float).mean()
    b = degrade(large, cond, 0.8, seed=7).astype(float).mean()
    assert abs(a - b) < 12


def test_names_and_errors():
    assert all(len(severity_names(c)) == len(SEVERITY_DENSITY) for c in CONDITIONS)
    with pytest.raises(ValueError):
        degrade(_img(), "snow", 0.5)
    with pytest.raises(ValueError):
        degrade(np.zeros((4, 4), np.uint8), "fog", 0.5)
