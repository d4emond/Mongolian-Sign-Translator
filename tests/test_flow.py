import numpy as np
import pytest

from handtracker.vision.flow import FLOW_WIDTH, region_flow, small_gray

SQUARE = np.array([[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]])


@pytest.fixture
def texture():
    return np.random.default_rng(1).integers(0, 255, (180, 240), dtype=np.uint8)


@pytest.mark.parametrize(("dx", "dy"), [(6, 0), (0, -5), (-4, 3)])
def test_measures_the_shift_of_a_region(texture, dx, dy):
    moved = np.roll(texture, (dy, dx), axis=(0, 1))
    shift = region_flow(texture, moved, SQUARE)
    assert shift == pytest.approx([dx / 240, dy / 180], abs=0.004)


def test_same_input_gives_the_same_answer(texture):
    moved = np.roll(texture, 3, axis=1)
    first = region_flow(texture, moved, SQUARE)
    np.testing.assert_array_equal(first, region_flow(texture, moved, SQUARE))


def test_unreliable_flow_is_reported_as_none(texture):
    flat = np.full_like(texture, 90)
    assert region_flow(flat, flat, SQUARE) is None  # nothing to follow
    unrelated = np.random.default_rng(2).integers(0, 255, texture.shape, dtype=np.uint8)
    assert region_flow(texture, unrelated, SQUARE) is None  # points don't return to their start
    assert region_flow(texture, texture[:90], SQUARE) is None  # frame size changed
    assert region_flow(texture, texture, SQUARE[:2]) is None  # no area


def test_small_gray_scales_down_only():
    assert small_gray(np.zeros((720, 1280, 3), dtype=np.uint8)).shape == (180, FLOW_WIDTH)
    assert small_gray(np.zeros((48, 64, 3), dtype=np.uint8)).shape == (48, 64)
