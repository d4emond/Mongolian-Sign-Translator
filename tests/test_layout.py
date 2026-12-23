import json

import numpy as np

from conftest import hand_obj, make_geometry, make_hand
from handtracker import features
from handtracker.config import Config
from handtracker.layout import hand_layout, upright_points
from handtracker.renderer import Renderer


def tracked(geometry=None, **kw):
    world = make_hand({"index": (70, 100, 60)})
    image = world * [2, 2, 1] + [0.5, 0.6, 0]
    hand = hand_obj(world, image=image, geometry=geometry, **kw)
    return hand, features.compute(hand, Config())


def test_layout_reports_what_the_outline_shows():
    hand, feats = tracked(make_geometry(0.5, 0.5, tips=3))
    hand.score = 0.8
    layout = hand_layout(hand, feats, 16 / 9, mirror=False)
    json.dumps(layout)
    assert layout["count"] == 3
    assert layout["quality"] == 0.8
    assert layout["coasting"] is False
    tips = np.asarray(layout["tips"])
    assert tips.shape == (3, 2)
    assert (tips >= 0).all()
    assert (tips <= 1).all()


def test_tips_use_the_same_transform_as_the_rig():
    geometry = make_geometry(tips=1)
    hand, feats = tracked(geometry)
    geometry.fingertips = hand.image_pts[[12], :2]  # exactly on the middle fingertip of the rig
    for mirror in (False, True):
        layout = hand_layout(hand, feats, 4 / 3, mirror)
        np.testing.assert_allclose(layout["tips"][0], layout["points"][12], atol=1e-3)
        np.testing.assert_allclose(layout["points"], upright_points(hand, 4 / 3, mirror), atol=1e-4)


def test_layout_without_an_outline():
    hand, feats = tracked()
    layout = hand_layout(hand, feats, 4 / 3, mirror=False)
    assert (layout["count"], layout["tips"]) == (0, [])


def test_renderer_draws_the_outline_and_thins_coasting_hands():
    def ink(outline, coasting):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        hand, feats = tracked(make_geometry(0.3, 0.4) if outline else None)
        hand.coasting = coasting
        Renderer(Config()).draw_hand(frame, hand, feats)
        return np.count_nonzero(frame.any(axis=2))

    assert ink(True, False) > ink(False, False)
    assert ink(True, True) < ink(True, False)
