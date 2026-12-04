"""Rig topology invariants: every other module trusts these indices."""

import itertools

from handtracker import skeleton as sk


def test_landmark_names_match_constants():
    assert len(sk.LANDMARK_NAMES) == sk.NUM_LANDMARKS == 21
    for i, name in enumerate(sk.LANDMARK_NAMES):
        assert getattr(sk, name) == i


def test_fingers_partition_all_non_wrist_landmarks():
    joints = [j for chain in sk.FINGERS.values() for j in chain]
    assert sorted(joints) == list(range(1, 21))
    assert tuple(sk.FINGERS) == sk.FINGER_NAMES


def test_bones_reference_valid_landmarks_and_connect_each_finger():
    for a, b in sk.PALM_BONES:
        assert 0 <= a < 21
        assert 0 <= b < 21
    for name, bones in sk.FINGER_BONES.items():
        chain = sk.FINGERS[name]
        assert bones == list(itertools.pairwise(chain))
