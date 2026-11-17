import numpy as np
import pytest

from ai_eve.features import pose as P


def test_nms_and_person_filter():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]], float)
    assert P.nms(boxes, np.array([0.9, 0.8, 0.7]), 0.45) == [0, 2]
    pred = np.zeros((2, 6))
    pred[0, :4] = [20, 20, 10, 10]
    pred[0, 4:] = [0.9, 0.9]
    pred[1, :4] = [80, 80, 10, 10]
    pred[1, 4:] = [0.9, 0.2]                                    # below the person score
    assert P.person_boxes(pred, 0.5).tolist() == [[30, 30, 50, 50]]


def test_tracking_prefers_largest_then_nearest_box():
    boxes = np.array([[0, 0, 10, 10], [20, 20, 60, 60]], float)
    assert P.pick_box(boxes, None).tolist() == [20, 20, 60, 60]
    assert P.pick_box(boxes, np.array([1, 1, 9, 9.])).tolist() == [0, 0, 10, 10]


def test_pose_crop_maps_the_box_centre_to_the_input_centre():
    m = P.warp_matrix(np.array([100., 200.]), np.array([96., 128.]), (288, 384))
    assert m @ np.array([100, 200, 1.]) == pytest.approx([144, 192])
    assert P.fix_aspect(np.array([10., 100.]), 0.75).tolist() == [75, 100]
    img = np.zeros((400, 300, 3), np.uint8)
    crop, center, scale = P.pose_input(img, np.array([100, 100, 200, 300.]), (192, 256))
    assert crop.shape == (256, 192, 3) and center.tolist() == [150, 200]
    assert crop[0, 0, 0] == pytest.approx(-123.675 / 58.395)


def test_simcc_decode_halves_locations_and_takes_the_smaller_peak():
    x = np.zeros((1, 2, 8))
    y = np.zeros((1, 2, 8))
    x[0, 0, 6], y[0, 0, 2] = 0.9, 0.5
    kps, scores = P.simcc_decode(x, y)
    assert kps[0, 0].tolist() == [3, 1] and scores[0, 0] == 0.5
    assert kps[0, 1].tolist() == [-0.5, -0.5]


def test_letterbox_pads_with_grey():
    img = np.zeros((320, 160, 3), np.uint8)
    x, r = P.letterbox(img)
    assert r == 2 and x.shape == (3, 640, 640) and x[0, 0, 400] == 114 and x[0, 0, 0] == 0
