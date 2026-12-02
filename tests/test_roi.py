import numpy as np
import pytest

from gaa_3v3.clip import mins_secs_to_seconds
from gaa_3v3.config import BREACH_THRESHOLD, ROI_POLYGON
from gaa_3v3.roi import box_centre, count_in_roi, draw_overlay, is_breach, is_inside

SQUARE = np.array([(0, 0), (100, 0), (100, 100), (0, 100)], dtype=np.int32)


def test_box_centre():
    assert box_centre((10, 20, 30, 60)) == (20, 40)


def test_is_inside_includes_edges():
    assert is_inside((50, 50), SQUARE)
    assert is_inside((100, 50), SQUARE)
    assert not is_inside((150, 50), SQUARE)


def test_count_in_roi_uses_box_centre():
    boxes = [
        (10, 10, 20, 20),     # fully inside
        (90, 40, 130, 60),    # straddles the edge, centre (110, 50) outside
        (80, 40, 110, 60),    # straddles the edge, centre (95, 50) inside
        (200, 200, 220, 220), # outside
    ]
    assert count_in_roi(boxes, SQUARE) == 2


def test_count_in_roi_empty():
    assert count_in_roi([], SQUARE) == 0


@pytest.mark.parametrize("count, expected", [(BREACH_THRESHOLD - 1, True), (BREACH_THRESHOLD, False)])
def test_is_breach_threshold(count, expected):
    assert is_breach(count) is expected


def test_project_roi_is_monitored_half():
    # A point in the right-hand half of a 1920x1080 frame, on the pitch
    assert is_inside((1400, 500), ROI_POLYGON)
    # The left-hand half is not monitored
    assert not is_inside((500, 500), ROI_POLYGON)


def test_draw_overlay_keeps_frame_shape():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    out = draw_overlay(frame, ROI_POLYGON, count_inside=6, frame_idx=1)
    assert out.shape == (1080, 1920, 3)
    assert out.any()


def test_mins_secs_to_seconds():
    assert mins_secs_to_seconds("28:22") == 1702
    with pytest.raises(ValueError):
        mins_secs_to_seconds("28m22s")
