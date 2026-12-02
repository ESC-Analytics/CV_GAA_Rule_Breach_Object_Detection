"""Region-of-interest counting and on-frame overlays."""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from gaa_3v3.config import BREACH_THRESHOLD

RED = (0, 0, 255)
GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)
DARK_GREY = (50, 50, 50)


def box_centre(xyxy: Iterable[float]) -> tuple[int, int]:
    """Centre point of an (x1, y1, x2, y2) bounding box, as integer pixels."""
    x1, y1, x2, y2 = xyxy
    return int((x1 + x2) / 2), int((y1 + y2) / 2)


def is_inside(point: tuple[int, int], polygon: np.ndarray) -> bool:
    """True if the point lies inside or on the edge of the polygon."""
    return cv2.pointPolygonTest(polygon, point, False) >= 0


def count_in_roi(boxes_xyxy: Iterable[Iterable[float]], polygon: np.ndarray) -> int:
    """Number of boxes whose centre point falls inside the polygon."""
    return sum(is_inside(box_centre(box), polygon) for box in boxes_xyxy)


def is_breach(count_inside: int, threshold: int = BREACH_THRESHOLD) -> bool:
    """A count below the threshold is flagged as a potential rule breach."""
    return count_inside < threshold


def draw_overlay(
    frame: np.ndarray,
    polygon: np.ndarray,
    count_inside: int,
    frame_idx: int | None = None,
) -> np.ndarray:
    """Draw the ROI polygon and a count box (red border = potential breach)."""
    cv2.polylines(frame, [polygon], isClosed=True, color=YELLOW, thickness=2)

    width = frame.shape[1]
    box_start, box_end = (width - 220, 20), (width - 20, 100)
    cv2.rectangle(frame, box_start, box_end, DARK_GREY, thickness=-1)
    border = RED if is_breach(count_inside) else GREEN
    cv2.rectangle(frame, box_start, box_end, border, thickness=3)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, f"Count: {count_inside}", (width - 200, 70), font, 1, WHITE, 2, cv2.LINE_AA)
    if frame_idx is not None:
        cv2.putText(frame, f"Frame: {frame_idx}", (width - 200, 100), font, 1, WHITE, 2, cv2.LINE_AA)
    return frame
