"""Tracking pipeline: YOLOv8 detections + DeepSORT tracking + per-frame ROI count.

DeepSORT keeps a confirmed track alive for up to ``DEEPSORT_MAX_AGE`` frames
without a matching detection (predicting its position with a Kalman filter).
Counting confirmed tracks rather than raw detections is what smooths over
missed detections and lowers the count error.

Usage:
    python -m gaa_3v3.track --source data/clips/implementation_clip.mp4 \
        --output-video outputs/result_deepsort.mp4 \
        --output-csv results/counts_deepsort.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import pandas as pd

from gaa_3v3.config import CONFIDENCE_THRESHOLD, DEEPSORT_MAX_AGE, ROI_POLYGON
from gaa_3v3.model import load_model
from gaa_3v3.roi import WHITE, count_in_roi, draw_overlay

COLUMNS = ["frame_idx", "count_inside", "total_detections", "total_players", "total_referees", "total_umpires"]
BLUE = (255, 0, 0)


def to_deepsort_input(detections) -> list:
    """Convert supervision detections to DeepSORT's ([left, top, w, h], conf, class) format."""
    rows = []
    for (x1, y1, x2, y2), confidence, class_id in zip(
        detections.xyxy, detections.confidence, detections.class_id
    ):
        rows.append([[x1, y1, x2 - x1, y2 - y1], confidence, class_id])
    return rows


def run_tracking(source: Path, output_video: Path, output_csv: Path) -> pd.DataFrame:
    import supervision as sv
    from deep_sort_realtime.deepsort_tracker import DeepSort
    from tqdm import tqdm

    model = load_model()
    tracker = DeepSort(max_age=DEEPSORT_MAX_AGE)

    video_info = sv.VideoInfo.from_video_path(str(source))
    frames = sv.get_video_frames_generator(str(source))
    rows = []

    output_video.parent.mkdir(parents=True, exist_ok=True)
    with sv.VideoSink(str(output_video), video_info=video_info) as sink:
        for frame_idx, frame in enumerate(tqdm(frames, total=video_info.total_frames)):
            result = model.infer(frame, confidence=CONFIDENCE_THRESHOLD)[0]
            detections = sv.Detections.from_inference(result)

            tracks = tracker.update_tracks(to_deepsort_input(detections), frame=frame)
            confirmed = [t for t in tracks if t.is_confirmed()]

            boxes = [t.to_ltrb() for t in confirmed]
            class_counts = [sum(t.det_class == c for t in confirmed) for c in range(3)]
            count_inside = count_in_roi(boxes, ROI_POLYGON)
            rows.append((frame_idx, count_inside, len(confirmed), *class_counts))

            annotated = frame.copy()
            for track, (left, top, right, bottom) in zip(confirmed, boxes):
                cv2.rectangle(annotated, (int(left), int(top)), (int(right), int(bottom)), BLUE, 2)
                cv2.putText(
                    annotated, f"ID:{track.track_id}", (int(left), int(top) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 2, cv2.LINE_AA,
                )
            sink.write_frame(draw_overlay(annotated, ROI_POLYGON, count_inside, frame_idx + 1))

    counts = pd.DataFrame(rows, columns=COLUMNS)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(output_csv, index=False)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-video", type=Path, default=Path("outputs/result_deepsort.mp4"))
    parser.add_argument("--output-csv", type=Path, default=Path("results/counts_deepsort.csv"))
    args = parser.parse_args()
    run_tracking(args.source, args.output_video, args.output_csv)


if __name__ == "__main__":
    main()
