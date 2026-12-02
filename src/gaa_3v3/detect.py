"""Detection-only pipeline: YOLOv8 detections + per-frame ROI count (no tracking).

Usage:
    python -m gaa_3v3.detect --source data/clips/implementation_clip.mp4 \
        --output-video outputs/result_detection_only.mp4 \
        --output-csv results/counts_detection_only.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from gaa_3v3.config import CLASS_COLOURS_HEX, CONFIDENCE_THRESHOLD, ROI_POLYGON
from gaa_3v3.model import load_model
from gaa_3v3.roi import count_in_roi, draw_overlay

COLUMNS = ["frame_idx", "count_inside", "total_detections"]


def run_detection(source: Path, output_video: Path, output_csv: Path) -> pd.DataFrame:
    import supervision as sv
    from tqdm import tqdm

    model = load_model()
    box_annotator = sv.BoxAnnotator(color=sv.ColorPalette.from_hex(list(CLASS_COLOURS_HEX)), thickness=2)

    video_info = sv.VideoInfo.from_video_path(str(source))
    frames = sv.get_video_frames_generator(str(source))
    rows = []

    output_video.parent.mkdir(parents=True, exist_ok=True)
    with sv.VideoSink(str(output_video), video_info=video_info) as sink:
        for frame_idx, frame in enumerate(tqdm(frames, total=video_info.total_frames)):
            result = model.infer(frame, confidence=CONFIDENCE_THRESHOLD)[0]
            detections = sv.Detections.from_inference(result)

            count_inside = count_in_roi(detections.xyxy, ROI_POLYGON)
            rows.append((frame_idx, count_inside, len(detections)))

            annotated = box_annotator.annotate(frame.copy(), detections)
            sink.write_frame(draw_overlay(annotated, ROI_POLYGON, count_inside))

    counts = pd.DataFrame(rows, columns=COLUMNS)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(output_csv, index=False)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-video", type=Path, default=Path("outputs/result_detection_only.mp4"))
    parser.add_argument("--output-csv", type=Path, default=Path("results/counts_detection_only.csv"))
    args = parser.parse_args()
    run_detection(args.source, args.output_video, args.output_csv)


if __name__ == "__main__":
    main()
