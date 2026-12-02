"""Evaluate detection-only vs DeepSORT counts from the saved per-frame CSVs.

Reproduces the RMSE figures reported in the README, finds the frame windows
flagged as potential breaches, and plots the ROI count over time.

Runs without the model or the footage:
    python -m gaa_3v3.evaluate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gaa_3v3.config import BREACH_THRESHOLD, EXPECTED_OBJECTS


def rmse(observed: pd.Series, expected: int = EXPECTED_OBJECTS) -> float:
    """Root-mean-square error of per-frame object counts against the known total."""
    errors = observed.to_numpy(dtype=float) - expected
    return float(np.sqrt(np.mean(errors**2)))


def breach_windows(
    counts: pd.DataFrame, threshold: int = BREACH_THRESHOLD, min_frames: int = 1
) -> list[tuple[int, int]]:
    """Contiguous (start, end) frame ranges where the ROI count is below the threshold.

    Frames with no objects at all (e.g. while DeepSORT is still confirming its
    first tracks) are ignored, as they are not real breaches.
    """
    flagged = (counts["count_inside"] < threshold) & (counts["total_detections"] > 0)
    windows: list[tuple[int, int]] = []
    start = end = None
    for frame, is_flagged in zip(counts["frame_idx"].astype(int), flagged):
        if is_flagged:
            start = frame if start is None else start
            end = frame
        elif start is not None:
            windows.append((start, end))
            start = None
    if start is not None:
        windows.append((start, end))
    return [(s, e) for s, e in windows if e - s + 1 >= min_frames]


def summarise(detection_only: pd.DataFrame, tracked: pd.DataFrame, min_frames: int) -> dict:
    warm_up = tracked["total_detections"] == 0
    return {
        "frames": len(tracked),
        "expected_objects_per_frame": EXPECTED_OBJECTS,
        "rmse_detection_only": round(rmse(detection_only["total_detections"]), 2),
        "rmse_deepsort": round(rmse(tracked["total_detections"]), 2),
        "rmse_deepsort_excluding_warm_up": round(rmse(tracked.loc[~warm_up, "total_detections"]), 2),
        "deepsort_warm_up_frames": int(warm_up.sum()),
        "breach_threshold": BREACH_THRESHOLD,
        "min_breach_frames": min_frames,
        "breach_windows_detection_only": breach_windows(detection_only, min_frames=min_frames),
        "breach_windows_deepsort": breach_windows(tracked, min_frames=min_frames),
    }


def plot_counts(detection_only: pd.DataFrame, tracked: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(detection_only["frame_idx"], detection_only["count_inside"], color="#9aa0a6",
            linewidth=1.2, label="Detection only")
    live = tracked[tracked["total_detections"] > 0]  # skip DeepSORT warm-up frames
    ax.plot(live["frame_idx"], live["count_inside"], color="#1a73e8",
            linewidth=2, label="DeepSORT tracking")
    ax.axhline(BREACH_THRESHOLD, color="#d93025", linestyle="--", linewidth=1.2,
               label=f"Breach threshold ({BREACH_THRESHOLD})")
    for start, end in breach_windows(tracked, min_frames=5):
        ax.axvspan(start, end, color="#d93025", alpha=0.08)
    ax.set_ylim(3, 8)
    ax.set_xlabel("Frame (25 fps)")
    ax.set_ylabel("Objects inside ROI")
    ax.set_title("ROI count per frame — shaded: potential breach (DeepSORT, 5+ frames)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--detection-csv", type=Path, default=Path("results/counts_detection_only.csv"))
    parser.add_argument("--tracking-csv", type=Path, default=Path("results/counts_deepsort.csv"))
    parser.add_argument("--metrics-out", type=Path, default=Path("results/metrics.json"))
    parser.add_argument("--figure-out", type=Path, default=Path("reports/figures/roi_count_over_time.png"))
    parser.add_argument("--min-breach-frames", type=int, default=5,
                        help="Ignore flagged windows shorter than this (filters one-frame flicker)")
    args = parser.parse_args()

    detection_only = pd.read_csv(args.detection_csv)
    tracked = pd.read_csv(args.tracking_csv)

    metrics = summarise(detection_only, tracked, args.min_breach_frames)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics, indent=2) + "\n")
    plot_counts(detection_only, tracked, args.figure_out)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
