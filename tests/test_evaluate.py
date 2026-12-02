from pathlib import Path

import pandas as pd
import pytest

from gaa_3v3.evaluate import breach_windows, rmse

RESULTS = Path(__file__).resolve().parents[1] / "results"


def make_counts(values, totals=None):
    totals = totals if totals is not None else [36] * len(values)
    return pd.DataFrame({"frame_idx": range(len(values)), "count_inside": values, "total_detections": totals})


def test_rmse_perfect_and_known():
    assert rmse(pd.Series([36, 36, 36])) == 0
    assert rmse(pd.Series([33, 39])) == pytest.approx(3.0)


def test_breach_windows_finds_runs_and_filters_short_ones():
    counts = make_counts([7, 6, 7, 6, 6, 6, 7, 6, 6])
    assert breach_windows(counts) == [(1, 1), (3, 5), (7, 8)]
    assert breach_windows(counts, min_frames=3) == [(3, 5)]


def test_breach_windows_ignores_empty_frames():
    counts = make_counts([0, 0, 7, 6], totals=[0, 0, 36, 36])
    assert breach_windows(counts) == [(3, 3)]


def test_reported_results_reproduce():
    """The README's headline RMSE figures come straight from the saved CSVs."""
    detection_only = pd.read_csv(RESULTS / "counts_detection_only.csv")
    tracked = pd.read_csv(RESULTS / "counts_deepsort.csv")
    assert round(rmse(detection_only["total_detections"]), 2) == 5.96
    assert round(rmse(tracked["total_detections"]), 2) == 4.72
    assert (89, 144) in breach_windows(tracked, min_frames=5)
