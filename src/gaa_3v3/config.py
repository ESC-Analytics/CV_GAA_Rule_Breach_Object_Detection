"""Project-wide constants for the GAA 3v3 rule-breach pipeline.

Values match those used to produce the results in ``results/`` and the
figures in ``reports/figures/``.
"""

from __future__ import annotations

import numpy as np

# --- Model -----------------------------------------------------------------
# Roboflow-hosted YOLOv8x model (workspace "esc-analytics", project "gaa-cv", version 5)
MODEL_ID = "gaa-cv/5"
CONFIDENCE_THRESHOLD = 0.3

CLASS_NAMES = ("Player", "Referee", "Umpire")
CLASS_COLOURS_HEX = ("#FF8C00", "#00BFFF", "#FF1493")

# --- Tracking --------------------------------------------------------------
# Frames a track may go unmatched before DeepSORT drops it (bridges missed detections)
DEEPSORT_MAX_AGE = 20

# --- Region of interest ----------------------------------------------------
# Pixel coordinates (1920x1080 broadcast frame) of the half of the pitch being monitored
ROI_POLYGON = np.array(
    [(955, 310), (960, 645), (1919, 642), (1919, 586), (1439, 316)],
    dtype=np.int32,
)

# A count inside the ROI below this value is flagged as a potential breach
BREACH_THRESHOLD = 7

# --- Evaluation ------------------------------------------------------------
# Every object is visible in every frame of the evaluation clip:
# 30 players + 2 referees + 4 umpires
EXPECTED_OBJECTS = 36
