# GAA 3v3 Rule-Breach Detection

**Detecting, tracking and counting players from broadcast video to flag Gaelic Football "3v3" positional breaches automatically.**

YOLOv8 object detection · DeepSORT multi-object tracking · region-of-interest counting · Python

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF)](https://github.com/ultralytics/ultralytics)
[![mAP@0.5](https://img.shields.io/badge/mAP%400.5-0.912-brightgreen)](#results)
[![Status](https://img.shields.io/badge/status-proof%20of%20concept-orange)](#limitations)

![DeepSORT tracking with ROI count: a player leaves the monitored half and the count box turns red](reports/figures/demo_breach_tracking.gif)

*Each tracked object keeps a stable ID. When the count inside the yellow region drops below 7, the box in the corner turns red.*

---

## The problem

In 2025 the GAA introduced a rule requiring each team to keep at least four players (goalkeeper included) in its own half and at least three outfield players in the opposition half at all times. Referees now have to watch the positions of players far away from the ball, as well as the play itself.

This project tests whether a camera feed can do that counting instead. It detects every player and official in each frame, tracks them across frames, and counts how many are inside a defined region of the pitch. A count below the threshold is flagged as a potential breach.

## Results

**Detection** (YOLOv8x, validation split)

| Class | AP@0.5 |
|---|---|
| Player | 0.821 |
| Referee | 0.965 |
| Umpire | 0.950 |
| **Overall mAP@0.5** | **0.912** (precision 0.896, recall 0.913) |

**Counting on an unseen 200-frame clip** (36 objects in shot throughout)

| | Detection only | With DeepSORT |
|---|---|---|
| RMSE of per-frame object count | 5.96 | **4.72** (3.07 excluding 2 warm-up frames) |
| Breach windows flagged (≥ 5 frames) | 4 | **2** |

![ROI count per frame for detection only and DeepSORT tracking](reports/figures/roi_count_over_time.png)

**What tracking fixed.** Raw detections miss players from frame to frame because of occlusion, motion blur and players bunching together. Each miss drops the count inside the region, so detection alone repeatedly dipped below the threshold and raised false alarms. DeepSORT keeps a track alive for up to 20 frames without a matching detection, using a Kalman filter to predict where the player is. That removed the flicker and left two clean windows:

- **Frames 89–144:** a player (track ID 16) leaves the monitored half and the count drops to 6. It is restored when another player (ID 18) comes back in. This is the breach the clip was chosen for.
- **Frames 180–199:** the same player leaves again near the end of the clip. Flagged by the system but not checked against a referee's decision.

Every number above can be reproduced from the saved per-frame counts in [`results/`](results), without the footage or the model:

```bash
pip install -e ".[dev]"
python -m gaa_3v3.evaluate   # writes results/metrics.json and the chart above
pytest                       # includes a test that the reported RMSE figures reproduce
```

## How it works

```mermaid
flowchart LR
    A[Broadcast footage] --> B[Clip extraction<br/>clip.py]
    B --> C[Annotation<br/>Roboflow, 275 frames]
    C --> D[YOLOv8x training<br/>50 epochs, 1280px]
    D --> E[Per-frame detection<br/>conf ≥ 0.3]
    E --> F[DeepSORT tracking<br/>max_age = 20]
    F --> G[ROI count<br/>box centre in polygon]
    G --> H[Breach flag<br/>count < 7]
```

1. **Footage selection.** Seven full matches were scored for camera stability, consistent zoom and visible pitch markings ([assessment](docs/footage_suitability.md)). Dublin v Mayo had a static high, wide angle, which keeps the region of interest fixed in pixel space.
2. **Annotation.** 275 frames, around 36 objects each, labelled as `Player`, `Referee` or `Umpire` in Roboflow. This took about a month of part-time work.
3. **Training.** YOLOv8x at 1280 px on a 70/20/10 split, trained on a Colab L4 GPU ([notebook 01](notebooks/01_model_training.ipynb)).
4. **Inference, built up in four stages** ([notebook 02](notebooks/02_detection_and_tracking.ipynb)): a single frame, then the full clip, then the region count, then DeepSORT tracking. The final pipeline is in [`src/gaa_3v3/track.py`](src/gaa_3v3/track.py).

<p align="center">
  <img src="reports/figures/confusion_matrix.png" width="45%" alt="Confusion matrix">
  <img src="reports/figures/pr_curve.png" width="45%" alt="Precision-recall curve">
</p>

## Repository structure

```
├── README.md
├── pyproject.toml            # package + dependency groups (core / inference / train / dev)
├── requirements.txt          # full environment
├── .env.example              # ROBOFLOW_API_KEY placeholder
├── data/
│   └── README.md             # footage is private — what's needed to rerun
├── docs/
│   └── footage_suitability.md
├── notebooks/
│   ├── 01_model_training.ipynb
│   └── 02_detection_and_tracking.ipynb
├── reports/
│   └── figures/              # training plots, count chart, demo GIF
├── results/
│   ├── counts_detection_only.csv   # per-frame counts, detection only
│   ├── counts_deepsort.csv         # per-frame counts, with tracking
│   └── metrics.json                # output of gaa_3v3.evaluate
├── src/gaa_3v3/
│   ├── config.py             # model ID, ROI polygon, thresholds
│   ├── clip.py               # cut clips from full recordings
│   ├── model.py              # load the Roboflow-hosted model
│   ├── roi.py                # region counting + overlays
│   ├── detect.py             # detection-only pipeline
│   ├── track.py              # detection + DeepSORT pipeline
│   └── evaluate.py           # RMSE, breach windows, chart
└── tests/
```

## Running the full pipeline

The trained model sits in a private Roboflow workspace and the footage is not included (see [`data/README.md`](data/README.md)), so a full rerun needs your own key and footage.

```bash
pip install -e ".[inference]"
export ROBOFLOW_API_KEY=...          # or copy .env.example to .env

python -m gaa_3v3.clip  --video "data/raw/match.mp4" --start 28:22 --end 28:30 \
                        --output data/clips/implementation_clip.mp4
python -m gaa_3v3.track --source data/clips/implementation_clip.mp4
python -m gaa_3v3.evaluate
```

A GPU is recommended. The project was run on a Colab L4.

## Limitations

- **One camera angle, one match.** The region is a hand-drawn polygon in pixel coordinates, so it only holds while the camera stays still. Broadcast footage that pans or zooms would need the pitch lines detected and mapped onto a fixed pitch model.
- **Teams are not separated.** At this distance jersey colours could not be told apart reliably, so the count covers every confirmed object in the region, officials included. The threshold of 7 was set for this clip.
- **Box centre, not feet.** A player counts as inside when the centre of their bounding box is, not where their feet are, which is less exact than the rule itself.
- **Small, imbalanced dataset.** Players far outnumber officials, and `Player` has the lowest AP. mAP@0.5:0.95 is less than half of mAP@0.5, so boxes are often slightly off when players are tightly grouped.
- **Few confirmed breaches.** The rule is new, so there are hardly any verified breach examples to evaluate against.

## Next steps

- Detect pitch lines automatically and map positions onto a fixed pitch model, so moving broadcast cameras can be used.
- Assign teams by clustering jersey colours, then count each team separately against its own threshold.
- Use the bottom-centre of each box (where the feet are) for the in/out decision.
- Annotate more matches, with other angles and lighting, to make the detector more robust.

## Ethics and data

The project had institutional ethics approval. Footage was stored offline and annotated in a private Roboflow workspace, and **no raw match footage is included in this repository**. The demo GIF and figures show annotated model output only.

## Citation

Completed for the PGDip in Applied Data Science at Dundalk Institute of Technology (May 2025), supervised by Jack McDonnell.

> McCann, D. (2025). *AI solution for the detection of Gaelic Football '3v3' rule infringements.* PGDip Applied Data Science, Dundalk Institute of Technology.

Key references: Redmon et al. (2016), *You Only Look Once*, CVPR; Wojke, Bewley & Paulus (2017), *Simple Online and Realtime Tracking with a Deep Association Metric*; GAA Football Review Committee (2024, 2025) reports on the rule changes.
