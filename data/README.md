# Data

**No match footage is included in this repository.**

The footage came from a private library at Dundalk Institute of Technology and was used under the project's ethics approval, which required it to stay offline. The annotated training frames are held in a private Roboflow workspace.

To rerun the pipeline you need your own footage, placed like this (both folders are git-ignored):

```
data/
├── raw/      # full match recordings
└── clips/    # short clips cut with `python -m gaa_3v3.clip`
```

| Clip | Source | Window | Frames | Use |
|---|---|---|---|---|
| Training clip | Dublin v Mayo (Allianz League Div 1, Jan 2025) | 20:30 onwards, ~11 s | 275 @ 25 fps | Annotated in Roboflow (Player / Referee / Umpire) |
| Implementation clip | Dublin v Mayo | 28:22 – 28:30 | 200 @ 25 fps | Evaluation — contains a breach |

The ROI polygon in `src/gaa_3v3/config.py` is in pixel coordinates for this 1920×1080 static wide camera angle. New footage needs its own polygon.

The per-frame counts the pipeline produced are kept in [`../results/`](../results), so the evaluation can be rerun without any footage.
