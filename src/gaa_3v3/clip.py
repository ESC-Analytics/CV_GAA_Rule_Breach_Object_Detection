"""Cut a short, silent clip out of a full match recording.

Used to create the training clip (annotated in Roboflow) and the
implementation clip (used for evaluation).

Usage:
    python -m gaa_3v3.clip --video "data/raw/Dublin v Mayo.mp4" \
        --start 28:22 --end 28:30 --output data/clips/implementation_clip.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path


def mins_secs_to_seconds(time_str: str) -> int:
    """Convert a 'mins:secs' string (e.g. '2:30') to total seconds."""
    try:
        mins, secs = map(int, time_str.split(":"))
    except ValueError as err:
        raise ValueError("Invalid time format. Expected 'mins:secs' (e.g. '2:30').") from err
    return mins * 60 + secs


def extract_clip(video_path: Path, start_seconds: int, end_seconds: int, output_path: Path) -> None:
    """Write the [start, end] section of a video to a new file, without audio."""
    from moviepy.editor import VideoFileClip  # moviepy < 2.0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    video = VideoFileClip(str(video_path), audio=False)
    try:
        video.subclip(start_seconds, end_seconds).write_videofile(
            str(output_path), codec="libx264", audio=False
        )
    finally:
        video.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, required=True, help="Full match recording")
    parser.add_argument("--start", required=True, help="Clip start as mins:secs")
    parser.add_argument("--end", required=True, help="Clip end as mins:secs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    extract_clip(args.video, mins_secs_to_seconds(args.start), mins_secs_to_seconds(args.end), args.output)


if __name__ == "__main__":
    main()
