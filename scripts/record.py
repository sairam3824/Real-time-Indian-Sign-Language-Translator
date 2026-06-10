#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description="Record webcam samples for a gloss.")
    parser.add_argument("--gloss", required=True, help="Gloss label, e.g. HELLO or A.")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--seconds", type=float, default=2.5)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/self_recorded"))
    parser.add_argument("--flip-safe", action="store_true")
    args = parser.parse_args()

    gloss_dir = args.output_dir / args.gloss
    gloss_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.output_dir / "recordings.csv"
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    rows = []
    try:
        for sample in range(args.samples):
            print(f"Sample {sample + 1}/{args.samples}: press SPACE to record, ESC to quit.")
            while True:
                ok, frame = cap.read()
                if not ok:
                    continue
                cv2.putText(
                    frame,
                    f"{args.gloss}: SPACE to record",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("ISL recorder", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    return
                if key == 32:
                    break

            output = gloss_dir / f"{args.gloss}_{int(time.time())}_{sample:03d}.mp4"
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = 30.0
            writer = cv2.VideoWriter(
                str(output),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )
            end_at = time.time() + args.seconds
            while time.time() < end_at:
                ok, frame = cap.read()
                if not ok:
                    continue
                remaining = max(0.0, end_at - time.time())
                cv2.putText(
                    frame,
                    f"Recording {remaining:.1f}s",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                )
                writer.write(frame)
                cv2.imshow("ISL recorder", frame)
                cv2.waitKey(1)
            writer.release()
            rows.append(
                {
                    "path": str(output),
                    "gloss": args.gloss,
                    "seconds": args.seconds,
                    "flip_safe": str(args.flip_safe).lower(),
                }
            )
    finally:
        cap.release()
        cv2.destroyAllWindows()

    append_header = not manifest.exists()
    with manifest.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "gloss", "seconds", "flip_safe"])
        if append_header:
            writer.writeheader()
        writer.writerows(rows)
    print(f"Recorded {len(rows)} samples to {gloss_dir}")


if __name__ == "__main__":
    main()
