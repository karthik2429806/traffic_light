"""Simple vehicle counting tool using OpenCV.

Usage:
  python cv_count.py --source 0            # use camera 0
  python cv_count.py --source video.mp4    # use a video file

This script performs a basic background subtraction and counts blobs
that cross a horizontal detection line. It writes per-frame counts to
vehicle_counts.csv which can then be consumed by `traffic_light.py`.
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Simple vehicle counter (background-subtractor)")
    p.add_argument("--source", default="0", help="camera index (0) or path to video file")
    p.add_argument("--output", default="vehicle_counts.csv", help="CSV output file")
    p.add_argument("--min-area", type=int, default=500, help="Minimum contour area to count as a vehicle")
    return p.parse_args()


def main():
    args = parse_args()

    # Open video/camera
    try:
        src = int(args.source)
    except ValueError:
        src = args.source

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"Failed to open source: {args.source}")
        return

    fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
    line_position = None
    frame_idx = 0

    out_path = Path(args.output)
    with out_path.open("w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["frame", "timestamp", "count"])

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]
            if line_position is None:
                line_position = h // 2  # detection line in the middle

            fgmask = fgbg.apply(frame)
            _, thresh = cv2.threshold(fgmask, 244, 255, cv2.THRESH_BINARY)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            closing = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

            contours, _ = cv2.findContours(closing, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            count = 0
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < args.min_area:
                    continue
                x, y, cw, ch = cv2.boundingRect(cnt)
                # center y of the bbox
                cy = y + ch // 2
                # If center crosses the line region (small band), count it
                if abs(cy - line_position) < ch // 2 + 5:
                    count += 1

            t = time.time()
            writer.writerow([frame_idx, t, count])

            # Draw detection line and put count on frame for human viewing
            cv2.line(frame, (0, line_position), (w, line_position), (0, 255, 0), 2)
            cv2.putText(frame, f"Count: {count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow("Vehicle Counter", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved counts to {out_path}")


if __name__ == "__main__":
    main()
