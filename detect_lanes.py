"""Run the lane detector on a video (or image) and report robustness.

    python detect_lanes.py --input samples/day.mp4 --output results/day_out.mp4
"""
import argparse
from pathlib import Path

import cv2

from src.lanes import LaneDetector


def run_video(path, out_path, save_frame=None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    det, writer = LaneDetector(), None
    n = both = warn = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out, info, _ = det.process(frame)
        if writer is None and out_path:
            h, w = out.shape[:2]
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if writer:
            writer.write(out)
        n += 1
        both += info["left_found"] and info["right_found"]
        warn += info["warning"]
        if save_frame and n == save_frame[0]:
            cv2.imwrite(str(save_frame[1]), out)
    cap.release()
    if writer:
        writer.release()
    return n, both, warn


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="video or image")
    ap.add_argument("--output", help="annotated output video/image")
    ap.add_argument("--snapshot", help="save frame N to this image (format: N:path)")
    args = ap.parse_args()
    p = Path(args.input)
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        out, info, _ = LaneDetector().process(cv2.imread(str(p)))
        cv2.imwrite(args.output or "lanes.jpg", out)
        print(info)
        return
    snap = None
    if args.snapshot:
        k, path = args.snapshot.split(":", 1)
        snap = (int(k), path)
    n, both, warn = run_video(p, args.output, snap)
    print(f"{p.name}: {n} frames, both lanes detected in {both}/{n} ({100 * both / max(n, 1):.1f}%), "
          f"departure warnings in {warn} frames")


if __name__ == "__main__":
    main()
