"""Replay a raw recording through ledgrid's zone logic to check calibration.

    .venv/bin/python tools/zone_replay.py recordings/<stamp>_raw.mp4 [--profile macbook|c270] [--fps 20]

Runs the same tracker, body_metrics, classify_zone and Steady hysteresis as the live app, and prints how
many frames land in each zone plus the range of the turn-proof size measure. Use it after recording a
session where you know the true zone (e.g. seated the whole time should be all 'close').
"""

import argparse
import collections
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import ledgrid as L  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="a *_raw.mp4 from recordings/ (the preview .mp4 has overlays baked in)")
    ap.add_argument("--profile", choices=list(L.CAMERA_PROFILES), default="macbook")
    ap.add_argument("--fps", type=float, default=20.0, help="frame rate the recording was captured at")
    a = ap.parse_args()

    prof = L.CAMERA_PROFILES[a.profile]
    args = types.SimpleNamespace(close_shoulders=prof["close_shoulders"], full_shoulders=prof["full_shoulders"])
    tracker = L.Tracker(use_gestures=False)
    steady = L.Steady(0.8, 0.7)
    cap = cv2.VideoCapture(a.video)
    zones, raw, sizes = [], [], []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        H, W = frame.shape[:2]
        m = L.body_metrics(tracker.landmarks(rgb), tracker.mask(rgb), H / W)
        z = L.classify_zone(m, args)
        raw.append(z)
        zones.append(steady.update(z, i / a.fps))
        sizes.append(m["scale"])
        i += 1
    tracker.close()

    print(f"{i} frames, profile {a.profile}")
    print("steady zones:", dict(collections.Counter(zones)))
    print("per-frame guesses:", dict(collections.Counter(raw)))
    sc = [s for s in sizes if s > 0]
    if sc:
        print(f"size min {min(sc):.2f}  median {np.median(sc):.2f}  max {max(sc):.2f}")


if __name__ == "__main__":
    main()
