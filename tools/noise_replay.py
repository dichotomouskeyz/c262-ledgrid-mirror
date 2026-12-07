"""Measure tile noise on a raw recording, running the live parts pipeline frame by frame.

    .venv/bin/python tools/noise_replay.py recordings/<stamp>_raw.mp4 [--baseline] [--every 2]

Reports, per frame on average:
  label flips   tiles whose part changed since the last frame (what reads as flicker)
  islands       lit tiles not connected to the main figure (stray patches)
  box move      how far the framing box moved, as a share of its size (whole-image sliding)

--baseline turns off the denoising (no person-mask cleanup, no tile stickiness, no framing deadband)
so both runs are measured the same way.
"""

import argparse
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import ledgrid as L  # noqa: E402


def islands(lab):
    lit = (lab >= 0).astype(np.uint8)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(lit, connectivity=8)
    if n <= 2:
        return 0
    big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return int(((comp > 0) & (comp != big)).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--profile", choices=list(L.CAMERA_PROFILES), default="macbook")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--baseline", action="store_true", help="denoising off, for comparison")
    ap.add_argument("--every", type=int, default=1, help="refresh part labels every Nth frame (live uses 2)")
    a = ap.parse_args()
    prof = L.CAMERA_PROFILES[a.profile]
    args = types.SimpleNamespace(close_shoulders=prof["close_shoulders"], full_shoulders=prof["full_shoulders"])

    tracker, parts = L.Tracker(use_gestures=True), L.PartMapper()
    grid = L.PartGrid(1.0 if a.baseline else 1.3)
    steady = L.Steady(0.8, 0.7)
    cap = cv2.VideoCapture(a.video)
    framer, smooth, labels, prev_lab, prev_box = None, np.zeros((L.N, L.N, 3), np.float32), None, None, None
    flips, isl, moves, n = [], [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        H, W = frame.shape[:2]
        framer = framer or L.Framer(W, H, 0.12, 0.0 if a.baseline else 0.06)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mask, lms = tracker.mask(rgb), tracker.landmarks(rgb)
        ginfo = tracker.gesture(rgb)
        m = L.body_metrics(lms, mask, H / W)
        zone = steady.update(L.classify_zone(m, args), n / a.fps)
        box = framer.update(L.target_box(zone, m, lms, ginfo, W, H, 1.15))
        if labels is None or n % a.every == 0:
            labels = parts(rgb, box, lms, ginfo, W, H, tracker._ts(), person=None if a.baseline else mask)
        smooth = smooth * 0.4 + grid(labels) * 0.6
        lab = np.where((smooth * 0.6).max(-1) > 8, grid.winner, -1)
        if prev_lab is not None:
            flips.append(int((lab != prev_lab).sum()))
            moves.append(float(np.hypot(box[0] - prev_box[0], box[1] - prev_box[1]) + abs(box[2] - prev_box[2])) / box[2])
        isl.append(islands(lab))
        prev_lab, prev_box = lab, box
        n += 1
    print(f"{n} frames, {'baseline' if a.baseline else 'denoised'}")
    print(f"label flips per frame  {np.mean(flips):5.1f} tiles  (p90 {np.percentile(flips, 90):.0f})")
    print(f"island tiles per frame {np.mean(isl):5.1f}        (frames with islands {np.mean(np.array(isl) > 0):.0%})")
    print(f"box move per frame     {np.mean(moves):6.1%} of box size (p90 {np.percentile(moves, 90):.1%})")


if __name__ == "__main__":
    main()
