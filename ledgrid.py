"""Camera -> MediaPipe tracking -> 15x15 grid -> on-screen LED preview (+ optional serial to Arduino).

Run:
    .venv/bin/python ledgrid.py                      # MacBook camera, preview only
    .venv/bin/python ledgrid.py --camera 1           # another camera (C270, iPhone, ...)
    .venv/bin/python ledgrid.py --port /dev/cu.usbmodem1101   # also drive the Arduino
    .venv/bin/python ledgrid.py --profile c270 --port auto   # find the C270 and the Arduino on their own
    .venv/bin/python ledgrid.py --profile c270 --check-hardware   # see what was found, flash red/green/blue

Distance zones (from shoulder width and which body parts are in view):
    close  seated or near the camera   frames head, shoulders and raised hands   gestures on
    upper  standing a few meters back  frames head to hips                       gestures on
    full   whole body in view          frames the whole figure                   gestures off
Each zone has a default display mode (--zone-modes). A gesture or a 1/2/3 key overrides it until
you change zone. Auto-framing zooms the 15x15 grid onto you so you fill the panel at any distance.

Keys in the preview window:
    1 silhouette  2 skeleton  3 motion  4 parts  5 hand  c one color / color per part
    f auto-framing  g gestures  m mirror  r record  q / Esc quit

The panel shows one color (--color R,G,B); parts and fingers are told apart by brightness.

Gestures: open palm = parts, victory = skeleton, pointing up = motion, closed fist = hand.
Hand mode zooms onto your hand and draws each finger as its own line; gestures pause while it is on, and
it ends when the hand is out of view for 2 s (or press 1-4).
"""

import argparse
import os
import shlex
import subprocess
import sys
import time
from collections import Counter, deque

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

N = 15  # grid size

# Camera profiles: which device to open and zone thresholds tuned for its field of view.
# Shoulder width is measured as a share of frame width, so a narrower lens makes you look wider
# at the same distance. The macbook numbers are tuned live; the c270 numbers are scaled from the
# lens difference (about 1.45x) and still need a check once the camera is plugged in.
CAMERA_PROFILES = {
    "macbook": {"match": ["MacBook", "FaceTime", "Built-in"], "size": (1920, 1080),
                "close_shoulders": 0.30, "full_shoulders": 0.12},
    # The C270 tops out at 1280x720, which tells it apart from the 1080p built-in and iPhone cameras.
    "c270": {"match": ["C270", "Logitech", "USB"], "size": (1280, 720), "close_shoulders": 0.44, "full_shoulders": 0.18},
}
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")

MODES = ["silhouette", "skeleton", "motion", "parts", "hand"]
MODE_COLOR = {  # RGB, before brightness and gamma
    "silhouette": (255, 190, 110),
    "skeleton": (110, 170, 255),
    "motion": (255, 255, 255),
}
ZONES = ["close", "upper", "full"]
DEFAULT_ZONE_MODES = "close=parts,upper=parts,full=parts"
GESTURE_ZONES = {"close", "upper"}  # the recording showed hands unreadable / false readings in full view
GESTURE_TO_MODE = {"Open_Palm": "parts", "Victory": "skeleton", "Pointing_Up": "motion", "Closed_Fist": "hand"}

# Hand mode: the grid zooms onto one hand and draws each finger as its own one-LED-wide line.
FINGERS = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]  # thumb..pinky
PALM = (0, 1, 5, 9, 13, 17)
# label -> (RGB, brightness). 1 palm, 2-6 finger segments, 7-11 fingertips.
FINGER_RGB = [(255, 110, 60), (255, 220, 60), (90, 255, 120), (60, 210, 255), (200, 120, 255)]
HAND_LABELS = [((0, 0, 0), 0.0), ((255, 235, 215), 0.3)] + [(c, 0.75) for c in FINGER_RGB] + [(c, 1.0) for c in FINGER_RGB]
HAND_WEIGHT = np.array([0, 0.6] + [1.5] * 5 + [1.8] * 5, np.float32)  # fingers beat palm, tips beat segments
# One-color output: neighbouring fingers alternate between two levels so they stay apart without hue.
HAND_LEVEL = np.array([0, 0.3] + [0.75, 0.5, 0.75, 0.5, 0.75] + [1.0, 0.8, 1.0, 0.8, 1.0], np.float32)

# Body parts: each LED tile shows one part, so a hand in front of the face stays a hand.
PARTS = ["head", "hand", "arm", "torso", "leg"]
HEAD, HAND, ARM, TORSO, LEG = range(5)
PART_COLOR = np.array([  # RGB
    (255, 205, 150),  # head: warm white
    (80, 255, 170),   # hands: green, they carry the gestures so they stand out
    (255, 140, 70),   # arms: orange
    (110, 140, 255),  # torso: blue
    (190, 110, 255),  # legs: violet
], np.float32)
PART_WEIGHT = np.array([1.3, 2.0, 1.2, 1.0, 1.0], np.float32)  # a tile partly covered by a hand goes to the hand
# One-color output: parts differ by brightness instead of hue (values are perceptual, gamma comes later).
PART_LEVEL = np.array([0.7, 1.0, 0.45, 0.28, 0.2], np.float32)  # head, hand, arm, torso, leg
DEFAULT_COLOR = (255, 200, 140)  # warm white
PART_BONES = {  # pose landmark segments that belong to each part
    HEAD: [(7, 8), (0, 7), (0, 8)],
    HAND: [(15, 17), (15, 19), (15, 21), (17, 19), (16, 18), (16, 20), (16, 22), (18, 20)],
    ARM: [(11, 13), (13, 15), (12, 14), (14, 16)],
    TORSO: [(11, 12), (23, 24), (11, 23), (12, 24), (11, 24), (12, 23)],
    LEG: [(23, 25), (25, 27), (27, 31), (24, 26), (26, 28), (28, 32)],
}
SEG_HAIR, SEG_BODY_SKIN, SEG_FACE_SKIN, SEG_CLOTHES, SEG_OTHER = 1, 2, 3, 4, 5
POSE_EDGES = [(c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS]
FACE_POINTS = range(0, 11)  # nose, eyes, ears, mouth
HAND_EDGES = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 11, 12, 23, 24
KNEES, ANKLES = (25, 26), (27, 28)
NOSE = 0
# Nose-to-shoulder-midpoint distance is 0.61x shoulder width when facing the camera (median of 241 frontal
# frames, IQR 0.58-0.64, recording 2026-12-06 15:27). Unlike shoulder width it barely shrinks when you turn.
NECK_TO_SHOULDERS = 1 / 0.61


# --------------------------------------------------------------------------- tracking

class Tracker:
    """Wraps the three MediaPipe tasks in VIDEO mode."""

    def __init__(self, use_gestures=True):
        video = vision.RunningMode.VIDEO
        self.segmenter = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=os.path.join(MODELS, "selfie_segmenter.tflite")),
            running_mode=video, output_confidence_masks=True))
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=os.path.join(MODELS, "pose_landmarker_lite.task")),
            running_mode=video))
        self.gestures = None
        if use_gestures:
            self.gestures = vision.GestureRecognizer.create_from_options(vision.GestureRecognizerOptions(
                base_options=BaseOptions(model_asset_path=os.path.join(MODELS, "gesture_recognizer.task")),
                running_mode=video))
        self.gestures_on = use_gestures
        self.t0 = time.monotonic()
        self.last_ts = -1

    def _ts(self):
        ts = int((time.monotonic() - self.t0) * 1000)
        ts = max(ts, self.last_ts + 1)  # MediaPipe needs strictly increasing timestamps
        self.last_ts = ts
        return ts

    def mask(self, rgb):
        res = self.segmenter.segment_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self._ts())
        return res.confidence_masks[-1].numpy_view().squeeze().astype(np.float32)  # 1 = person

    def landmarks(self, rgb):
        res = self.pose.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self._ts())
        return res.pose_landmarks[0] if res.pose_landmarks else None

    def gesture(self, rgb):
        """Raw gesture reading, no threshold applied, so recordings show exactly where it falls off."""
        if not self.gestures:
            return None
        res = self.gestures.recognize_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self._ts())
        if not res.hand_landmarks:
            return {"hand": False, "name": "", "score": 0.0, "handed": "", "size": 0.0, "x": 0.0, "y": 0.0,
                    "clipped": False, "landmarks": None}
        lms = res.hand_landmarks[0]
        xs, ys = [l.x for l in lms], [l.y for l in lms]
        top = res.gestures[0][0] if res.gestures and res.gestures[0] else None
        return {
            "hand": True,
            "name": top.category_name if top else "",
            "score": float(top.score) if top else 0.0,
            "handed": res.handedness[0][0].category_name if res.handedness and res.handedness[0] else "",
            "size": float(np.hypot(max(xs) - min(xs), max(ys) - min(ys))),  # bigger = closer to camera
            "x": float(np.mean(xs)), "y": float(np.mean(ys)),
            "clipped": bool(min(xs) < 0 or min(ys) < 0 or max(xs) > 1 or max(ys) > 1),
            "landmarks": lms,
        }

    def close(self):
        for t in (self.segmenter, self.pose, self.gestures):
            if t:
                t.close()


# --------------------------------------------------------------------------- zones

def body_blob(person, landmarks, work=160):
    """The part of the person mask that is actually you: the largest blob plus any blob a visible pose
    point falls in. Bright ceilings and windows sometimes segment as 'person' and used to drag the
    framing box around."""
    h, w = person.shape
    sc = work / max(h, w)
    small = cv2.resize(person.astype(np.uint8), (max(1, int(w * sc)), max(1, int(h * sc))),
                       interpolation=cv2.INTER_NEAREST)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(small, connectivity=8)
    if n <= 2:
        return person
    keep = np.zeros(n, bool)
    keep[1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])] = True
    if landmarks is not None:
        sh, sw = small.shape
        for lm in landmarks:
            if (lm.visibility or 0) > 0.5 and 0 <= lm.x < 1 and 0 <= lm.y < 1:
                keep[comp[int(lm.y * sh), int(lm.x * sw)]] = True
    keep[0] = False
    big = cv2.resize(keep[comp].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    return person & big


def body_metrics(landmarks, mask, aspect):
    """Distance cues that do not depend on camera height or which way you face.

    scale = max(shoulder width, nose-to-shoulders converted to a shoulder width), as a share of frame width.
    Shoulder width alone collapses when you turn sideways, which made a seated person look far away.
    aspect = frame height / width, to put vertical distances in frame-width units.
    """
    m = {"person": False, "shoulder_w": 0.0, "neck": 0.0, "scale": 0.0, "hips": 0, "knees": 0, "ankles": 0,
         "mask_area": 0.0, "bbox": None}
    if mask is not None:
        person = mask > 0.5
        m["mask_area"] = float(person.mean())
        if m["mask_area"] > 0.01:
            ys, xs = np.nonzero(body_blob(person, landmarks))
            if len(xs) == 0:
                ys, xs = np.nonzero(person)
            h, w = mask.shape
            m["bbox"] = (np.percentile(xs, 2) / w, np.percentile(ys, 2) / h,
                         np.percentile(xs, 98) / w, np.percentile(ys, 98) / h)
            m["person"] = True
    if landmarks is not None:
        def seen(i):
            lm = landmarks[i]
            return (lm.visibility or 0) > 0.5 and 0 <= lm.x <= 1 and 0 <= lm.y <= 1
        if seen(L_SHOULDER) and seen(R_SHOULDER):
            ls, rs = landmarks[L_SHOULDER], landmarks[R_SHOULDER]
            m["shoulder_w"] = abs(ls.x - rs.x)  # share of frame width
            if seen(NOSE):
                nose = landmarks[NOSE]
                m["neck"] = float(np.hypot(nose.x - (ls.x + rs.x) / 2, (nose.y - (ls.y + rs.y) / 2) * aspect))
        m["scale"] = max(m["shoulder_w"], NECK_TO_SHOULDERS * m["neck"])
        m["hips"] = int(seen(L_HIP) or seen(R_HIP))
        m["knees"] = int(any(seen(i) for i in KNEES))
        m["ankles"] = int(any(seen(i) for i in ANKLES))
        m["person"] = m["person"] or m["scale"] > 0
    return m


def classify_zone(m, args):
    if not m["person"]:
        return None
    sc = m["scale"]
    if sc:
        if sc >= args.close_shoulders:
            return "close"
        if sc < args.full_shoulders or m["ankles"]:
            return "full"
        if not m["hips"]:  # seated at a desk, or near enough that the hips are below the frame
            return "close"
        return "upper"
    # shoulders not found: fall back to how much of the frame the silhouette covers
    a = m["mask_area"]
    return "close" if a > 0.30 else "full" if a < 0.10 else "upper"


class Steady:
    """Hysteresis: a new value takes over only after winning a share of the recent window."""

    def __init__(self, window, share):
        self.window, self.share = window, share
        self.hist = deque()
        self.value = None

    def update(self, candidate, t):
        self.hist.append((t, candidate))
        while t - self.hist[0][0] > self.window:
            self.hist.popleft()
        top, n = Counter(c for _, c in self.hist).most_common(1)[0]
        if top != self.value and len(self.hist) >= 5 and n >= self.share * len(self.hist):
            self.value = top
        return self.value


# --------------------------------------------------------------------------- auto-framing

def target_box(zone, m, landmarks, ginfo, W, H, margin):
    """Square region of the camera frame (cx, cy, size in pixels) that the 15x15 grid should cover."""
    if zone is None or m["bbox"] is None:
        return None
    bx0, by0, bx1, by1 = m["bbox"][0] * W, m["bbox"][1] * H, m["bbox"][2] * W, m["bbox"][3] * H

    def px(i):
        return landmarks[i].x * W, landmarks[i].y * H

    if zone == "full":
        x0, y0, x1, y1 = bx0, by0, bx1, by1
    elif zone == "upper":  # head to just below the hips
        x0, y0, x1, y1 = bx0, by0, bx1, by1
        if landmarks is not None and m["hips"]:
            y1 = min(by1, max(px(L_HIP)[1], px(R_HIP)[1]) + 0.1 * (by1 - by0))
    else:  # close: head, shoulders and any raised hand
        if landmarks is not None and m["shoulder_w"]:
            (lx, ly), (rx, ry) = px(L_SHOULDER), px(R_SHOULDER)
            sw = m["scale"] * W  # turn-proof width, so turning sideways does not shrink the frame
            cx = (lx + rx) / 2
            x0, x1, y0, y1 = cx - 1.1 * sw, cx + 1.1 * sw, by0, max(ly, ry) + 0.5 * sw
        else:
            x0, y0, x1 = bx0, by0, bx1
            y1 = by0 + (bx1 - bx0)
        if ginfo and ginfo.get("hand"):
            xs = [l.x * W for l in ginfo["landmarks"]]
            ys = [l.y * H for l in ginfo["landmarks"]]
            x0, y0, x1, y1 = min(x0, min(xs)), min(y0, min(ys)), max(x1, max(xs)), max(y1, max(ys))
    size = float(np.clip(max(x1 - x0, y1 - y0) * margin, 0.2 * H, W))  # 0.2*H = max zoom, webcam detail limit
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    # keep the box inside the frame where it fits, so the panel shows no black edges
    cx = float(np.clip(cx, size / 2, W - size / 2)) if size <= W else W / 2
    cy = float(np.clip(cy, size / 2, H - size / 2)) if size <= H else H / 2
    return cx, cy, size


class Framer:
    """Eases the crop box toward its target so zooming feels like a camera move, not a jump."""

    def __init__(self, W, H, speed, deadband=0.06):
        self.default = (W / 2, H / 2, float(H))  # centered square, same as no framing
        self.box = self.default
        self.goal = self.default
        self.speed = speed
        self.deadband = deadband

    def update(self, target):
        tgt = target or self.default
        # Small target changes (breathing, a hand drifting in and out of the box) are ignored, so the whole
        # image does not slide around; the box only moves once you have really moved.
        gx, gy, gs = self.goal
        tx, ty, ts = tgt
        if np.hypot(tx - gx, ty - gy) / gs > self.deadband or abs(ts - gs) / gs > 1.5 * self.deadband:
            self.goal = tgt
        self.box = tuple(b + (g - b) * self.speed for b, g in zip(self.box, self.goal))
        return self.box


def crop(img, box, out):
    """Cut the square box out of img and scale it to out x out (black outside the frame)."""
    cx, cy, size = box
    s = out / size
    M = np.float32([[s, 0, -(cx - size / 2) * s], [0, s, -(cy - size / 2) * s]])
    return cv2.warpAffine(img, M, (out, out), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# --------------------------------------------------------------------------- visual mapping

def to_grid(img):
    """Area-average any single-channel image down to 15x15."""
    return cv2.resize(img, (N, N), interpolation=cv2.INTER_AREA)


def map_silhouette(mask_crop):
    g = to_grid(mask_crop)
    return np.clip((g - 0.15) / 0.6, 0, 1)  # contrast: partly covered cells fade, full cells saturate


def map_skeleton(landmarks, box, W, H, size=300):
    canvas = np.zeros((size, size), np.float32)
    if landmarks is None:
        return to_grid(canvas)
    cx, cy, bs = box
    x0, y0 = cx - bs / 2, cy - bs / 2
    pts = {}
    for i, lm in enumerate(landmarks):
        if (lm.visibility or 0) > 0.5:
            pts[i] = (int((lm.x * W - x0) / bs * size), int((lm.y * H - y0) / bs * size))
    thick = size // N  # about one LED wide after downsampling, at any zoom
    for a, b in POSE_EDGES:
        if a in pts and b in pts and a not in FACE_POINTS and b not in FACE_POINTS:
            cv2.line(canvas, pts[a], pts[b], 1.0, thick, cv2.LINE_AA)
    face = [pts[i] for i in FACE_POINTS if i in pts]
    if face:
        fx, fy = np.mean(face, axis=0).astype(int)
        cv2.circle(canvas, (int(fx), int(fy)), int(thick * 1.3), 1.0, -1, cv2.LINE_AA)
    return np.clip(to_grid(canvas) * 1.8, 0, 1)


class MotionMapper:
    """Differences are taken on the whole frame before cropping, so a moving crop box is not 'motion'."""

    def __init__(self, decay=0.85, gain=12.0):
        self.prev = None
        self.trail = np.zeros((N, N), np.float32)
        self.decay, self.gain = decay, gain

    def __call__(self, gray, box):
        gray = cv2.GaussianBlur(gray, (9, 9), 0).astype(np.float32) / 255.0
        if self.prev is None or self.prev.shape != gray.shape:
            self.prev = gray
        diff = cv2.absdiff(gray, self.prev)
        self.prev = gray
        now = np.clip(to_grid(crop(diff, box, 150)) * self.gain, 0, 1)
        self.trail = np.maximum(self.trail * self.decay, now)
        return self.trail


class PartMapper:
    """Labels every person pixel inside the framing box as head, hand, arm, torso or leg.

    The multiclass segmenter separates hair / face skin / body skin / clothes; the pose skeleton then
    decides which limb a clothes or skin pixel belongs to (nearest bone). Hand landmarks from the
    gesture model, when present, claim their pixels outright.
    """

    S = 64  # label resolution inside the box (about 4x4 labels per LED tile)

    def __init__(self):
        self.seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=os.path.join(MODELS, "selfie_multiclass_256x256.tflite")),
            running_mode=vision.RunningMode.VIDEO, output_confidence_masks=True))
        yy, xx = np.mgrid[0:self.S, 0:self.S]
        self.P = np.stack([xx.ravel(), yy.ravel()], 1).astype(np.float32) + 0.5
        self.labels = None

    def _to_box(self, x, y, box, W, H):
        cx, cy, bs = box
        return np.float32([(x * W - (cx - bs / 2)) / bs * self.S, (y * H - (cy - bs / 2)) / bs * self.S])

    def _part_distances(self, landmarks, box, W, H):
        d = np.full((5, self.S * self.S), np.inf, np.float32)
        if landmarks is None:
            return d
        pts = {i: self._to_box(l.x, l.y, box, W, H) for i, l in enumerate(landmarks) if (l.visibility or 0) >= 0.3}
        # Seated or close: hips are out of view. Estimate them below the shoulders so the torso keeps
        # its shape instead of the arms claiming the whole chest.
        if L_SHOULDER in pts and R_SHOULDER in pts:
            ls, rs = pts[L_SHOULDER], pts[R_SHOULDER]
            sw = float(np.linalg.norm(ls - rs))
            down = np.float32([0, 1.6 * sw])
            pts.setdefault(L_HIP, ls + down)
            pts.setdefault(R_HIP, rs + down)
        for part, bones in PART_BONES.items():
            for a, b in bones:
                if a not in pts or b not in pts:
                    continue
                pa, pb = pts[a], pts[b]
                ab = pb - pa
                t = np.clip(((self.P - pa) @ ab) / max(float(ab @ ab), 1e-6), 0, 1)
                dist = np.linalg.norm(self.P - (pa + t[:, None] * ab), axis=1)
                d[part] = np.minimum(d[part], dist)
        return d

    def __call__(self, frame_rgb, box, landmarks, ginfo, W, H, ts, person=None):
        img = np.ascontiguousarray(crop(frame_rgb, box, 256))
        res = self.seg.segment_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=img), ts)
        conf = np.stack([cv2.resize(m.numpy_view().squeeze(), (self.S, self.S), interpolation=cv2.INTER_AREA)
                         for m in res.confidence_masks], -1)
        cls = conf.argmax(-1).ravel()
        lab = np.full(self.S * self.S, -1, np.int8)
        d = self._part_distances(landmarks, box, W, H)
        have_pose = np.isfinite(d).any()

        lab[(cls == SEG_HAIR) | (cls == SEG_FACE_SKIN)] = HEAD
        skin = cls == SEG_BODY_SKIN
        cloth = (cls == SEG_CLOTHES) | (cls == SEG_OTHER)
        if have_pose:
            skin_parts = np.array([HEAD, HAND, ARM])  # neck, hands, bare arms
            lab[skin] = skin_parts[d[skin_parts][:, skin].argmin(0)]
            cloth_parts = np.array([HEAD, ARM, TORSO, LEG])  # caps and hoods count as head
            lab[cloth] = cloth_parts[d[cloth_parts][:, cloth].argmin(0)]
        else:
            lab[skin], lab[cloth] = HAND, TORSO
        lab = lab.reshape(self.S, self.S)

        hull = np.zeros((self.S, self.S), np.uint8)
        if ginfo and ginfo.get("hand"):  # the hand model is the best evidence of where a hand is
            pts = np.array([self._to_box(l.x, l.y, box, W, H) for l in ginfo["landmarks"]], np.int32)
            cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
            hull = cv2.dilate(hull, np.ones((3, 3), np.uint8))
        lab = self._keep_body(lab, d, hull, box, person)
        lab[(hull > 0) & (lab >= 0)] = HAND
        self.labels = lab
        return lab

    def _keep_body(self, lab, d, hull, box, person):
        """Drop labeled patches that are not part of you: a bright ceiling or window read as skin or clothes.
        Keeps pixels the full-frame person mask agrees with, then only blobs that touch the skeleton,
        the detected hand, or are the largest blob."""
        fg = lab >= 0
        if person is not None:
            fg &= cv2.resize(crop(person, box, 256), (self.S, self.S), interpolation=cv2.INTER_AREA) > 0.4
        fg |= (hull > 0) & (lab >= 0)
        n, comp, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
        if n <= 1:
            return np.where(fg, lab, -1).astype(np.int8)
        near = (d.min(0) < 0.06 * self.S).reshape(self.S, self.S) | (hull > 0)
        keep = np.zeros(n, bool)
        keep[1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])] = True
        keep[np.unique(comp[near & fg])] = True
        keep[0] = False
        return np.where(keep[comp], lab, -1).astype(np.int8)

    def close(self):
        self.seg.close()


class PartGrid:
    """Part labels -> 15x15 RGB. Each tile takes its dominant part; tiles split between parts dim,
    which draws a dark seam between, say, a hand and the face behind it.

    A tile keeps its previous part unless another part beats it by `stick` (edge tiles otherwise flip
    every frame as the segmentation wobbles). With `mono` set to an RGB color, every part is drawn in
    that one color and told apart by brightness (PART_LEVEL)."""

    def __init__(self, stick=1.3):
        self.stick = stick
        self.winner = None

    def __call__(self, lab, mono=None):
        cov = np.stack([to_grid((lab == k).astype(np.float32)) for k in range(len(PARTS))], -1)  # share per tile
        total = cov.sum(-1)
        score = cov * PART_WEIGHT
        if self.winner is not None and self.stick > 1:
            prev = self.winner[..., None]
            idx = np.maximum(prev, 0)
            boosted = np.take_along_axis(score, idx, -1) * np.where(prev >= 0, self.stick, 1.0)
            np.put_along_axis(score, idx, boosted, -1)
        winner = score.argmax(-1)
        share = np.take_along_axis(cov, winner[..., None], -1)[..., 0] / np.maximum(total, 1e-6)
        bright = np.clip((total - 0.15) / 0.6, 0, 1)
        bright = np.where(share < 0.55, bright * 0.45, bright)
        self.winner = np.where(bright > 0, winner, -1)
        if mono is not None:
            return (PART_LEVEL[winner] * bright)[..., None] * mono
        return PART_COLOR[winner] * bright[..., None]


class HandSmoother:
    """Steadies the 21 hand points between frames; drops the hand after a short gap."""

    def __init__(self, alpha=0.55, keep_frames=8):
        self.alpha, self.keep = alpha, keep_frames
        self.pts, self.lost, self.last_seen = None, 0, 0.0

    def update(self, ginfo, W, H, t):
        if ginfo and ginfo.get("hand"):
            p = np.array([(l.x * W, l.y * H) for l in ginfo["landmarks"]], np.float32)
            if self.pts is None or np.abs(p - self.pts).max() > 0.25 * W:  # new hand, or a jump: no easing
                self.pts = p
            else:
                self.pts = self.pts + (p - self.pts) * self.alpha
            self.lost, self.last_seen = 0, t
        else:
            self.lost += 1
            if self.lost > self.keep:
                self.pts = None
        return self.pts


def hand_box(pts, W, H, margin=1.35):
    """Square box around the hand so it fills the panel."""
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    size = float(np.clip(max(x1 - x0, y1 - y0) * margin, 0.15 * H, W))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    cx = float(np.clip(cx, size / 2, W - size / 2)) if size <= W else W / 2
    cy = float(np.clip(cy, size / 2, H - size / 2)) if size <= H else H / 2
    return cx, cy, size


def finger_extension(pts):
    """0..1 per finger (thumb..pinky): 1 = straight out, 0 = folded. Works at any hand size or angle."""
    palm = float(np.linalg.norm(pts[9] - pts[0])) + 1e-6  # wrist to middle knuckle
    ext = []
    for f, chain in enumerate(FINGERS):
        if f == 0:  # thumb: how far the tip sits from the index knuckle
            r = np.linalg.norm(pts[4] - pts[5]) / palm
            ext.append(np.clip((r - 0.35) / 0.45, 0, 1))
        else:  # tip-to-wrist against knuckle-to-wrist: about 1.9 straight, under 1.1 curled
            r = np.linalg.norm(pts[chain[-1]] - pts[0]) / (np.linalg.norm(pts[chain[0]] - pts[0]) + 1e-6)
            ext.append(np.clip((r - 1.1) / 0.6, 0, 1))
    return np.array(ext, np.float32)


def map_hand(pts, box, size=300, mono=None):
    """Hand points -> 15x15 RGB: dim palm, one colored line per finger, bright fingertips.
    Each tile takes its dominant label so neighbouring fingers stay separate colors."""
    cx, cy, bs = box
    q = ((pts - np.float32([cx - bs / 2, cy - bs / 2])) / bs * size).astype(np.int32)
    lab = np.zeros((size, size), np.uint8)
    thick = size // N  # one LED wide
    cv2.fillConvexPoly(lab, cv2.convexHull(q[list(PALM)]), 1)
    for f, chain in enumerate(FINGERS):
        for a, b in zip(chain[:-1], chain[1:]):  # thumb from its base joint, the others from the knuckle
            cv2.line(lab, tuple(q[a]), tuple(q[b]), 2 + f, thick)
        cv2.circle(lab, tuple(q[chain[-1]]), int(thick * 0.75), 7 + f, -1)
    cov = np.stack([to_grid((lab == k).astype(np.float32)) for k in range(len(HAND_LABELS))], -1)
    cov[..., 0] = 0
    winner = (cov * HAND_WEIGHT).argmax(-1)
    win_cov = np.take_along_axis(cov, winner[..., None], -1)[..., 0]
    rgb = np.array([c for c, _ in HAND_LABELS], np.float32)[winner]
    ext = finger_extension(pts)
    fac = np.concatenate([[1.0, 1.0], 0.25 + 0.75 * ext, 0.25 + 0.75 * ext]).astype(np.float32)  # folded = dim
    base = HAND_LEVEL if mono is not None else np.array([b for _, b in HAND_LABELS], np.float32)
    gain = (base * fac)[winner]
    bright = np.clip(win_cov / 0.25, 0, 1) * gain  # a quarter of a tile covered is enough to light it
    return bright[..., None] * (mono if mono is not None else rgb)


# --------------------------------------------------------------------------- preview drawing

def draw_view(frame, mode, mask, landmarks, ginfo, accepted, box, zone, height=480, part_labels=None):
    """Camera view with what the tracker sees, plus the framing box and its 15x15 grid."""
    H, W = frame.shape[:2]
    view = frame.copy()
    lw = max(1, round(W / 480))
    if mode == "silhouette" and mask is not None:
        tint = np.zeros_like(view)
        tint[:] = (60, 140, 255)
        m = (mask > 0.5)[..., None]
        view = np.where(m, cv2.addWeighted(view, 0.5, tint, 0.5, 0), view)
    if mode == "parts" and part_labels is not None:
        S = part_labels.shape[0]
        color = np.zeros((S, S, 3), np.uint8)
        color[part_labels >= 0] = PART_COLOR[part_labels[part_labels >= 0]][:, ::-1].astype(np.uint8)
        cx, cy, bs = box
        k = bs / S
        M = np.float32([[k, 0, cx - bs / 2], [0, k, cy - bs / 2]])  # box pixels -> frame pixels
        big = cv2.warpAffine(color, M, (W, H), flags=cv2.INTER_NEAREST)
        has = (big.sum(-1) > 0)[..., None]
        view = np.where(has, cv2.addWeighted(view, 0.45, big, 0.55, 0), view)
    if mode == "skeleton" and landmarks is not None:
        for a, b in POSE_EDGES:
            la, lb = landmarks[a], landmarks[b]
            if (la.visibility or 0) > 0.5 and (lb.visibility or 0) > 0.5:
                cv2.line(view, (int(la.x * W), int(la.y * H)), (int(lb.x * W), int(lb.y * H)), (255, 170, 110), 2 * lw)
    if ginfo and ginfo["hand"]:
        pts = [(int(l.x * W), int(l.y * H)) for l in ginfo["landmarks"]]
        color = (90, 220, 90) if accepted else (60, 160, 255)  # green = counted, orange = below threshold
        for a, b in HAND_EDGES:
            cv2.line(view, pts[a], pts[b], color, 2 * lw, cv2.LINE_AA)
        x0, y0 = min(p[0] for p in pts), min(p[1] for p in pts)
        cv2.putText(view, f"{ginfo['name'] or '?'} {ginfo['score']:.2f}", (max(x0, 4), max(y0 - 8, 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55 * lw, color, 2, cv2.LINE_AA)
    # framing box with the LED grid inside it: each cell is one LED
    cx, cy, s = box
    bx0, by0 = cx - s / 2, cy - s / 2
    for i in range(1, N):
        p = i * s / N
        cv2.line(view, (int(bx0 + p), int(by0)), (int(bx0 + p), int(by0 + s)), (80, 80, 80), 1)
        cv2.line(view, (int(bx0), int(by0 + p)), (int(bx0 + s), int(by0 + p)), (80, 80, 80), 1)
    cv2.rectangle(view, (int(bx0), int(by0)), (int(bx0 + s), int(by0 + s)), (255, 255, 255), 2 * lw)
    cv2.putText(view, zone or "nobody", (int(bx0) + 6, int(by0) + 24 * lw), cv2.FONT_HERSHEY_SIMPLEX,
                0.7 * lw, (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.resize(view, (int(W * height / H), height))


def render_panel(grid_rgb, size):
    """Draw the LED panel the way it will look: lit cells, dark dividers, slight diffusion."""
    cell = size // N
    img = np.zeros((cell * N, cell * N, 3), np.uint8)
    bgr = grid_rgb[..., ::-1]
    gap = max(2, cell // 12)
    for y in range(N):
        for x in range(N):
            c = tuple(int(v) for v in bgr[y, x])
            base = tuple(max(v, 14) for v in c)  # unlit cells stay faintly visible
            cv2.rectangle(img, (x * cell + gap, y * cell + gap), ((x + 1) * cell - gap, (y + 1) * cell - gap), base, -1)
    glow = cv2.GaussianBlur(img, (0, 0), cell * 0.25)
    return cv2.addWeighted(img, 0.8, glow, 0.5, 0)


class Recorder:
    """'r' key: saves the preview video, the raw camera video, and a per-frame CSV."""

    FIELDS = ["frame", "t", "zone", "zone_raw", "mode", "override", "shoulder_w", "neck", "scale", "hips", "knees", "ankles",
              "mask_area", "box_cx", "box_cy", "box_size", "hand", "raw_name", "raw_score", "handed",
              "hand_size", "hand_x", "hand_y", "clipped", "accepted", "vote_share", "switched_to", "fps"]

    def __init__(self):
        self.writer = None

    @property
    def on(self):
        return self.writer is not None

    def start(self, preview_shape, raw_shape, fps=30):
        import csv
        folder = os.path.join(HERE, "recordings")
        os.makedirs(folder, exist_ok=True)
        self.base = os.path.join(folder, time.strftime("%Y%m%d-%H%M%S"))
        four = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(self.base + ".mp4", four, fps, preview_shape[1::-1])
        self.raw = cv2.VideoWriter(self.base + "_raw.mp4", four, fps, raw_shape[1::-1])  # rerun models later
        self.file = open(self.base + ".csv", "w", newline="")
        self.csv = csv.DictWriter(self.file, fieldnames=self.FIELDS)
        self.csv.writeheader()
        self.n, self.t0 = 0, time.monotonic()
        print(f"recording -> {self.base}.mp4 / _raw.mp4 / .csv", flush=True)

    def write(self, preview, raw, row):
        self.writer.write(preview)
        self.raw.write(raw)
        self.csv.writerow(dict(row, frame=self.n, t=round(time.monotonic() - self.t0, 3)))
        self.n += 1

    def stop(self):
        if not self.on:
            return
        self.writer.release()
        self.raw.release()
        self.file.close()
        print(f"saved {self.n} frames to {self.base}.mp4 / _raw.mp4 / .csv", flush=True)
        self.writer = None


# --------------------------------------------------------------------------- output

def led_order(grid_rgb, serpentine=True, rotate=0, flipx=False):
    """Arrange grid pixels into the order they sit on the strip. Fix wiring here, not in firmware."""
    g = np.rot90(grid_rgb, k=rotate // 90)
    if flipx:
        g = g[:, ::-1]
    g = g.copy()
    if serpentine:
        g[1::2] = g[1::2, ::-1]  # odd rows run right-to-left
    return g.reshape(-1, 3)


class LedSerial:
    """Frame = 0xA5 0x5A + 675 RGB bytes + checksum. Arduino replies 'K' after FastLED.show()."""

    HEADER = bytes([0xA5, 0x5A])

    def __init__(self, port, baud, gamma=2.2):
        import serial
        self.port = port
        self.ser = serial.serial_for_url(port, baudrate=baud, timeout=0)
        self.lut = (np.linspace(0, 1, 256) ** gamma * 255).round().astype(np.uint8)
        self.ready = False
        self.sent_at = 0.0
        self.boot = time.monotonic()
        self.frames = 0
        self.saw_boot = False   # got the firmware's 'R'
        self.last_reply = None  # time of the last 'R' or 'K'

    def poll(self):
        data = self.ser.read(self.ser.in_waiting or 1)
        if b"R" in data:
            self.saw_boot = True
        if b"R" in data or b"K" in data:
            self.ready = True
            self.last_reply = time.monotonic()
        # Uno resets when the port opens; if its 'R' was missed, try anyway after 2.5 s.
        # If an ack goes missing, resend after 250 ms instead of stalling.
        now = time.monotonic()
        if not self.ready and ((self.frames == 0 and now - self.boot > 2.5) or (self.frames and now - self.sent_at > 0.25)):
            self.ready = True

    def send(self, strip_rgb):
        self.poll()
        if not self.ready:
            return False
        payload = self.lut[strip_rgb].tobytes()
        self.ser.write(self.HEADER + payload + bytes([sum(payload) & 0xFF]))
        self.ready = False
        self.sent_at = time.monotonic()
        self.frames += 1
        return True

    def wait_reply(self, timeout):
        """Wait for the next 'R' or 'K'. True if one came."""
        t0, before = time.monotonic(), self.last_reply
        while time.monotonic() - t0 < timeout:
            self.poll()
            if self.last_reply != before:
                return True
            time.sleep(0.01)
        return False

    def status(self):
        now = time.monotonic()
        if self.last_reply is not None and now - self.last_reply < 1.5:
            return f"connected {os.path.basename(self.port)}"
        if self.last_reply is None and now - self.boot < 2.5:
            return f"waiting for board {os.path.basename(self.port)}"
        return f"no reply from {os.path.basename(self.port)}"

    def close(self):
        try:
            self.ser.write(self.HEADER + bytes(N * N * 3) + bytes([0]))  # blank the panel
            self.ser.flush()
        except Exception:
            pass
        self.ser.close()


def find_arduino_ports():
    """USB serial ports an Arduino shows up as (Uno/Nano Every: usbmodem; clones with CH340: usbserial)."""
    import glob
    pats = ["/dev/cu.usbmodem*", "/dev/cu.usbserial*", "/dev/cu.wchusbserial*", "/dev/ttyACM*", "/dev/ttyUSB*"]
    return sorted(p for pat in pats for p in glob.glob(pat))


def open_arduino(port, baud):
    """--port auto picks the first Arduino-looking port; returns None if there is none (yet)."""
    if port == "auto":
        ports = find_arduino_ports()
        if not ports:
            return None
        port = ports[0]
    try:
        return LedSerial(port, baud)
    except Exception as e:
        print(f"could not open {port}: {e}", flush=True)
        return None


# --------------------------------------------------------------------------- main loop

def ensure_camera_permission(timeout=60):
    """Ask macOS for camera access and wait for the answer (OpenCV asks but gives up immediately)."""
    try:
        import AVFoundation as AVF
    except ImportError:
        return
    media = AVF.AVMediaTypeVideo
    status = AVF.AVCaptureDevice.authorizationStatusForMediaType_(media)
    if status == 0:  # not determined yet: show the system prompt and wait
        print("Waiting for you to click Allow on the macOS camera prompt...", flush=True)
        answer = {}
        AVF.AVCaptureDevice.requestAccessForMediaType_completionHandler_(media, lambda ok: answer.setdefault("ok", ok))
        t = time.monotonic()
        while "ok" not in answer and time.monotonic() - t < timeout:
            time.sleep(0.1)
        status = 3 if answer.get("ok") else AVF.AVCaptureDevice.authorizationStatusForMediaType_(media)
    if status in (1, 2):
        raise SystemExit("Camera access is denied for the app running this. Turn it on in System Settings > "
                         "Privacy & Security > Camera (look for Terminal), then run again.")


def list_cameras():
    """Camera names in the order OpenCV's AVFoundation backend numbers them."""
    try:
        import AVFoundation as AVF
        # OpenCV 5's AVFoundation backend numbers video and muxed devices sorted by uniqueID, not in the
        # system's order. With a C270 plugged in that puts it at index 0 ahead of the built-in camera
        # (checked 2026-12-07: system order MacBook, C270, iPhone; OpenCV order C270, MacBook, iPhone).
        devs = (list(AVF.AVCaptureDevice.devicesWithMediaType_(AVF.AVMediaTypeVideo))
                + list(AVF.AVCaptureDevice.devicesWithMediaType_(AVF.AVMediaTypeMuxed)))
        return [str(d.localizedName()) for d in sorted(devs, key=lambda d: str(d.uniqueID()))]
    except Exception:
        return []


def probe_camera(index, timeout=2.0):
    """Open a camera at its largest size and return (width, height, mean brightness), or None."""
    cap = cv2.VideoCapture(int(index), cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    frame, t0 = None, time.monotonic()
    while time.monotonic() - t0 < timeout:  # first frames can be black while the sensor warms up
        ok, f = cap.read()
        if ok:
            frame = f
            if time.monotonic() - t0 > 0.6:
                break
    cap.release()
    if frame is None:
        return None
    return frame.shape[1], frame.shape[0], float(frame.mean())


def resolve_profile(name, probe=True):
    """Find the profile's camera: name match in OpenCV's numbering, confirmed by opening it and checking its
    native size. If the names mislead, every camera is probed and the one with the profile's size wins.
    Returns (index, description, probe result or None)."""
    prof = CAMERA_PROFILES[name]
    names = list_cameras()
    named = [i for i, cam in enumerate(names) if any(m.lower() in cam.lower() for m in prof["match"])]
    if not probe:
        if named:
            return str(named[0]), names[named[0]], None
        raise SystemExit(f"No camera matching profile {name!r}. Cameras found: {names or 'none'}. "
                         "Plug it in, or pass --camera with an index.")
    ensure_camera_permission()
    want = tuple(prof["size"])
    seen = {}
    others = [i for i in range(max(len(names), 3)) if i not in named]
    for i in named + others:
        got = probe_camera(i)
        seen[i] = got
        if got and got[:2] == want:
            label = names[i] if i < len(names) else f"camera {i}"
            if i not in named:
                label += " (found by its size, not its name)"
            return str(i), label, got
    found = ", ".join(f"{i}: {names[i] if i < len(names) else '?'} {g[0]}x{g[1]}" if g else f"{i}: no picture"
                      for i, g in seen.items())
    if named:  # right name, unexpected size (another model or macOS setting): trust the name
        i = named[0]
        size = f"{seen[i][0]}x{seen[i][1]}" if seen[i] else "not giving a picture"
        print(f"warning: {names[i]} is {size}, expected {want[0]}x{want[1]}; using it anyway", flush=True)
        return str(i), names[i], seen[i]
    raise SystemExit(f"No camera for profile {name!r} ({want[0]}x{want[1]}). Found {found or 'none'}. "
                     "Plug it in, or pass --camera with an index.")


def check_hardware(args):
    """--check-hardware: say which camera and Arduino port would be used, then flash red, green, blue."""
    cam_ok = led_ok = True
    print("camera")
    if args.camera is not None:
        got = probe_camera(args.camera) if str(args.camera).isdigit() else None
        idx, label = args.camera, "(--camera)"
    else:
        idx, label, got = resolve_profile(args.profile)
    if got:
        print(f"  {args.profile}: index {idx} {label}, {got[0]}x{got[1]}, mean brightness {got[2]:.0f}")
        if got[2] < 25:
            print("  the picture is nearly black: lens cover on, or too dark")
    else:
        print(f"  index {idx} {label}: no picture")
        cam_ok = False

    print("arduino")
    ports = find_arduino_ports()
    port = ports[0] if args.port in (None, "auto") and ports else args.port
    if port in (None, "auto"):
        print("  no Arduino port found (looked for /dev/cu.usbmodem*, /dev/cu.usbserial*). Plug it in over USB,\n"
              "  and close the Arduino IDE Serial Monitor if it is open.")
        return 1
    if len(ports) > 1 and args.port in (None, "auto"):
        print(f"  several ports {ports}; using {port} (pass --port to pick another)")
    leds = LedSerial(port, args.baud)
    booted = leds.wait_reply(4.0)  # opening the port resets an Uno; the sketch says 'R' after its self-test
    print(f"  {port}: " + ("firmware said ready" if booted else
                             "no 'R' yet (fine if the frames below get replies; some boards do not reset on connect)"))
    level = int(255 * min(args.brightness, 0.2))
    for name, rgb in (("red", (level, 0, 0)), ("green", (0, level, 0)), ("blue", (0, 0, level))):
        leds.ready = True
        leds.send(np.tile(np.uint8(rgb), (N * N, 1)))
        acked = leds.wait_reply(1.0)
        print(f"  {name:5s} frame " + ("shown (board replied)" if acked else "sent, no reply"))
        led_ok &= acked
        time.sleep(0.7)
    leds.close()
    if not led_ok:
        print("  no replies: check the sketch is uploaded, --baud matches it (500000), and the Serial Monitor is closed")
    print("all good" if cam_ok and led_ok else "see above")
    return 0 if cam_ok and led_ok else 1


def open_source(src):
    if str(src).isdigit():
        ensure_camera_permission()
        cap = cv2.VideoCapture(int(src), cv2.CAP_AVFOUNDATION)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(
            f"Could not open camera/source {src!r}. On macOS, allow camera access for the app running this "
            "(System Settings > Privacy & Security > Camera), then try --camera 0 / 1 / 2.")
    return cap


def parse_zone_modes(text):
    out = {}
    for part in text.split(","):
        z, m = (s.strip() for s in part.split("="))
        if z not in ZONES or m not in MODES:
            raise SystemExit(f"--zone-modes: unknown zone or mode in {part!r}")
        out[z] = m
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=list(CAMERA_PROFILES), default="macbook",
                    help="camera profile: picks the device by name and its zone thresholds")
    ap.add_argument("--camera", help="override: camera index, or a video file path")
    ap.add_argument("--port", help="Arduino serial port, e.g. /dev/cu.usbmodem1101, or 'auto' to find it "
                    "(and keep looking if it is not plugged in yet)")
    ap.add_argument("--check-hardware", action="store_true",
                    help="print the camera and Arduino port that would be used, flash red/green/blue, and exit")
    ap.add_argument("--sim", action="store_true",
                    help="drive the true-size panel simulator (sim.py) through a virtual serial port")
    ap.add_argument("--sim-args", default="", help='extra sim.py options, e.g. "--gap-mm 30 --origin top-right"')
    ap.add_argument("--baud", type=int, default=500000)
    ap.add_argument("--brightness", type=float, default=0.6, help="0..1, also limits power draw")
    ap.add_argument("--color", default=",".join(map(str, DEFAULT_COLOR)),
                    help="R,G,B of the one panel color; parts and fingers differ by brightness (c toggles)")
    ap.add_argument("--multicolor", action="store_true", help="start with a color per part instead (c toggles)")
    ap.add_argument("--stick", type=float, default=1.3,
                    help="how much another part must beat a tile's current part to take it over (1 = off)")
    ap.add_argument("--frame-deadband", type=float, default=0.06,
                    help="framing ignores target moves smaller than this share of the box")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0, help="panel orientation fix")
    ap.add_argument("--flipx", action="store_true", help="panel orientation fix")
    ap.add_argument("--no-serpentine", action="store_true", help="every row starts on the left")
    ap.add_argument("--zone-modes", default=DEFAULT_ZONE_MODES, help="default display mode per zone")
    ap.add_argument("--close-shoulders", type=float, default=None,
                    help="shoulder width (share of frame width) at or above which you are 'close'")
    ap.add_argument("--full-shoulders", type=float, default=None,
                    help="shoulder width below which you are 'full' (also 'full' when ankles are in view)")
    ap.add_argument("--zone-window", type=float, default=0.8, help="seconds a new zone must win before switching")
    ap.add_argument("--no-framing", action="store_true", help="start with auto-framing off (f toggles)")
    ap.add_argument("--frame-speed", type=float, default=0.12, help="0..1 per frame, how fast framing follows")
    ap.add_argument("--margin", type=float, default=1.15, help="space around you inside the frame")
    ap.add_argument("--no-gestures", action="store_true")
    ap.add_argument("--gesture-threshold", type=float, default=0.5, help="min confidence for a frame to vote")
    ap.add_argument("--gesture-window", type=float, default=0.6, help="seconds of frames that vote")
    ap.add_argument("--gesture-votes", type=float, default=0.6, help="share of the window needed to trigger")
    ap.add_argument("--gesture-every", type=int, default=2, help="run the gesture model every Nth frame")
    ap.add_argument("--parts-every", type=int, default=2, help="refresh part labels every Nth frame")
    ap.add_argument("--mask-every", type=int, default=2,
                    help="in parts/skeleton/motion modes, refresh the full-frame body mask every Nth frame")
    ap.add_argument("--record", action="store_true", help="start recording immediately (r toggles)")
    ap.add_argument("--headless", action="store_true", help="no window (for testing)")
    ap.add_argument("--frames", type=int, default=0, help="stop after N frames (0 = run until q)")
    ap.add_argument("--snapshot", help="write the last preview image here")
    args = ap.parse_args()
    zone_modes = parse_zone_modes(args.zone_modes)
    prof = CAMERA_PROFILES[args.profile]
    if args.close_shoulders is None:
        args.close_shoulders = prof["close_shoulders"]
    if args.full_shoulders is None:
        args.full_shoulders = prof["full_shoulders"]
    if args.check_hardware:
        sys.exit(check_hardware(args))
    if args.camera is None:
        args.camera, cam_name, got = resolve_profile(args.profile)
        size = f", {got[0]}x{got[1]}" if got else ""
        print(f"profile {args.profile}: using camera {args.camera} ({cam_name}{size})", flush=True)

    cap = open_source(args.camera)
    tracker = Tracker(use_gestures=not args.no_gestures)
    motion = MotionMapper()
    parts = PartMapper()
    part_grid = PartGrid(args.stick)
    mono_color = np.array([float(v) for v in args.color.split(",")], np.float32)
    mono = not args.multicolor
    hand_s = HandSmoother()
    hand_pts = None
    sim_proc = None
    if args.sim:  # the simulator decodes the same bytes an Arduino would get
        sim_proc = subprocess.Popen([sys.executable, os.path.join(HERE, "sim.py")] + shlex.split(args.sim_args),
                                    stdout=subprocess.PIPE, text=True)
        args.port = sim_proc.stdout.readline().strip()
        args.baud = 115200  # virtual ports reject 500000; sim.py paces frames like the real link instead
        print(f"simulator on {args.port}", flush=True)
    leds = open_arduino(args.port, args.baud) if args.port else None
    if leds:
        print(f"LEDs on {leds.port}", flush=True)
    elif args.port == "auto":
        print("no Arduino yet; will keep looking", flush=True)
    last_scan = time.monotonic()
    zone_steady = Steady(args.zone_window, 0.7)
    framer = None
    framing = not args.no_framing

    mirror = True
    zone = prev_zone = None
    override = None
    smooth = np.zeros((N, N, 3), np.float32)
    part_labels = None
    mask = None
    gesture_name, ginfo = None, None
    votes = deque()
    fired_at, fired_text = -10.0, ""
    rec = Recorder()
    record_pending = args.record
    last_snap = 0.0
    os.makedirs(os.path.join(HERE, "snapshots"), exist_ok=True)
    fps, t_prev, count = 0.0, time.monotonic(), 0
    preview = None
    mode = zone_modes["close"]

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if mirror:
                frame = cv2.flip(frame, 1)
            frame = np.ascontiguousarray(frame)
            H, W = frame.shape[:2]
            if framer is None:
                framer = Framer(W, H, args.frame_speed, args.frame_deadband)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            t_now = time.monotonic()

            # 1. tracking: body mask and pose every frame (they drive zones and framing)
            # the full-frame mask drives zones and framing; silhouette mode also draws it, so it runs every frame there
            if mode == "silhouette" or mask is None or count % args.mask_every == 0:
                mask = tracker.mask(rgb)
            landmarks = tracker.landmarks(rgb)
            metrics = body_metrics(landmarks, mask, H / W)
            zone_raw = classify_zone(metrics, args)
            zone = zone_steady.update(zone_raw, t_now)
            if zone != prev_zone:  # new zone: its default mode returns, gestures start fresh
                if override != "hand":  # hand mode follows the hand, not the body, so it survives zone changes
                    override = None
                gesture_name = None
                votes.clear()
                prev_zone = zone

            # gestures only where the recording showed they read reliably
            gestures_live = tracker.gestures_on and zone in GESTURE_ZONES and mode != "hand"
            hand_live = mode == "hand"  # hand mode needs the hand points every frame, in any zone
            if not (gestures_live or hand_live):
                ginfo = None
            elif hand_live or count % args.gesture_every == 0:
                ginfo = tracker.gesture(rgb)
            hand_pts = hand_s.update(ginfo, W, H, t_now) if hand_live else None
            if hand_live and t_now - hand_s.last_seen > 2.0:  # hand gone for 2 s: back to the zone's mode
                override = None
            accepted = (ginfo["name"] if gestures_live and ginfo and ginfo["hand"] and ginfo["name"] in GESTURE_TO_MODE
                        and ginfo["score"] >= args.gesture_threshold else None)
            # Voting instead of an unbroken hold: confidence flickers frame to frame, so a gesture
            # triggers when it wins enough of the last window, and re-arms once it fades.
            votes.append((t_now, accepted))
            while t_now - votes[0][0] > args.gesture_window:
                votes.popleft()
            tally = Counter(a for _, a in votes if a)
            top, top_n = tally.most_common(1)[0] if tally else (None, 0)
            held = top_n / len(votes)
            switched = ""
            if top and len(votes) >= 5 and held >= args.gesture_votes:
                if gesture_name != top:
                    gesture_name = top
                    override = switched = GESTURE_TO_MODE[top]
                    fired_at, fired_text = t_now, f"{top} -> {override}"
                    if override == "hand":
                        hand_s.last_seen = t_now  # give the hand mode its 2 s grace from the trigger
            elif held < args.gesture_votes / 2:
                gesture_name = None
            mode = override or zone_modes.get(zone, mode)

            # 2. framing + visual mapping
            if not framing:
                target = None
            elif mode == "hand" and hand_pts is not None:
                target = hand_box(hand_pts, W, H)
            else:
                target = target_box(zone, metrics, landmarks, ginfo, W, H, args.margin)
            framer.speed = 0.3 if mode == "hand" else args.frame_speed  # hands move fast; follow them closely
            box = framer.update(target)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            motion_level = motion(gray, box)  # always updated so switching to motion has no jump
            if mode != "parts":
                part_labels = None
            if mode == "hand":
                rgbf = (map_hand(hand_pts, box, mono=mono_color if mono else None) if hand_pts is not None
                        else np.zeros((N, N, 3), np.float32))
            elif zone is None:
                rgbf = np.zeros((N, N, 3), np.float32)  # nobody there: fade out
            elif mode == "parts":
                if part_labels is None or count % args.parts_every == 0:
                    part_labels = parts(rgb, box, landmarks, ginfo, W, H, tracker._ts(), person=mask)
                rgbf = part_grid(part_labels, mono_color if mono else None)
            else:
                if mode == "silhouette":
                    level = map_silhouette(crop(mask, box, 150))
                elif mode == "skeleton":
                    level = map_skeleton(landmarks, box, W, H)
                else:
                    level = motion_level
                rgbf = level[..., None] * (mono_color if mono else np.array(MODE_COLOR[mode], np.float32))
            if mode == "motion":
                smooth = rgbf
            elif mode == "hand":  # points are already smoothed; keep fingers crisp
                smooth = smooth * 0.15 + rgbf * 0.85
            else:
                smooth = smooth * 0.4 + rgbf * 0.6  # calm flicker
            grid = (smooth * args.brightness).clip(0, 255).astype(np.uint8)

            # 3. serial
            if args.port == "auto" and leds is None and t_now - last_scan > 2.0:  # plugged in later
                last_scan = t_now
                leds = open_arduino("auto", args.baud)
                if leds:
                    print(f"LEDs on {leds.port}", flush=True)
            if leds:
                try:
                    leds.send(led_order(grid, not args.no_serpentine, args.rotate, args.flipx))
                except Exception as e:  # unplugged: keep the preview running, look for it again
                    print(f"lost {leds.port}: {e}", flush=True)
                    try:
                        leds.ser.close()
                    except Exception:
                        pass
                    leds = None

            # 4. preview
            now = time.monotonic()
            fps = fps * 0.9 + (1.0 / max(now - t_prev, 1e-6)) * 0.1
            t_prev = now
            view = draw_view(frame, mode, mask, landmarks, ginfo, accepted, box, zone, part_labels=part_labels)
            panel = render_panel(grid, 480)
            if now - fired_at < 0.4:  # flash so a trigger is visible even when the mode is unchanged
                cv2.rectangle(panel, (0, 0), (panel.shape[1] - 1, panel.shape[0] - 1), (90, 220, 90), 8)
            if not tracker.gestures_on:
                gtxt = "off"
            elif mode == "hand":
                gtxt = "paused in hand mode" + ("" if hand_pts is not None else " (no hand seen)")
            elif not gestures_live:
                gtxt = "not in this zone"
            elif now - fired_at < 1.5:
                gtxt = f"TRIGGERED {fired_text}"
            elif top:
                gtxt = f"{top} {held:.0%} (need {args.gesture_votes:.0%})"
            else:
                gtxt = "ready"
            status = (f"zone {zone or 'nobody'}  |  {mode}{' (override)' if override else ''}  |  "
                      f"gestures: {gtxt}  |  size {metrics['scale']:.2f}  |  "
                      f"framing {'on' if framing else 'off'}  |  {'one color' if mono else 'multicolor'}  |  "
                      f"{fps:4.1f} fps")
            if leds:
                status += f"  |  arduino: {leds.status()}, {leds.frames} frames"
            elif args.port == "auto":
                status += "  |  arduino: not found"
            width = view.shape[1] + panel.shape[1]
            bar = np.zeros((36, width, 3), np.uint8)
            cv2.putText(bar, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
            if rec.on:
                cv2.circle(bar, (width - 20, 18), 8, (40, 40, 230), -1)
            preview = np.vstack([np.hstack([view, panel]), bar])

            if record_pending:
                rec.start(preview.shape, frame.shape)
                record_pending = False
            if rec.on:
                gi = ginfo or {}
                rec.write(preview, frame, {
                    "zone": zone or "", "zone_raw": zone_raw or "", "mode": mode, "override": override or "",
                    "shoulder_w": round(metrics["shoulder_w"], 3), "neck": round(metrics["neck"], 3),
                    "scale": round(metrics["scale"], 3), "hips": metrics["hips"],
                    "knees": metrics["knees"], "ankles": metrics["ankles"],
                    "mask_area": round(metrics["mask_area"], 3), "box_cx": round(box[0], 1),
                    "box_cy": round(box[1], 1), "box_size": round(box[2], 1),
                    "hand": int(bool(gi.get("hand"))), "raw_name": gi.get("name", ""),
                    "raw_score": round(gi.get("score", 0.0), 3), "handed": gi.get("handed", ""),
                    "hand_size": round(gi.get("size", 0.0), 3), "hand_x": round(gi.get("x", 0.0), 3),
                    "hand_y": round(gi.get("y", 0.0), 3), "clipped": int(bool(gi.get("clipped"))),
                    "accepted": accepted or "", "vote_share": round(held, 2), "switched_to": switched,
                    "fps": round(fps, 1)})
            if now - last_snap > 2:  # latest view on disk, so it can be inspected without screen sharing
                cv2.imwrite(os.path.join(HERE, "snapshots", "latest.png"), preview)
                last_snap = now

            if not args.headless:
                cv2.imshow("ledgrid", preview)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5")):
                    override = MODES[k - ord("1")]
                    if override == "hand":
                        hand_s.last_seen = time.monotonic()
                if k == ord("c"):
                    mono = not mono
                if k == ord("f"):
                    framing = not framing
                if k == ord("m"):
                    mirror = not mirror
                if k == ord("g"):
                    tracker.gestures_on = not tracker.gestures_on
                if k == ord("r"):
                    if rec.on:
                        rec.stop()
                    else:
                        record_pending = True
            count += 1
            if args.frames and count >= args.frames:
                break
    finally:
        if args.snapshot and preview is not None:
            cv2.imwrite(args.snapshot, preview)
        rec.stop()
        if leds:
            leds.close()
        if sim_proc:
            time.sleep(0.3)  # let the blank frame land
            sim_proc.terminate()
        tracker.close()
        parts.close()
        cap.release()
        cv2.destroyAllWindows()
    print(f"done: {count} frames, last zone {zone}, mode {mode}, ~{fps:.1f} fps"
          + (f", {leds.frames} sent to LEDs" if leds else ""))


if __name__ == "__main__":
    main()
