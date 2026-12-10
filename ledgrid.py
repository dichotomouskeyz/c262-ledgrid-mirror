"""Camera -> MediaPipe tracking -> 15x15 grid -> on-screen LED preview (+ optional serial to Arduino).

Run:
    .venv/bin/python ledgrid.py                      # MacBook camera, preview only
    .venv/bin/python ledgrid.py --camera 1           # another camera (C270, iPhone, ...)
    .venv/bin/python ledgrid.py --port /dev/cu.usbmodem1101   # also drive the Arduino

Distance zones (from shoulder width and which body parts are in view):
    close  seated or near the camera   frames head, shoulders and raised hands   gestures on
    upper  standing a few meters back  frames head to hips                       gestures on
    full   whole body in view          frames the whole figure                   gestures off
Each zone has a default display mode (--zone-modes). A gesture or a 1/2/3 key overrides it until
you change zone. The view is fixed by default (near = big, far = small); with --framing or the f key,
auto-framing zooms the 15x15 grid onto you so you fill the panel at any distance.

Keys in the preview window:
    1 silhouette  2 skeleton  3 motion  4 parts  f auto-framing  g gestures  m mirror  r record  q / Esc quit

Gestures: open palm = parts, victory = skeleton, pointing up = motion.
Mode switching (gestures and the 1-4 keys) is off unless you pass --switching: the main figure
always shows colored body parts.

Ghost loop (ghost.py): each visitor's motion and voice are recorded. The next visitor sees the
previous one replayed as a stick figure behind them and hears their voice, distorted.
--no-ghost turns it all off, --no-voice keeps the motion only.
"""

import argparse
import os
import time
from collections import Counter, deque

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from ghost import EFFECTS, GhostLoop, Voice

N = 15  # grid size

# Camera profiles: which device to open and zone thresholds tuned for its field of view.
# Shoulder width is measured as a share of frame width, so a narrower lens makes you look wider
# at the same distance. The macbook numbers are tuned live; the c270 numbers are scaled from the
# lens difference (about 1.45x) and still need a check once the camera is plugged in.
CAMERA_PROFILES = {
    "macbook": {"match": ["MacBook", "FaceTime", "Built-in"], "close_shoulders": 0.30, "full_shoulders": 0.12},
    "c270": {"match": ["C270", "Logitech", "USB"], "close_shoulders": 0.44, "full_shoulders": 0.18},
}
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")

MODES = ["silhouette", "skeleton", "motion", "parts"]
# Color palettes (RGB, before brightness and gamma). Pick one with --palette.
# "monet" is a muted palette from Monet's Water Lily Pond (bridge painting): soft, dusty, not saturated.
# The LED gamma (2.2) maps these screen colors to the LEDs, so the panel keeps their soft look.
#   #9FBDD7 sky blue   #3E644D deep green   #D4EAC3 pale mint
#   #EED56E soft yellow   #E1B7BE dusty pink   #AA7998 mauve
PALETTES = {
    "monet": {
        "mode": {
            "silhouette": (159, 189, 215),  # #9FBDD7 sky blue, the sky and water
            "skeleton": (212, 234, 195),    # #D4EAC3 pale mint, like the bridge railings
            "motion": (238, 213, 110),      # #EED56E soft yellow, sunlight on the water
        },
        "parts": [
            (225, 183, 190),  # head: #E1B7BE dusty pink, the lily blossoms
            (238, 213, 110),  # hands: #EED56E soft yellow, the warmest color, so gestures stand out
            (212, 234, 195),  # arms: #D4EAC3 pale mint
            (159, 189, 215),  # torso: #9FBDD7 sky blue
            (170, 121, 152),  # legs: #AA7998 mauve
        ],
        # #3E644D deep green is too dark to light a body part well on the LEDs, so it is not used here.
        # The previous visitor's ghost: #3E644D deep green, lifted so the LEDs can show it. It stays
        # dimmer than every body-part color, so it reads as being behind the main figure.
        "ghost": (100, 162, 125),
        "ghost_hand": (150, 235, 185),  # the ghost's hands: the same green, a little brighter
        # Idle pond, shown while nobody is close: rippling water, lilies that bloom and fade, and
        # far-away people as pale shapes.
        "pond": {"water": (159, 189, 215), "deep": (100, 162, 125),
                 "lilies": [(225, 183, 190), (238, 213, 110), (170, 121, 152)], "far": (212, 234, 195)},
        "preview_tint": (215, 189, 159),   # BGR of #9FBDD7, silhouette overlay in the camera view
        "preview_bones": (195, 234, 212),  # BGR of #D4EAC3, skeleton lines in the camera view
    },
    "original": {
        "mode": {
            "silhouette": (255, 190, 110),
            "skeleton": (110, 170, 255),
            "motion": (255, 255, 255),
        },
        "parts": [
            (255, 205, 150),  # head: warm white
            (80, 255, 170),   # hands: green, they carry the gestures so they stand out
            (255, 140, 70),   # arms: orange
            (110, 140, 255),  # torso: blue
            (190, 110, 255),  # legs: violet
        ],
        "ghost": (110, 170, 255),
        "ghost_hand": (190, 225, 255),
        "pond": {"water": (110, 140, 255), "deep": (60, 90, 200),
                 "lilies": [(255, 205, 150), (255, 140, 70), (190, 110, 255)], "far": (200, 220, 255)},
        "preview_tint": (60, 140, 255),
        "preview_bones": (255, 170, 110),
    },
}
PALETTE = PALETTES["monet"]
MODE_COLOR = PALETTE["mode"]
ZONES = ["close", "upper", "full"]
DEFAULT_ZONE_MODES = "close=parts,upper=parts,full=parts"
GESTURE_ZONES = {"close", "upper"}  # the recording showed hands unreadable / false readings in full view
GESTURE_TO_MODE = {"Open_Palm": "parts", "Victory": "skeleton", "Pointing_Up": "motion"}

# Body parts: each LED tile shows one part, so a hand in front of the face stays a hand.
PARTS = ["head", "hand", "arm", "torso", "leg"]
HEAD, HAND, ARM, TORSO, LEG = range(5)
PART_COLOR = np.array(PALETTE["parts"], np.float32)  # RGB, order matches PARTS
PART_WEIGHT = np.array([1.3, 2.0, 1.2, 1.0, 1.0], np.float32)  # a tile partly covered by a hand goes to the hand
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
            running_mode=video, num_poses=3))  # several people may be in view; the biggest is the main figure
        self.gestures = None
        if use_gestures:
            self.gestures = vision.GestureRecognizer.create_from_options(vision.GestureRecognizerOptions(
                base_options=BaseOptions(model_asset_path=os.path.join(MODELS, "gesture_recognizer.task")),
                running_mode=video))
        self.gestures_on = use_gestures
        self.t0 = time.monotonic()
        self.last_ts = -1
        self.main_xy = None     # where the person we follow was last seen (shoulder midpoint, 0..1)
        self.lost_since = None  # when that person stopped being found
        self.switched = False   # True on the frame where we start following somebody else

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
        return self.follow(res.pose_landmarks, time.monotonic())

    def follow(self, poses, now, same_dist=0.2, takeover=1.25, grace=0.6):
        """Pick the main person out of everybody found, and notice when it becomes somebody else.

        We keep following the same person (the pose closest to where they were). Somebody else
        takes over when they are clearly bigger (nearer), or when our person has been gone for
        `grace` seconds. A shorter disappearance is treated as a tracking hiccup, not a new person.
        """
        self.switched = False
        if not poses:
            return None
        centers = [((p[L_SHOULDER].x + p[R_SHOULDER].x) / 2, (p[L_SHOULDER].y + p[R_SHOULDER].y) / 2) for p in poses]
        big = max(range(len(poses)), key=lambda i: pose_size(poses[i]))
        if self.main_xy is None:
            pick = big
        else:
            dist = [float(np.hypot(c[0] - self.main_xy[0], c[1] - self.main_xy[1])) for c in centers]
            same = int(np.argmin(dist))
            if dist[same] <= same_dist:  # our person is still here
                self.lost_since = None
                pick = big if pose_size(poses[big]) > takeover * pose_size(poses[same]) else same
                self.switched = pick != same
            else:  # only other people in view
                if self.lost_since is None:
                    self.lost_since = now
                if now - self.lost_since < grace:
                    return None
                pick, self.switched, self.lost_since = big, True, None
        self.main_xy = centers[pick]
        return poses[pick]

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

def pose_size(landmarks):
    """How big (= how near) a person is: shoulder width as a share of the frame width. A person
    standing side-on has almost no shoulder width, so torso height counts too, scaled to match."""
    def vis(i):
        return (landmarks[i].visibility or 0) > 0.5
    sw = abs(landmarks[L_SHOULDER].x - landmarks[R_SHOULDER].x) if vis(L_SHOULDER) and vis(R_SHOULDER) else 0.0
    sh = [landmarks[i].y for i in (L_SHOULDER, R_SHOULDER) if vis(i)]
    hp = [landmarks[i].y for i in (L_HIP, R_HIP) if vis(i)]
    torso = abs(np.mean(hp) - np.mean(sh)) / 1.67 if sh and hp else 0.0
    return float(max(sw, torso))


def is_near(m, min_size, was_near):
    """True when the tracked person is close enough to be the main figure. People far behind are
    ignored. Once somebody counts as near they may shrink a little before they stop counting, so a
    person standing right at the limit does not flicker."""
    limit = min_size * (0.8 if was_near else 1.0)
    if m["size"] > 0:
        return m["size"] >= limit
    return m["mask_area"] >= (0.10 if was_near else 0.14)  # no skeleton found: only a large silhouette counts


def body_metrics(landmarks, mask):
    """Distance cues that do not depend on camera height: shoulder width and which joints are in view."""
    m = {"person": False, "shoulder_w": 0.0, "size": 0.0, "hips": 0, "knees": 0, "ankles": 0, "mask_area": 0.0,
         "bbox": None}
    if mask is not None:
        person = mask > 0.5
        m["mask_area"] = float(person.mean())
        if m["mask_area"] > 0.01:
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
            m["shoulder_w"] = abs(landmarks[L_SHOULDER].x - landmarks[R_SHOULDER].x)  # share of frame width
        m["size"] = pose_size(landmarks)
        m["hips"] = int(seen(L_HIP) or seen(R_HIP))
        m["knees"] = int(any(seen(i) for i in KNEES))
        m["ankles"] = int(any(seen(i) for i in ANKLES))
        m["person"] = m["person"] or m["shoulder_w"] > 0
    return m


def classify_zone(m, args):
    if not m["person"]:
        return None
    sw = m["shoulder_w"]
    if sw >= args.close_shoulders:
        return "close"
    if sw >= 1.5 * args.full_shoulders and not m["hips"]:  # seated at a desk: hips hidden, shoulders fairly wide
        return "close"
    if sw and (sw < args.full_shoulders or m["ankles"]):
        return "full"
    if sw:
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
            sw = abs(lx - rx)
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

    def __init__(self, W, H, speed):
        self.default = (W / 2, H / 2, float(H))  # centered square, same as no framing
        self.box = self.default
        self.speed = speed

    def update(self, target):
        tgt = target or self.default
        self.box = tuple(b + (t - b) * self.speed for b, t in zip(self.box, tgt))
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


def skeleton_points(landmarks, box, W, H):
    """Visible joints as positions inside the framing box (0..1), so a pose can be stored and redrawn later."""
    if landmarks is None:
        return {}
    cx, cy, bs = box
    x0, y0 = cx - bs / 2, cy - bs / 2
    return {i: (float(np.clip((lm.x * W - x0) / bs, -2, 3)), float(np.clip((lm.y * H - y0) / bs, -2, 3)))
            for i, lm in enumerate(landmarks) if (lm.visibility or 0) > 0.5}


def draw_skeleton(points, size=300):
    """Stick figure from skeleton_points() -> 15x15 brightness."""
    canvas = np.zeros((size, size), np.float32)
    pts = {i: (int(u * size), int(v * size)) for i, (u, v) in points.items()}
    thick = size // N  # about one LED wide after downsampling, at any zoom
    for a, b in POSE_EDGES:
        if a in pts and b in pts and a not in FACE_POINTS and b not in FACE_POINTS:
            cv2.line(canvas, pts[a], pts[b], 1.0, thick, cv2.LINE_AA)
    face = [pts[i] for i in FACE_POINTS if i in pts]
    if face:
        fx, fy = np.mean(face, axis=0).astype(int)
        cv2.circle(canvas, (int(fx), int(fy)), int(thick * 1.3), 1.0, -1, cv2.LINE_AA)
    return np.clip(to_grid(canvas) * 1.8, 0, 1)


def draw_hands(points, size=300):
    """A dot on each hand of a stick figure -> 15x15 brightness, so hands can get their own color."""
    canvas = np.zeros((size, size), np.float32)
    for joints in ((15, 17, 19, 21), (16, 18, 20, 22)):  # wrist and knuckles, one hand each
        pts = [points[i] for i in joints if i in points]
        if pts:
            u, v = np.mean(pts, axis=0)
            cv2.circle(canvas, (int(u * size), int(v * size)), int(size // N * 0.75), 1.0, -1, cv2.LINE_AA)
    return np.clip(to_grid(canvas) * 1.8, 0, 1)


def rebox(points, src, dst):
    """Move stored joint positions from one framing box to another."""
    (sx, sy, ss), (dx, dy, ds) = src, dst
    return {i: ((u * ss + sx - ss / 2 - (dx - ds / 2)) / ds, (v * ss + sy - ss / 2 - (dy - ds / 2)) / ds)
            for i, (u, v) in points.items()}


def map_skeleton(landmarks, box, W, H, size=300):
    return draw_skeleton(skeleton_points(landmarks, box, W, H), size)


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

    def __call__(self, frame_rgb, box, landmarks, ginfo, W, H, ts):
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

        if ginfo and ginfo.get("hand"):  # the hand model is the best evidence of where a hand is
            pts = np.array([self._to_box(l.x, l.y, box, W, H) for l in ginfo["landmarks"]], np.int32)
            hull = np.zeros((self.S, self.S), np.uint8)
            cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
            hull = cv2.dilate(hull, np.ones((3, 3), np.uint8))
            lab[(hull > 0) & (lab >= 0)] = HAND
        self.labels = lab
        return lab

    def close(self):
        self.seg.close()


def map_parts(lab):
    """Part labels -> 15x15 RGB. Each tile takes its dominant part; tiles split between parts dim,
    which draws a dark seam between, say, a hand and the face behind it."""
    cov = np.stack([to_grid((lab == k).astype(np.float32)) for k in range(len(PARTS))], -1)  # share per tile
    total = cov.sum(-1)
    winner = (cov * PART_WEIGHT).argmax(-1)
    share = np.take_along_axis(cov, winner[..., None], -1)[..., 0] / np.maximum(total, 1e-6)
    bright = np.clip((total - 0.15) / 0.6, 0, 1)
    bright = np.where(share < 0.55, bright * 0.45, bright)
    return PART_COLOR[winner] * bright[..., None]


class Pond:
    """What the panel shows while nobody is close enough to be the main figure, so it never sits
    dark: slow ripples of water, a few lilies that bloom and fade at random spots, and anybody
    far away as a pale shape. It is dimmer than a main figure and fades out when one arrives."""

    def __init__(self, strength=0.6, lilies=4):
        self.strength, self.count = strength, lilies
        self.rng = np.random.default_rng()
        self.yy, self.xx = np.mgrid[0:N, 0:N].astype(np.float32)
        self.lilies = []  # (x, y, start time, seconds, color)

    def __call__(self, t, far=None):
        p = PALETTE["pond"]
        xx, yy = self.xx, self.yy
        a = 0.5 + 0.5 * np.sin(xx * 0.55 + t * 0.45 + 1.4 * np.sin(yy * 0.42 + t * 0.21))  # two slow wave
        b = 0.5 + 0.5 * np.sin(yy * 0.60 - t * 0.30 + 1.1 * np.sin(xx * 0.37 - t * 0.17))  # patterns crossing
        tint = b[..., None]
        img = (0.2 + 0.8 * a * b)[..., None] * (tint * np.array(p["water"], np.float32)
                                                + (1 - tint) * np.array(p["deep"], np.float32))
        self.lilies = [l for l in self.lilies if t < l[2] + l[3]]
        while len(self.lilies) < self.count:
            self.lilies.append((self.rng.uniform(0, N - 1), self.rng.uniform(0, N - 1), t + self.rng.uniform(0, 4),
                                self.rng.uniform(4, 9), p["lilies"][int(self.rng.integers(len(p["lilies"])))]))
        for x, y, t0, dur, color in self.lilies:
            if t > t0:
                glow = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 1.6) * np.sin(np.pi * (t - t0) / dur)
                glow = glow[..., None]
                img = img * (1 - 0.8 * glow) + np.array(color, np.float32) * glow
        if far is not None:
            f = far[..., None]
            img = img * (1 - 0.7 * f) + np.array(p["far"], np.float32) * f
        return img * self.strength


# --------------------------------------------------------------------------- preview drawing

def draw_view(frame, mode, mask, landmarks, ginfo, accepted, box, zone, height=480, part_labels=None):
    """Camera view with what the tracker sees, plus the framing box and its 15x15 grid."""
    H, W = frame.shape[:2]
    view = frame.copy()
    lw = max(1, round(W / 480))
    if mode == "silhouette" and mask is not None:
        tint = np.zeros_like(view)
        tint[:] = PALETTE["preview_tint"]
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
                cv2.line(view, (int(la.x * W), int(la.y * H)), (int(lb.x * W), int(lb.y * H)), PALETTE["preview_bones"], 2 * lw)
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

    FIELDS = ["frame", "t", "zone", "zone_raw", "mode", "override", "shoulder_w", "hips", "knees", "ankles",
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
        self.ser = serial.serial_for_url(port, baudrate=baud, timeout=0)
        self.lut = (np.linspace(0, 1, 256) ** gamma * 255).round().astype(np.uint8)
        self.ready = False
        self.sent_at = 0.0
        self.boot = time.monotonic()
        self.frames = 0

    def poll(self):
        data = self.ser.read(self.ser.in_waiting or 1)
        if b"R" in data or b"K" in data:
            self.ready = True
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

    def close(self):
        self.ser.write(self.HEADER + bytes(N * N * 3) + bytes([0]))  # blank the panel
        self.ser.flush()
        self.ser.close()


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
        types = [AVF.AVCaptureDeviceTypeBuiltInWideAngleCamera, AVF.AVCaptureDeviceTypeExternal]
        session = AVF.AVCaptureDeviceDiscoverySession.discoverySessionWithDeviceTypes_mediaType_position_(
            types, AVF.AVMediaTypeVideo, 0)
        # OpenCV numbers cameras sorted by uniqueID, not in discovery order
        devices = sorted(session.devices(), key=lambda d: str(d.uniqueID()))
        return [str(d.localizedName()) for d in devices]
    except Exception:
        return []


def resolve_profile(name):
    """Pick the camera index whose name matches the profile, so iPhone Continuity Camera is skipped."""
    prof = CAMERA_PROFILES[name]
    names = list_cameras()
    for i, cam in enumerate(names):
        if any(m.lower() in cam.lower() for m in prof["match"]):
            return str(i), cam
    raise SystemExit(f"No camera matching profile {name!r}. Cameras found: {names or 'none'}. "
                     "Plug it in, or pass --camera with an index.")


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
    ap.add_argument("--port", help="Arduino serial port, e.g. /dev/cu.usbmodem1101")
    ap.add_argument("--baud", type=int, default=500000)
    ap.add_argument("--brightness", type=float, default=0.6, help="0..1, also limits power draw")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0, help="panel orientation fix")
    ap.add_argument("--flipx", action="store_true", help="panel orientation fix")
    ap.add_argument("--no-serpentine", action="store_true", help="every row starts on the left")
    ap.add_argument("--zone-modes", default=DEFAULT_ZONE_MODES, help="default display mode per zone")
    ap.add_argument("--close-shoulders", type=float, default=None,
                    help="shoulder width (share of frame width) at or above which you are 'close'")
    ap.add_argument("--full-shoulders", type=float, default=None,
                    help="shoulder width below which you are 'full' (also 'full' when ankles are in view)")
    ap.add_argument("--zone-window", type=float, default=0.8, help="seconds a new zone must win before switching")
    ap.add_argument("--framing", action="store_true",
                    help="start with auto-framing on: the view zooms onto the main person (f toggles). Default is a "
                         "fixed view, so near people look big and far people small")
    ap.add_argument("--no-framing", action="store_true", help=argparse.SUPPRESS)  # old flag: fixed view is the default now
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
    ap.add_argument("--switching", action="store_true",
                    help="let gestures and the 1-4 keys change the main figure's mode (default: locked to parts)")
    ap.add_argument("--no-ghost", action="store_true", help="do not record visitors or replay the previous one")
    ap.add_argument("--no-voice", action="store_true", help="ghost motion only, no microphone or speakers")
    ap.add_argument("--ghost-gap", type=float, default=2.0,
                    help="seconds the frame must be empty before the next person counts as a new visitor")
    ap.add_argument("--ghost-max", type=float, default=60.0, help="longest motion kept per visitor, seconds")
    ap.add_argument("--min-size", type=float, default=None,
                    help="people smaller than this are too far away and are ignored (see 'size' in the status bar "
                         "for the live value; default: 0.45 x --full-shoulders)")
    ap.add_argument("--no-idle", action="store_true",
                    help="keep the panel dark while nobody is close (default: an idle pond animation plays)")
    ap.add_argument("--idle-brightness", type=float, default=0.6,
                    help="how bright the idle pond is next to a main figure, 0..1")
    ap.add_argument("--fade", type=float, default=2.0,
                    help="seconds the ghost and its voice take to fade in and out; the main figure takes half")
    ap.add_argument("--voice-effect", choices=list(EFFECTS) + ["random"], default="underwater",
                    help="how the previous visitor's voice is changed; random picks a new one per visitor")
    ap.add_argument("--voice-amount", type=float, default=0.45,
                    help="for the underwater effect: 0 is almost the plain voice, 1 is deep and murky")
    ap.add_argument("--voice-pitch", type=float, default=0.82,
                    help="for the ghost effect: pitch, below 1 is lower and slower")
    ap.add_argument("--voice-echo", type=float, default=0.45, help="for the ghost effect: echo strength, 0..0.8")
    ap.add_argument("--palette", choices=list(PALETTES), default="monet", help="LED color palette")
    args = ap.parse_args()
    global PALETTE, MODE_COLOR, PART_COLOR
    PALETTE = PALETTES[args.palette]
    MODE_COLOR = PALETTE["mode"]
    PART_COLOR = np.array(PALETTE["parts"], np.float32)
    print(f"palette: {args.palette}", flush=True)
    zone_modes = parse_zone_modes(args.zone_modes)
    prof = CAMERA_PROFILES[args.profile]
    if args.close_shoulders is None:
        args.close_shoulders = prof["close_shoulders"]
    if args.full_shoulders is None:
        args.full_shoulders = prof["full_shoulders"]
    if args.min_size is None:
        args.min_size = 1.2 * args.full_shoulders  # only people standing close count
    print(f"main figure: people with size below {args.min_size:.2f} are too far away and ignored", flush=True)
    if args.camera is None:
        args.camera, cam_name = resolve_profile(args.profile)
        print(f"profile {args.profile}: using camera {args.camera} ({cam_name})", flush=True)

    cap = open_source(args.camera)
    tracker = Tracker(use_gestures=not args.no_gestures)
    motion = MotionMapper()
    parts = PartMapper()
    leds = LedSerial(args.port, args.baud) if args.port else None
    zone_steady = Steady(args.zone_window, 0.7)
    pond = None if args.no_idle else Pond(args.idle_brightness)
    ghosts = None
    if not args.no_ghost:
        voice = None
        if not args.no_voice:
            try:
                voice = Voice(args.voice_effect, args.voice_pitch, args.voice_echo, fade=args.fade,
                              amount=args.voice_amount)
                print(f"voice: microphone {voice.mic_name!r}, speakers {voice.speaker_name!r}, "
                      f"effect {args.voice_effect}", flush=True)
            except Exception as e:
                print(f"voice: off, could not open the microphone ({e})", flush=True)
        ghosts = GhostLoop(voice, gap=args.ghost_gap, max_len=args.ghost_max, fade=args.fade)
    framer = None
    framing = args.framing and not args.no_framing

    mirror = True
    zone = prev_zone = None
    override = None
    smooth = np.zeros((N, N, 3), np.float32)
    near = False
    depth, ghost_front, front_mix = None, False, 0.0  # is the ghost nearer to the camera than the main person?
    changed = False  # the main person was replaced by somebody else, not yet told to the ghost loop
    presence, t_frame = 0.0, None  # main figure opacity: eases in when somebody arrives, out when they leave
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
                framer = Framer(W, H, args.frame_speed)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            t_now = time.monotonic()

            # 1. tracking: body mask and pose every frame (they drive zones and framing)
            # the full-frame mask drives zones and framing; silhouette mode also draws it, so it runs every frame there
            if mode == "silhouette" or mask is None or count % args.mask_every == 0:
                mask = tracker.mask(rgb)
            landmarks = tracker.landmarks(rgb)
            metrics = body_metrics(landmarks, mask)
            changed = changed or tracker.switched
            near = is_near(metrics, args.min_size, near)
            if not near:  # only people far behind: same as nobody, so the next visitor can trigger
                landmarks = None
            zone_raw = classify_zone(metrics, args) if near else None
            zone = zone_steady.update(zone_raw, t_now)
            if zone != prev_zone:  # new zone: its default mode returns, gestures start fresh
                override, gesture_name = None, None
                votes.clear()
                prev_zone = zone

            # gestures only where the recording showed they read reliably
            gestures_live = tracker.gestures_on and zone in GESTURE_ZONES
            if not gestures_live:
                ginfo = None
            elif count % args.gesture_every == 0:
                ginfo = tracker.gesture(rgb)
            accepted = (ginfo["name"] if ginfo and ginfo["hand"] and ginfo["name"] in GESTURE_TO_MODE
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
            elif held < args.gesture_votes / 2:
                gesture_name = None
            mode = override or zone_modes.get(zone, mode)
            if not args.switching:  # the main figure always shows colored body parts
                override, mode = None, "parts"

            # 2. framing + visual mapping
            target = target_box(zone, metrics, landmarks, ginfo, W, H, args.margin) if framing else None
            box = framer.update(target)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            motion_level = motion(gray, box)  # always updated so switching to motion has no jump
            if mode != "parts":
                part_labels = None
            if zone is None:
                rgbf = np.zeros((N, N, 3), np.float32)  # nobody there: fade out
            elif mode == "parts":
                if part_labels is None or count % args.parts_every == 0:
                    part_labels = parts(rgb, box, landmarks, ginfo, W, H, tracker._ts())
                rgbf = map_parts(part_labels)
            else:
                if mode == "silhouette":
                    level = map_silhouette(crop(mask, box, 150))
                elif mode == "skeleton":
                    level = map_skeleton(landmarks, box, W, H)
                else:
                    level = motion_level
                rgbf = level[..., None] * np.array(MODE_COLOR[mode], np.float32)
            # Nobody there: keep the last figure and let it fade out, so it does not vanish in a blink.
            if zone is not None or args.fade <= 0:
                smooth = rgbf if mode == "motion" else smooth * 0.4 + rgbf * 0.6  # calm flicker
            dt_frame = t_now - t_frame if t_frame is not None else 0.0
            step = dt_frame / max(args.fade / 2, 1e-3)
            t_frame = t_now
            presence = min(presence + step, 1.0) if zone is not None else max(presence - step, 0.0)
            shown = presence * presence * (3 - 2 * presence)
            main = smooth * shown
            out = main
            if ghosts:  # the previous visitor's stick figure, behind the main figure
                present = zone is not None
                if present and changed:  # somebody else stepped in without a pause: they are the next visitor
                    ghosts.handoff()
                if present or not ghosts.active:
                    changed = False
                # The ghost is stored in the fixed camera view, with how big (= how near) the person was,
                # so it replays in the place and at the size it really had.
                home = framer.default
                here = (skeleton_points(landmarks, home, W, H), metrics["size"]) if present else ({}, 0.0)
                ghost, ghost_alpha = ghosts.update(present, here, t_now)
                if not ghost:
                    depth, ghost_front, front_mix = None, False, 0.0
                else:
                    gpts, gsize = ghost
                    gpts = rebox(gpts, home, box)
                    # Who is nearer the camera? Bigger = nearer. The order only flips when the difference
                    # is clear, and then it cross-fades, so two people at the same distance do not flicker.
                    if present and gsize > 0 and metrics["size"] > 0:
                        ratio = gsize / metrics["size"]
                        depth = ratio if depth is None else depth * 0.8 + ratio * 0.2
                        ghost_front = depth > 1.12 or (ghost_front and depth > 0.9)
                    turn = dt_frame / 0.4
                    front_mix = min(front_mix + turn, 1.0) if ghost_front else max(front_mix - turn, 0.0)
                    glevel, ghands = draw_skeleton(gpts)[..., None], draw_hands(gpts)[..., None]
                    ghost_rgb = (glevel * (1 - ghands) * np.array(PALETTE["ghost"], np.float32)
                                 + ghands * np.array(PALETTE["ghost_hand"], np.float32)) * ghost_alpha
                    cover = np.clip(main.max(-1) / 60.0, 0, 1)[..., None]
                    behind = main + (1 - cover) * ghost_rgb                    # main person hides the ghost
                    gcover = np.clip(np.maximum(glevel, ghands) * 1.5, 0, 1) * ghost_alpha
                    front = main * (1 - gcover) + ghost_rgb                    # ghost hides the main person
                    out = behind * (1 - front_mix) + front * front_mix
            if pond and shown < 1:  # nobody close: the idle pond, with far-away people as pale shapes
                far = np.clip(to_grid(crop(mask, box, 150)) * 2.2, 0, 1) if mask is not None else None
                out = out + pond(t_now, far) * (1 - shown)
            grid = (out * args.brightness).clip(0, 255).astype(np.uint8)

            # 3. serial
            if leds:
                leds.send(led_order(grid, not args.no_serpentine, args.rotate, args.flipx))

            # 4. preview
            now = time.monotonic()
            fps = fps * 0.9 + (1.0 / max(now - t_prev, 1e-6)) * 0.1
            t_prev = now
            view = draw_view(frame, mode, mask, landmarks, ginfo, accepted, box, zone, part_labels=part_labels)
            panel = render_panel(grid, 480)
            if now - fired_at < 0.4:  # flash so a trigger is visible even when the mode is unchanged
                cv2.rectangle(panel, (0, 0), (panel.shape[1] - 1, panel.shape[0] - 1), (90, 220, 90), 8)
            if not args.switching:
                gtxt = "locked"
            elif not tracker.gestures_on:
                gtxt = "off"
            elif not gestures_live:
                gtxt = "not in this zone"
            elif now - fired_at < 1.5:
                gtxt = f"TRIGGERED {fired_text}"
            elif top:
                gtxt = f"{top} {held:.0%} (need {args.gesture_votes:.0%})"
            else:
                gtxt = "ready"
            status = (f"zone {zone or 'nobody'}  |  {mode}{' (override)' if override else ''}  |  "
                      f"gestures: {gtxt}  |  size {metrics['size']:.2f} (min {args.min_size:.2f})  |  "
                      f"framing {'on' if framing else 'off'}  |  {fps:4.1f} fps")
            if ghosts:
                status += f"  |  {ghosts.status()}"
            if leds:
                status += f"  |  serial {leds.frames}"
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
                    "shoulder_w": round(metrics["shoulder_w"], 3), "hips": metrics["hips"],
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
                if args.switching and k in (ord("1"), ord("2"), ord("3"), ord("4")):
                    override = MODES[k - ord("1")]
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
        if ghosts:
            ghosts.close()
        if leds:
            leds.close()
        tracker.close()
        parts.close()
        cap.release()
        cv2.destroyAllWindows()
    print(f"done: {count} frames, last zone {zone}, mode {mode}, ~{fps:.1f} fps"
          + (f", {leds.frames} sent to LEDs" if leds else ""))


if __name__ == "__main__":
    main()
