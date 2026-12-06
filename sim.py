"""True-size LED panel simulator: stands in for the Arduino and shows the panel as the eye will see it.

It opens a virtual serial port, reads the exact bytes ledgrid.py sends (header, 675 RGB bytes in strip
order after serpentine reorder and gamma, checksum), replies 'K' like the firmware, and renders:
  - each LED at its physical position from the strip order and wiring, so wiring-order bugs show up
  - the FastLED power cap the firmware applies (setMaxPowerInVoltsAndMilliamps)
  - light as it lands on the diffuser: point source at the diffuser gap, divider walls, wall reflection,
    diffuser scatter and bleed between cells, blended in linear light and shown with display gamma
  - at physical size, from the pitch and this screen's real points per mm

Easiest: let ledgrid start it.
    .venv/bin/python ledgrid.py --sim
Or run it yourself and point ledgrid at the port it prints:
    .venv/bin/python sim.py --gap-mm 30
    .venv/bin/python ledgrid.py --port /dev/ttysNNN --baud 115200

Keys in the simulator window:
    [ ]  shrink / grow the screen calibration until the ruler bar measures 5.0 cm (saved)
    - =  diffuser gap down / up       w  divider walls on / off       s  cycle scale       q  quit
"""

import argparse
import json
import os
import pty
import sys
import time
import tty

import cv2
import numpy as np

N = 15
N_BYTES = N * N * 3
HEADER = bytes([0xA5, 0x5A])
HERE = os.path.dirname(os.path.abspath(__file__))
CAL_FILE = os.path.join(HERE, "sim_calibration.json")
SCALES = [1.0, 1 / 2, 1 / 3, 1 / 4]
SCALE_NAMES = {1.0: "true size", 1 / 2: "1/2 scale", 1 / 3: "1/3 scale", 1 / 4: "1/4 scale"}


# --------------------------------------------------------------------------- screen

def screen_points_per_mm():
    """Points per mm of the main display (OpenCV draws one image pixel per point on macOS)."""
    try:
        if os.path.exists(CAL_FILE):
            return float(json.load(open(CAL_FILE))["points_per_mm"]), "saved calibration"
    except Exception:
        pass
    try:
        import Quartz
        d = Quartz.CGMainDisplayID()
        mm = Quartz.CGDisplayScreenSize(d)
        b = Quartz.CGDisplayBounds(d)
        if mm.width > 0:
            return b.size.width / mm.width, "reported by the display"
    except Exception:
        pass
    return 4.0, "guess (calibrate with [ and ])"


def screen_height_points():
    try:
        import Quartz
        return Quartz.CGDisplayBounds(Quartz.CGMainDisplayID()).size.height
    except Exception:
        return 900.0


# --------------------------------------------------------------------------- decoding

def strip_to_grid(strip, wiring, origin):
    """Strip-order RGB (225x3) -> where each LED physically sits (15x15x3), per the wiring."""
    g = strip.reshape(N, N, 3).copy()
    if wiring == "serpentine":
        g[1::2] = g[1::2, ::-1]  # odd rows run back the other way
    if origin.endswith("right"):
        g = g[:, ::-1]
    if origin.startswith("bottom"):
        g = g[::-1]
    return g


def fastled_power_scale(strip, max_ma, volts=5.0):
    """FastLED's power model: 16/11/15 mA per R/G/B channel at full, 1 mA idle per LED."""
    s = strip.astype(np.float32)
    mw = (s[:, 0] * 16 + s[:, 1] * 11 + s[:, 2] * 15).sum() * volts / 256 + len(s) * 1 * volts
    limit = max_ma * volts
    return min(1.0, limit / mw) if mw > 0 else 1.0, mw / volts


# --------------------------------------------------------------------------- optics

class Panel:
    """Renders 15x15 linear LED values as light on the diffuser, at a given pixels-per-mm."""

    def __init__(self, pitch_mm, ppm, gap_mm, wall_mm, scatter_mm, bleed, reflect, walls=True):
        self.pitch_mm, self.ppm = pitch_mm, ppm
        self.gap_mm, self.wall_mm, self.scatter_mm = gap_mm, wall_mm, scatter_mm
        self.bleed, self.reflect, self.walls = bleed, reflect, walls
        self.build()

    INTERNAL = 16  # light is computed at 16 px per LED cell (0.5 mm at 33 mm pitch), then scaled for display

    def build(self):
        c = self.INTERNAL
        k = c / self.pitch_mm  # internal px per mm
        self.k = k
        self.display = max(N * 6, int(round(N * self.pitch_mm * self.ppm)))  # on-screen size in points
        yy, xx = (np.mgrid[0:c, 0:c] + 0.5 - c / 2) / k  # mm from the LED, which sits mid-cell
        r2 = xx ** 2 + yy ** 2
        g2 = self.gap_mm ** 2
        e = (g2 / (g2 + r2)) ** 2  # irradiance from a Lambertian emitter on a plane at the gap distance
        e = e / e.max()
        if self.walls:
            e = (1 - self.reflect) * e + self.reflect * e.mean()  # white walls bounce light back into the cell
            w = max(1, int(round(self.wall_mm * k / 2)))  # half a wall on each side of the cell
            e[:w], e[-w:], e[:, :w], e[:, -w:] = 0, 0, 0, 0
        self.pattern = np.tile(e.astype(np.float32), (N, N))

    def render(self, lin):
        """lin: 15x15x3 linear light 0..1 -> BGR uint8 image at physical size."""
        c, k = self.INTERNAL, self.k
        img = np.repeat(np.repeat(lin, c, 0), c, 1) * self.pattern[..., None]
        if not self.walls:  # nothing stops the spread: light reaches well into neighbouring cells
            img = cv2.GaussianBlur(img, (0, 0), self.pitch_mm * k * 0.45)
        if self.scatter_mm > 0:
            img = cv2.GaussianBlur(img, (0, 0), self.scatter_mm * k)
        if self.bleed > 0:
            img = img * (1 - self.bleed) + self.bleed * cv2.GaussianBlur(img, (0, 0), self.pitch_mm * k * 0.6)
        srgb = np.clip(img, 0, 1) ** (1 / 2.2)  # light is linear; the screen expects gamma-encoded values
        out = cv2.resize(srgb, (self.display, self.display), interpolation=cv2.INTER_LINEAR)
        return (out[..., ::-1] * 255).astype(np.uint8)


# --------------------------------------------------------------------------- main

def compose(panel, lin, scale, ppm, ppm_src, args, rate, good, bad, last_ma, power_scale):
    """Panel render plus the info lines and a true-size 5 cm ruler for checking screen calibration."""
    img = panel.render(lin)
    size_cm = N * panel.pitch_mm * scale / 10
    info = [f"{SCALE_NAMES.get(scale, f'{scale:.2f}x')}: panel drawn {size_cm:.1f} cm wide"
            + ("" if scale == 1 else f", so view from {scale:.2g} of the planned distance"),
            f"pitch {panel.pitch_mm:.1f} mm  gap {panel.gap_mm:.0f} mm  walls {'on' if panel.walls else 'off'}"
            f"  scatter {panel.scatter_mm:.1f} mm  bleed {panel.bleed:.0%}",
            f"{rate:4.1f} frames/s  ok {good}  bad {bad}  draw {last_ma / 1000:.2f} A"
            + (f"  POWER CAPPED to {power_scale:.0%}" if power_scale < 1 else ""),
            f"screen {ppm:.2f} pt/mm ({ppm_src})"]
    ruler = int(round(50 * ppm))  # 5 cm at true size, whatever the panel scale
    width = max(img.shape[1], ruler + 280)
    bar = np.zeros((26 * len(info) + 44, width, 3), np.uint8)
    for k, line in enumerate(info):
        cv2.putText(bar, line, (10, 20 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 210, 210), 1, cv2.LINE_AA)
    y = 26 * len(info) + 16
    cv2.rectangle(bar, (10, y), (10 + ruler, y + 8), (255, 255, 255), -1)
    cv2.putText(bar, "this bar should measure 5.0 cm", (16 + ruler, y + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (160, 160, 160), 1, cv2.LINE_AA)
    canvas = np.zeros((img.shape[0] + bar.shape[0], width, 3), np.uint8)
    canvas[:img.shape[0], :img.shape[1]] = img
    canvas[img.shape[0]:] = bar
    return canvas


def pick_scale(panel_mm, ppm, wanted):
    if wanted:
        return wanted
    room = screen_height_points() - 150  # menu bar, title bar, info text
    for s in SCALES:
        if panel_mm * s * ppm <= room:
            return s
    return SCALES[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pitch-mm", type=float, default=33.3, help="LED spacing (30 LEDs/m strip = 33.3)")
    ap.add_argument("--gap-mm", type=float, default=25.0, help="LED to diffuser distance")
    ap.add_argument("--wall-mm", type=float, default=2.0, help="divider wall thickness")
    ap.add_argument("--scatter-mm", type=float, default=2.0, help="diffuser blur (frosted acrylic ~1-3 mm)")
    ap.add_argument("--bleed", type=float, default=0.05, help="share of light leaking into neighbour cells")
    ap.add_argument("--reflect", type=float, default=0.4, help="how much light the walls bounce back (0..1)")
    ap.add_argument("--no-walls", action="store_true")
    ap.add_argument("--max-ma", type=float, default=4000, help="MAX_MA in ledgrid.ino")
    ap.add_argument("--wiring", choices=["serpentine", "rows"], default="serpentine")
    ap.add_argument("--origin", choices=["top-left", "top-right", "bottom-left", "bottom-right"], default="top-left",
                    help="where LED 0 physically sits")
    ap.add_argument("--scale", type=float, choices=SCALES, help="force a scale (default: largest that fits)")
    ap.add_argument("--min-frame-ms", type=float, default=20.0,
                    help="slowest real frame time: 678 bytes at 500k baud + FastLED.show() for 225 LEDs")
    ap.add_argument("--headless", action="store_true", help="no window (for testing)")
    ap.add_argument("--snapshot", help="write the latest render here")
    ap.add_argument("--seconds", type=float, default=0, help="exit after this long (0 = until q)")
    args = ap.parse_args()

    ppm, ppm_src = screen_points_per_mm()
    panel_mm = N * args.pitch_mm
    scale = pick_scale(panel_mm, ppm, args.scale)
    panel = Panel(args.pitch_mm, ppm * scale, args.gap_mm, args.wall_mm, args.scatter_mm, args.bleed,
                  args.reflect, walls=not args.no_walls)

    master, slave = pty.openpty()
    tty.setraw(slave)
    os.set_blocking(master, False)
    print(os.ttyname(slave), flush=True)  # ledgrid --sim reads this line
    os.write(master, b"R")

    buf = b""
    good = bad = 0
    lin = np.zeros((N, N, 3), np.float32)
    power_scale, last_ma = 1.0, 0.0
    t_start = t_ack = time.monotonic()
    ack_pending = False
    rate, t_prev = 0.0, time.monotonic()
    win = "LED panel simulator"
    dirty, canvas = True, None
    while True:
        now = time.monotonic()
        if args.seconds and now - t_start > args.seconds:
            break
        if good + bad == 0 and now - t_ack > 0.5:  # opening the port flushes our 'R'; repeat it until frames come
            os.write(master, b"R")
            t_ack = now
        try:
            buf += os.read(master, 4096)
        except (BlockingIOError, OSError):
            pass
        frame = None
        while True:
            i = buf.find(HEADER)
            if i < 0 or len(buf) < i + 2 + N_BYTES + 1:
                buf = buf[i:] if i >= 0 else buf[-1:]
                break
            payload = buf[i + 2:i + 2 + N_BYTES]
            checksum = buf[i + 2 + N_BYTES]
            buf = buf[i + 3 + N_BYTES:]
            if sum(payload) & 0xFF == checksum:
                frame = np.frombuffer(payload, np.uint8).reshape(-1, 3)
                good += 1
            else:
                bad += 1
            ack_pending = True
        if frame is not None:
            power_scale, last_ma = fastled_power_scale(frame, args.max_ma)
            grid = strip_to_grid(frame, args.wiring, args.origin)
            lin = grid.astype(np.float32) / 255 * power_scale  # PWM duty = light, linear
            rate = rate * 0.9 + 0.1 / max(now - t_prev, 1e-3)
            t_prev = now
            dirty = True
        if ack_pending and (now - t_ack) * 1000 >= args.min_frame_ms:  # pace like the real firmware
            os.write(master, b"K")
            ack_pending, t_ack = False, now

        if dirty:
            dirty = False
            canvas = compose(panel, lin, scale, ppm, ppm_src, args, rate, good, bad, last_ma, power_scale)
            if args.snapshot and good:
                cv2.imwrite(args.snapshot, canvas)
            if not args.headless:
                cv2.imshow(win, canvas)
        if args.headless:
            time.sleep(0.003)
            continue
        k = cv2.waitKey(5) & 0xFF
        if k == 255:
            continue
        if k in (ord("q"), 27):
            break
        if k in (ord("["), ord("]")):  # screen calibration, saved for next time
            ppm *= 0.98 if k == ord("[") else 1.02
            ppm_src = "saved calibration"
            json.dump({"points_per_mm": ppm}, open(CAL_FILE, "w"))
        elif k in (ord("-"), ord("=")):
            panel.gap_mm = max(2.0, panel.gap_mm + (-2 if k == ord("-") else 2))
        elif k == ord("w"):
            panel.walls = not panel.walls
        elif k == ord("s"):
            scale = SCALES[(SCALES.index(scale) + 1) % len(SCALES)] if scale in SCALES else SCALES[0]
        else:
            continue
        panel.ppm = ppm * scale
        panel.build()
        dirty = True
    print(f"sim: {good} frames ok, {bad} bad", flush=True)


if __name__ == "__main__":
    main()
