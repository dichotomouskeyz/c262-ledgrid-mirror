# C262 Ledgrid Mirror

Camera, MediaPipe tracking, 15 x 15 grid, Arduino-driven LED panel (225 WS2812B LEDs).

## Setup

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
./models/download.sh
```

## Run

```bash
./run_preview.command macbook      # built-in camera
./run_preview.command c270         # Logitech C270
./run_preview.command c270 --port auto                   # also drive the Arduino (found on its own)
./run_preview.command c270 --check-hardware              # show the camera and port found, flash red/green/blue
```

Wiring, firmware upload and first hardware test: [HARDWARE.md](HARDWARE.md).

Keys: 1 silhouette, 2 skeleton, 3 motion, 4 parts, 5 hand, 0 zone default, c palette, f framing, g gestures, m mirror, r record, q quit. A mode key holds
until another key changes it; a gesture holds until you change distance zone.

Parts mode shows each part in your own clothing and skin colors (`--palette outfit`, the default). Colors
are sampled from the camera and smoothed over about a second; black or dark clothing shows as dim white
with a brighter outline so it stays visible. `c` cycles to one color (`--palette one`, `--color R,G,B`,
parts told apart by brightness) and to a fixed color per part (`--palette parts`).

## Simulate the panel at physical size

```bash
./run_preview.command macbook --sim                         # preview plus a true-size panel window
./run_preview.command macbook --sim --sim-args "--gap-mm 30 --origin top-right"
```

`sim.py` replaces the Arduino: it decodes the exact serial bytes (strip order, gamma, checksum), applies
the FastLED power cap, and draws each LED at its wired position through a model of the divider walls,
diffuser gap, scatter and bleed, at the physical pitch (default 33.3 mm, 30 LEDs/m). It picks the largest
scale that fits the screen and says how close to view it from; on an external monitor, `--sim-args
"--scale 1"` gives true size. Check the 5 cm ruler bar with a real ruler and nudge with `[` `]` if needed.
Simulator keys: `-` `=` diffuser gap, `w` walls, `s` scale, `q` quit.

- `ledgrid.py`: tracking, distance zones, auto-framing, mapping, serial output
- `arduino/ledgrid/ledgrid.ino`: LED control (FastLED, pin 6, 500000 baud)
- `sim.py`: true-size panel simulator (decodes the serial stream like the Arduino)
- `fake_arduino.py`: test the serial protocol without hardware
- `tools/zone_replay.py`: replay a raw recording through the distance-zone logic
- `tools/noise_replay.py`: replay a raw recording and measure tile flicker, stray patches and framing drift
