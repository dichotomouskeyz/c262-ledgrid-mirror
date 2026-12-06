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
./run_preview.command c270 --port /dev/cu.usbmodemXXXX   # also drive the Arduino
```

Keys: 1 silhouette, 2 skeleton, 3 motion, 4 parts, f framing, g gestures, m mirror, r record, q quit.

- `ledgrid.py`: tracking, distance zones, auto-framing, mapping, serial output
- `arduino/ledgrid/ledgrid.ino`: LED control (FastLED, pin 6, 500000 baud)
- `fake_arduino.py`: test the serial protocol without hardware
