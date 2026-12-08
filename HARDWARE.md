# Hardware setup: C270 camera and Arduino LED panel

## Parts

- Logitech C270 webcam (USB)
- Arduino (Uno or similar 5 V board) with its USB cable
- WS2812B strip, GRB order, 30 LEDs/m, so 3.33 cm between LEDs. A 15 x 15 panel is about 50 cm square.
  It takes 225 LEDs; 120 are on hand, so 105 more are needed.
- 5 V power supply. About 10 A for all 225 LEDs; a smaller one is fine for a single row.
- 330 ohm resistor, 1000 uF capacitor (6.3 V or higher), wire for power injection

## 1. Firmware

1. Install the Arduino IDE, then the FastLED library (Tools > Manage Libraries > search "FastLED").
2. Open `arduino/ledgrid/ledgrid.ino`.
3. Tools > Board: pick your board (e.g. Arduino Uno). Tools > Port: pick the one that appears when you plug it in.
4. Upload.
5. Close the Serial Monitor if you opened it. It holds the port, and `ledgrid.py` cannot connect while it is open.

The team's own test sketch used Adafruit_NeoPixel. That is fine for checking a strip lights up, but it does not
understand the frames `ledgrid.py` sends. This repo uses FastLED, so upload `ledgrid.ino` before running the pipeline.

## 2. Wiring (power off while wiring)

```
Arduino pin 6 ──[330 Ω]──> strip Din   (the end where the arrows on the strip start)
Arduino GND ─────────────> strip GND ──> supply −     (all three grounds tied together)
supply +5 V ─────────────> strip +5 V
1000 µF capacitor across supply + and − at the strip (stripe/short leg to −)
```

- Never power the LEDs from the Arduino's 5V pin. One row of 15 at full white draws about 0.9 A, more than
  the board or USB can give.
- For the full 225 LEDs, inject 5 V and GND at several points (for example every few rows), not only at the
  start, or the far end turns dim and orange.
- The firmware caps total current at 4 A (`MAX_MA` in `ledgrid.ino`). Keep it below your supply's rating.
- Zigzag (serpentine) layout: each row's DO goes to the next row's Din, so rows alternate direction. This is
  what `ledgrid.py` expects. If every row starts on the same side instead, run with `--no-serpentine`.

## 3. Check everything is found

Plug in the C270 and the Arduino, then:

```bash
./run_preview.command c270 --check-hardware
```

It prints the camera it picked with its resolution and brightness, the Arduino port, and then flashes the panel
red, green and blue at low brightness, saying whether the board answered each frame. Example:

```
camera
  c270: index 0 C270 HD WEBCAM, 1280x720, mean brightness 118
arduino
  /dev/cu.usbmodem1101: firmware said ready
  red   frame shown (board replied)
  green frame shown (board replied)
  blue  frame shown (board replied)
all good
```

- **Camera.** The `c270` profile finds the camera on its own. It matches the name in OpenCV's numbering, then
  opens it and checks for the C270's 1280x720. On this MacBook OpenCV numbers the cameras C270 = 0,
  MacBook = 1, iPhone = 2, which is not the order macOS lists them in. If detection ever picks the wrong
  one, pass `--camera 0` (or the right index) by hand. "Nearly black" means the lens cover is on or the room
  is too dark.
- **Arduino.** Ports are found by looking for `/dev/cu.usbmodem*` and `/dev/cu.usbserial*`. To list them yourself:
  `ls /dev/cu.usbmodem* /dev/cu.usbserial*`. If several show up, pass `--port` with the one you want.
- On power-up, before the computer connects, the firmware flashes red, green, blue once by itself. If you do
  not see that, check power and the Din wire before anything in software.

## 4. Run

```bash
./run_preview.command c270 --port auto --brightness 0.2
```

`--port auto` finds the Arduino, and keeps looking if you plug it in after starting. The status bar shows
`arduino: connected usbmodem1101, N frames` with N climbing. It shows `waiting for board` just after
connecting, `no reply from ...` if the board stops answering, and `not found` if nothing is plugged in.
`--brightness` is the share of full LED output, applied after gamma so colors keep their hue (default 0.3).
At 0.2 each LED reaches at most 20% of full, so the whole panel at white draws at most about 2.7 A;
the firmware also caps it at 4 A. Raise it once the power supply is confirmed.

If the image is rotated or mirrored on the panel, fix it with `--rotate 90|180|270` or `--flipx`, not in the
firmware.

## Testing with one row first

A single row of 15 is a good first hardware test. The firmware always receives 225 LEDs of data, and the
data for LEDs that are not connected goes nowhere. Two things to know:

- In the live preview, row 1 is the top row of the grid, which is usually above your head and dark. Use
  `--check-hardware` to see the row light up, or wave a hand above your head.
- With one row, the power supply only needs to handle about 1 A.

No hardware at all? `./run_preview.command macbook --sim` drives a true-size on-screen panel through the same
serial bytes (see README).
