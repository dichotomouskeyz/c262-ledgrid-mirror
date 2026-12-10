#!/bin/zsh
# One-click setup + run for the LED mirror. Double-click it in Finder.
# Makes .venv, installs packages, downloads the MediaPipe models, loads arduino/ledgrid onto the
# Arduino if it isn't already running it, then starts ledgrid.py.
# Optional: ./setup_and_run.command macbook   (use the built-in camera instead of the Logitech C270)
cd "$(dirname "$0")"
PROFILE="${1:-c270}"
EXTRA=("${@:2}")

step() { print -P "\n%F{cyan}== $1%f"; }
fail() { print -P "\n%F{red}!! $1%f"; exit 1; }

step "1/4 Python environment"
if [[ ! -x .venv/bin/python ]]; then
  PY=""
  for c in python3.12 python3.13 python3.11 python3.10 python3; do
    if command -v $c >/dev/null 2>&1; then PY=$c; break; fi
  done
  [[ -z $PY ]] && fail "No python3 found. Install Python from python.org, then run this again."
  echo "creating .venv with $PY ($($PY --version 2>&1))"
  $PY -m venv .venv || fail "Could not create .venv"
fi
echo "installing packages (the first time takes a few minutes)..."
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements.txt || fail "pip install failed. Check the internet connection."
if ! .venv/bin/python -c "import cv2, mediapipe, serial" 2>/dev/null; then
  # mediapipe pulls in opencv-contrib-python next to opencv-python; if they clash, keep contrib
  .venv/bin/python -m pip install -q --force-reinstall --no-deps opencv-contrib-python
fi
.venv/bin/python -c "import cv2, mediapipe; print('cv2', cv2.__version__, '| mediapipe', mediapipe.__version__)" \
  || fail "Python packages installed but don't import"

step "2/4 MediaPipe models"
if [[ -f models/selfie_segmenter.tflite && -f models/selfie_multiclass_256x256.tflite \
   && -f models/pose_landmarker_lite.task && -f models/gesture_recognizer.task ]]; then
  echo "already downloaded"
else
  sh models/download.sh || fail "Model download failed. Check the internet connection."
fi

step "3/4 Arduino"
PORTS=(/dev/cu.usbmodem*(N)); PORT=${PORTS[1]}
if [[ -z $PORT ]]; then
  echo "No Arduino found on USB. Running the on-screen preview only."
else
  echo "Arduino on $PORT"
  HAS=$(.venv/bin/python - "$PORT" <<'PROBE'
import serial, sys, time
try:
    p = serial.Serial(sys.argv[1], 500000, timeout=0.2)
except Exception:
    print("busy"); sys.exit()
time.sleep(0.3)
p.reset_input_buffer()
for _ in range(3):  # a blank ledgrid frame; only the ledgrid sketch answers 'K'
    p.write(bytes([0xA5, 0x5A]) + bytes(675) + bytes([0]))
    t = time.time()
    while time.time() - t < 0.6:
        if b"K" in p.read(64):
            print("yes"); sys.exit()
print("no")
PROBE
)
  if [[ $HAS == busy ]]; then
    fail "The Arduino's port is in use. Close the Arduino IDE Serial Monitor and any other LED program, then run this again."
  elif [[ $HAS == yes ]]; then
    echo "The Arduino already runs the ledgrid sketch."
  else
    echo "The Arduino runs a different sketch. Uploading arduino/ledgrid ..."
    CLI=$(command -v arduino-cli)
    [[ -z $CLI ]] && CLI=$(find "/Applications/Arduino IDE.app" -name arduino-cli -type f 2>/dev/null | head -n 1)
    [[ -z $CLI ]] && fail "arduino-cli not found. Open arduino/ledgrid/ledgrid.ino in the Arduino IDE, install the FastLED library, upload it, then run this again."
    "$CLI" core list 2>/dev/null | grep -q renesas_uno || { "$CLI" core update-index && "$CLI" core install arduino:renesas_uno; }
    "$CLI" lib install FastLED || fail "Could not install the FastLED library."
    "$CLI" compile --upload -p "$PORT" --fqbn arduino:renesas_uno:minima arduino/ledgrid \
      || fail "Upload failed. Upload arduino/ledgrid/ledgrid.ino from the Arduino IDE instead (board: Arduino UNO R4 Minima)."
    echo "Uploaded. The panel should flash red, green, blue once."
    sleep 4
    PORTS=(/dev/cu.usbmodem*(N)); PORT=${PORTS[1]}
  fi
fi

step "4/4 Running. Click the window and press q to quit."
ARGS=(--profile "$PROFILE")
[[ -n $PORT ]] && ARGS+=(--port "$PORT")
.venv/bin/python ledgrid.py "${ARGS[@]}" "${EXTRA[@]}"
if [[ $? -ne 0 && $PROFILE == c270 ]]; then
  echo "\nLogitech camera not found or it stopped. Trying the MacBook camera instead..."
  ARGS[2]=macbook
  .venv/bin/python ledgrid.py "${ARGS[@]}" "${EXTRA[@]}"
fi
