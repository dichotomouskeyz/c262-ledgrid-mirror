#!/bin/zsh
# Compile arduino/ledgrid/ledgrid.ino and upload it, without opening the Arduino IDE.
#
#   tools/upload_firmware.sh                 # UNO R4 Minima on the first /dev/cu.usbmodem* port
#   tools/upload_firmware.sh --port /dev/cu.usbmodem1101
#   tools/upload_firmware.sh --fqbn arduino:avr:uno       # a classic Uno instead
#   tools/upload_firmware.sh --compile-only
#
# Uses the arduino-cli bundled inside the Arduino IDE (or one on PATH). Needs the board's core
# and the FastLED library installed once, e.g. through the IDE.
set -e
setopt null_glob  # a port pattern with no match must not abort the search
cd "$(dirname "$0")/.."

FQBN="arduino:renesas_uno:minima"  # the team's board, verified 2026-12-07
PORT=""
COMPILE_ONLY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --fqbn) FQBN="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --compile-only) COMPILE_ONLY=1; shift ;;
    *) echo "unknown option: $1"; exit 2 ;;
  esac
done

CLI="$(command -v arduino-cli || true)"
BUNDLED="/Applications/Arduino IDE.app/Contents/Resources/app/lib/backend/resources/arduino-cli"
[[ -z "$CLI" && -x "$BUNDLED" ]] && CLI="$BUNDLED"
if [[ -z "$CLI" ]]; then
  echo "arduino-cli not found. Install the Arduino IDE or arduino-cli."; exit 1
fi

BUILD="${TMPDIR:-/tmp}/ledgrid-build"
echo "Compiling for $FQBN ..."
"$CLI" compile --fqbn "$FQBN" --build-path "$BUILD" arduino/ledgrid
[[ $COMPILE_ONLY == 1 ]] && exit 0

if [[ -z "$PORT" ]]; then
  ports=(/dev/cu.usbmodem* /dev/cu.usbserial*)
  PORT="${ports[1]:-}"
  [[ -z "$PORT" ]] && { echo "No Arduino port found. Plug the board in, or pass --port."; exit 1; }
fi

# The IDE's Serial Monitor (or a running ledgrid.py) holds the port and makes the upload fail.
HOLDER="$(lsof -t "$PORT" 2>/dev/null | head -1 || true)"
if [[ -n "$HOLDER" ]]; then
  echo "$PORT is in use by: $(ps -o comm= -p "$HOLDER")"
  echo "Close the Arduino IDE's Serial Monitor (or quit ledgrid.py) and run this again."
  exit 1
fi

echo "Uploading to $PORT ..."
"$CLI" upload --fqbn "$FQBN" -p "$PORT" --input-dir "$BUILD" arduino/ledgrid
echo "Done. The panel should flash red, green, blue."
