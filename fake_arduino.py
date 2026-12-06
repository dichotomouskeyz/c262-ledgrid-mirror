"""Pretend to be the Arduino so the serial protocol can be tested with no hardware.

    .venv/bin/python fake_arduino.py
    # prints a port like /dev/ttys012; in another terminal:
    .venv/bin/python ledgrid.py --port /dev/ttys012 --baud 115200   # virtual ports reject 500000

It checks every frame the way ledgrid.ino does, replies 'K', and prints frame stats once a second.
"""

import os
import pty
import time
import tty

N_BYTES = 225 * 3
HEADER = bytes([0xA5, 0x5A])


def main(max_seconds=None):
    master, slave = pty.openpty()
    tty.setraw(slave)
    os.set_blocking(master, False)
    print(os.ttyname(slave), flush=True)
    os.write(master, b"R")
    buf = b""
    good = bad = 0
    lit = 0
    t_report = t_start = time.monotonic()
    while max_seconds is None or time.monotonic() - t_start < max_seconds:
        if time.monotonic() - t_report > 1:
            print(f"frames ok {good}  bad {bad}  lit LEDs in last frame {lit}", flush=True)
            t_report = time.monotonic()
        try:
            buf += os.read(master, 4096)
        except OSError:
            time.sleep(0.002)
            continue
        while True:
            i = buf.find(HEADER)
            if i < 0 or len(buf) < i + 2 + N_BYTES + 1:
                break
            payload = buf[i + 2:i + 2 + N_BYTES]
            checksum = buf[i + 2 + N_BYTES]
            buf = buf[i + 3 + N_BYTES:]
            if sum(payload) & 0xFF == checksum:
                good += 1
                lit = sum(1 for k in range(0, N_BYTES, 3) if any(payload[k:k + 3]))
            else:
                bad += 1
            os.write(master, b"K")
    return good, bad


if __name__ == "__main__":
    main()
