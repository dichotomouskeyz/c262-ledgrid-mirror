"""Make one sound file per ghost-voice effect, so you can listen and pick.

    .venv/bin/python voice_demo.py            # uses a computer-spoken test sentence
    .venv/bin/python voice_demo.py --mic 5    # records 5 seconds of YOUR voice first, then uses that

Files go to sound_demos/. Play one with:  afplay sound_demos/chipmunk.wav
"""
import argparse
import os
import subprocess
import wave

import numpy as np

from ghost import EFFECTS, distort, extract_speech

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "sound_demos")
SR = 24000


def save(name, x, sr):
    path = os.path.join(OUT, name + ".wav")
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mic", type=float, default=0, help="record this many seconds from the microphone")
    ap.add_argument("--amount", type=float, default=0.45, help="underwater strength, 0 (clear) to 1 (murky)")
    ap.add_argument("--text", default="Hello! Can you see me? I am dancing in the pond. La la la!")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    sr = SR
    if args.mic:
        import sounddevice as sd
        sr = int(sd.query_devices(kind="input")["default_samplerate"])
        print(f"Recording {args.mic:.0f} seconds... speak now!", flush=True)
        x = sd.rec(int(args.mic * sr), samplerate=sr, channels=1, dtype="float32")
        sd.wait()
        x = extract_speech(x[:, 0], sr)
        if x is None:
            raise SystemExit("Heard nothing. Check the microphone and try again.")
    else:
        tmp = os.path.join(OUT, "_say.wav")
        subprocess.run(["say", "-o", tmp, f"--data-format=LEI16@{SR}", args.text], check=True)
        with wave.open(tmp, "rb") as f:
            x = np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32) / 32768
        os.remove(tmp)
    save("0_original", x / max(np.abs(x).max(), 1e-6) * 0.85, sr)
    for name in EFFECTS:
        y = distort(x, sr, name, amount=args.amount)
        print(f"{name:11s} {len(y) / sr:4.1f} s  ->  {save(name, y, sr)}")


if __name__ == "__main__":
    main()
