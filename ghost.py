"""The ghost loop: every visitor is recorded, and replayed to the next visitor.

While somebody stands in front of the camera, their motion (skeleton poses) and their voice are
recorded. When they leave and the next person steps up, the previous person's motion replays behind
the new main figure as a stick-figure "ghost", and their voice plays back distorted. Then the new
person becomes the ghost for whoever comes after them, and so on.

Everything stays in memory: nothing is written to disk, and it is gone when the program quits.
"""
import bisect
import time

import numpy as np


# --------------------------------------------------------------------------- voice

def extract_speech(x, sr, max_seconds=20.0):
    """Keep only the parts of a recording where somebody speaks. Returns None if nobody spoke."""
    hop = int(sr * 0.02)
    n = len(x) // hop
    if n < 10:
        return None
    rms = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1))
    noise = np.percentile(rms, 20)
    voiced = rms > max(0.008, noise * 3.0)
    if voiced.sum() * 0.02 < 0.3:  # less than 0.3 s of sound: treat as silence
        return None
    pad = int(0.25 / 0.02)  # keep a quarter second around each word so it is not chopped
    keep = np.convolve(voiced.astype(np.float32), np.ones(2 * pad + 1), "same") > 0
    out = x[:n * hop].reshape(n, hop)[keep].ravel()
    return out[-int(max_seconds * sr):]


def _norm(x, peak=0.85):
    return (x / max(np.abs(x).max(), 1e-6) * peak).astype(np.float32)


def _fade(x, sr, seconds=0.03):
    n = min(int(seconds * sr), len(x) // 2)
    x = x.copy()
    x[:n] *= np.linspace(0, 1, n)
    x[-n:] *= np.linspace(1, 0, n)
    return x


def _speed(x, factor):
    """Play faster (factor > 1: shorter and higher) or slower (factor < 1: longer and lower)."""
    m = max(int(len(x) / factor), 2)
    return np.interp(np.linspace(0, len(x) - 1, m), np.arange(len(x)), x).astype(np.float32)


def _stretch(x, sr, rate):
    """Change the length without changing the pitch (rate > 1: shorter). Overlapping 40 ms grains,
    each slid a few ms to line up with the one before it, so the voice stays smooth."""
    win, search = int(sr * 0.04), int(sr * 0.01)
    hop = win // 2
    w = np.hanning(win).astype(np.float32)
    n_out = int(len(x) / rate)
    y = np.zeros(n_out + win, np.float32)
    xp = np.pad(x, (search, 3 * win + 2 * search))
    target, pos = None, 0
    while pos + win <= len(y):
        lo = int(pos * rate)
        if lo + win + 2 * search > len(xp) - win:
            break
        best = lo + search
        if target is not None:
            best = lo + int(np.argmax(np.correlate(xp[lo:lo + win + 2 * search], target, "valid")))
        y[pos:pos + win] += xp[best:best + win] * w
        target = xp[best + hop:best + hop + win]  # what would naturally come next
        pos += hop
    return y[:n_out]


def _pitch(x, sr, semitones):
    """Raise or lower the voice and keep its length."""
    f = 2.0 ** (semitones / 12.0)
    return _speed(_stretch(x, sr, 1.0 / f), f)


def _echo(x, sr, delay=0.19, strength=0.45, taps=5):
    d = max(int(delay * sr), 1)
    y = np.zeros(len(x) + d * taps, np.float32)
    for k in range(taps + 1):
        y[k * d:k * d + len(x)] += x * (strength ** k)
    return y


def _lowpass(x, sr, cutoff):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / sr)
    return np.fft.irfft(X / (1.0 + (f / cutoff) ** 4), len(x)).astype(np.float32)


def _wobble(x, sr, hz, depth_ms):
    """Pitch wavers up and down, like a warped record."""
    n = np.arange(len(x))
    return np.interp(n + depth_ms / 1000 * sr * np.sin(2 * np.pi * hz * n / sr), n, x).astype(np.float32)


def fx_ghost(x, sr, pitch=0.82, echo=0.45):
    """Lower and slower, with a trailing echo and a little grit."""
    return np.tanh(_echo(_speed(x, pitch), sr, 0.19, echo) * 1.6)


def fx_chipmunk(x, sr):
    """High, quick and squeaky."""
    return _speed(_pitch(x, sr, 8), 1.12)


def fx_giant(x, sr):
    """Very deep at normal speed, with a short room boom."""
    return _echo(_pitch(x, sr, -8), sr, 0.09, 0.35, 3)


def fx_robot(x, sr):
    """Buzzy and metallic, on one droning note."""
    t = np.arange(len(x)) / sr
    buzz = x * np.sign(np.sin(2 * np.pi * 55 * t))
    return _echo(0.6 * buzz + 0.4 * x, sr, 1 / 110, 0.72, 14)


def fx_underwater(x, sr, amount=0.45):
    """Muffled and wavering, with bubbles rising through it: the voice from inside the pond.
    amount 0..1: 0 is almost the plain voice, 1 is deep under water and hard to understand."""
    a = float(np.clip(amount, 0, 1))
    v = _pitch(x, sr, -2 * a) if a > 0.05 else x
    wet = _lowpass(v, sr, 3500 * (750 / 3500) ** a)  # muffling: 3500 Hz (clear) down to 750 Hz (murky)
    wet = wet + v[:len(wet)] * 0.5 * (1 - a)         # some of the plain voice keeps the words readable
    y = _norm(_wobble(wet, sr, 5.0, 2.2 * a))
    rng = np.random.default_rng()
    for _ in range(int(len(y) / sr * 1.5)):  # bubbles: a few quiet rising blips
        n = int(sr * rng.uniform(0.04, 0.11))
        at = int(rng.integers(0, max(len(y) - n, 1)))
        f0 = rng.uniform(350, 900)
        tt = np.arange(n) / sr
        blip = np.sin(2 * np.pi * (f0 * tt + f0 * 4 * tt ** 2)) * np.hanning(n) * rng.uniform(0.03, 0.09)
        y[at:at + n] += blip[:len(y) - at]
    return _echo(y, sr, 0.13, 0.1 + 0.2 * a, 3)


def fx_reverse(x, sr):
    """The voice played backwards, with an echo."""
    return _echo(_fade(x[::-1], sr), sr, 0.22, 0.4, 4)


def fx_choir(x, sr):
    """The voice sings a chord with itself."""
    parts = [(0, 1.0, 0.0), (4, 0.7, 0.03), (7, 0.7, 0.06), (-12, 0.6, 0.02)]  # semitones, volume, delay
    y = np.zeros(len(x) + int(0.1 * sr), np.float32)
    for st, vol, delay in parts:
        v = x if st == 0 else _pitch(x, sr, st)
        d = int(delay * sr)
        y[d:d + len(v)] += v[:len(y) - d] * vol
    return _echo(y, sr, 0.25, 0.3, 3)


def fx_stutter(x, sr):
    """Chopped into beats that repeat and flip, like a DJ scratching the voice."""
    rng = np.random.default_rng()
    n = int(0.16 * sr)
    out = []
    for i in range(0, len(x) - n, n):
        piece = _fade(x[i:i + n], sr, 0.008)
        r = rng.random()
        if r < 0.30:
            out += [piece[:n // 2]] * int(rng.integers(2, 5)) + [piece]  # st-st-stutter
        elif r < 0.42:
            out += [piece, piece[::-1]]  # flip it back
        else:
            out.append(piece)
    return _pitch(np.concatenate(out), sr, 2) if out else x


EFFECTS = {"ghost": fx_ghost, "chipmunk": fx_chipmunk, "giant": fx_giant, "robot": fx_robot,
           "underwater": fx_underwater, "reverse": fx_reverse, "choir": fx_choir, "stutter": fx_stutter}


def distort(x, sr, effect="ghost", pitch=0.82, echo=0.45, fade=2.0, amount=0.45):
    """Turn a visitor's voice into the ghost voice. effect is a name from EFFECTS, or "random"
    (a different effect for every visitor)."""
    if effect == "random":
        effect = str(np.random.default_rng().choice(list(EFFECTS)))
    x = _norm(x, 1.0)
    if effect == "ghost":
        y = fx_ghost(x, sr, pitch, echo)
    elif effect == "underwater":
        y = fx_underwater(x, sr, amount)
    else:
        y = EFFECTS[effect](x, sr)
    y = _norm(np.asarray(y, np.float32))
    return _fade(y, sr, min(fade, len(y) / sr / 3))  # swell in and die away, never more than a third each


class Voice:
    """Microphone in, speakers out. The microphone is muted while the ghost voice plays, so each
    recording holds the current visitor and not the ghost before them."""

    def __init__(self, effect="underwater", pitch=0.82, echo=0.45, delay=1.0, fade=2.0, amount=0.45):
        self.amount = amount
        import sounddevice as sd
        self.sd = sd
        self.effect, self.pitch, self.echo, self.delay, self.fade = effect, pitch, echo, delay, fade
        self.sr = int(sd.query_devices(kind="input")["default_samplerate"])
        self.out_sr = int(sd.query_devices(kind="output")["default_samplerate"])
        self.mic_name = sd.query_devices(kind="input")["name"]
        self.speaker_name = sd.query_devices(kind="output")["name"]
        self.chunks, self.recording = [], False
        self.mute_until = 0.0
        self.play_at, self.clip = None, None
        self.warned = False
        self.play_buf, self.play_pos = None, 0     # what the speakers are playing now
        self.fade_len, self.fade_left = 1, None    # set while the sound is fading out early
        self.stream = sd.InputStream(samplerate=self.sr, channels=1, dtype="float32", callback=self._on_audio)
        self.stream.start()
        self.out = sd.OutputStream(samplerate=self.out_sr, channels=1, dtype="float32", callback=self._on_play)
        self.out.start()

    def _on_audio(self, indata, frames, time_info, status):
        if self.recording and time.monotonic() > self.mute_until:
            self.chunks.append(indata[:, 0].copy())

    def _on_play(self, outdata, frames, time_info, status):
        buf = self.play_buf
        outdata.fill(0)
        if buf is None:
            return
        chunk = buf[self.play_pos:self.play_pos + frames]
        n = len(chunk)
        if self.fade_left is not None:  # the visitor left mid-sentence: turn the volume down smoothly
            chunk = chunk * np.clip((self.fade_left - np.arange(n)) / self.fade_len, 0, 1)
            self.fade_left -= n
        outdata[:n, 0] = chunk
        self.play_pos += n
        if n < frames or (self.fade_left is not None and self.fade_left <= 0):
            self.play_buf, self.fade_left = None, None

    def begin(self, clip, now):
        """A visitor arrived: start recording them, and queue the previous visitor's voice."""
        self.chunks, self.recording = [], True
        self.clip = clip
        self.play_at = now + self.delay if clip is not None else None

    def tick(self, now):
        if self.play_at is not None and now >= self.play_at:
            self.mute_until = now + len(self.clip) / self.sr + 0.5
            # speakers often run at a different rate than the microphone, so convert first
            self.play_pos, self.fade_left = 0, None
            self.play_buf = _speed(self.clip, self.sr / self.out_sr)
            self.play_at = None

    def end(self):
        """The visitor left: stop, and return their distorted voice (None if they said nothing)."""
        self.recording, self.play_at = False, None
        if self.play_buf is not None and self.fade_left is None:  # still talking: fade it out
            self.fade_len = self.fade_left = max(int(self.fade * self.out_sr), 1)
            self.mute_until = time.monotonic() + self.fade + 0.3  # keep the tail out of the next recording
        chunks, self.chunks = self.chunks, []
        if not chunks:
            return None
        raw = np.concatenate(chunks)
        if not raw.any() and not self.warned:
            self.warned = True
            print("voice: the microphone only gave silence. Allow microphone access for this app in "
                  "System Settings > Privacy & Security > Microphone.", flush=True)
        speech = extract_speech(raw, self.sr)
        return None if speech is None else distort(speech, self.sr, self.effect, self.pitch, self.echo, self.fade, self.amount)

    def close(self):
        try:
            self.stream.stop()
            self.stream.close()
            self.out.stop()
            self.out.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- the loop

class GhostLoop:
    """Decides when one visitor ends and the next begins, records each one, replays the last one.

    The camera cannot tell people apart, so a "new visitor" is anybody who appears after the frame
    has been empty for `gap` seconds.
    """

    def __init__(self, voice=None, gap=2.0, min_len=3.0, max_len=60.0, fade=2.0):
        self.voice = voice
        self.gap, self.min_len, self.max_len, self.fade = gap, min_len, max_len, fade
        self.active = False
        self.visitor = 0
        self.saved = None    # the last finished visit: becomes the ghost for the next visitor
        self.playing = None  # the ghost shown to the current visitor
        self.rec = []        # (seconds since arrival, pose) of the current visitor
        self.t0 = self.last_seen = 0.0
        self.level, self.t_last = 0.0, None  # ghost opacity, eased toward 1 (visitor here) or 0 (gone)

    def update(self, present, pose, now):
        """Call once per frame. `pose` is whatever describes the current visitor right now; it is
        stored as it is and handed back later. Returns (ghost pose or None, ghost opacity 0..1)."""
        if present:
            if not self.active:
                self._begin(now)
            self.last_seen = now
            self.rec.append((now - self.t0, pose))
            while self.rec[-1][0] - self.rec[0][0] > self.max_len:  # keep only the last max_len seconds
                self.rec.pop(0)
        elif self.active and now - self.last_seen > self.gap:
            self._end()
        if self.voice:
            self.voice.tick(now)
        dt = 0.0 if self.t_last is None else now - self.t_last
        self.t_last = now
        if not (self.active and self.playing):
            self.level = 0.0
            return None, 0.0
        # opacity moves a little each frame, never jumps: up over `fade` seconds while the visitor is
        # here, down fast enough to reach zero before the visit is closed
        up, down = max(self.fade, 1e-3), max(min(self.fade, self.gap * 0.8), 1e-3)
        self.level = min(self.level + dt / up, 1.0) if present else max(self.level - dt / down, 0.0)
        g = self.playing
        t = (now - self.t0) % g["dur"]  # loops if the visitor stays longer than the recording
        i = min(bisect.bisect_left(g["times"], t), len(g["poses"]) - 1)
        edge = max(min(self.fade / 2, g["dur"] / 4), 1e-3)  # dip to dark where the loop jumps back to its start
        a = self.level * min(t / edge, (g["dur"] - t) / edge, 1.0)
        return g["poses"][i], a * a * (3 - 2 * a)  # ease in and out

    def _begin(self, now):
        self.active, self.t0, self.rec, self.level = True, now, [], 0.0
        self.visitor += 1
        self.playing = self.saved
        if self.voice:
            self.voice.begin(self.playing["voice"] if self.playing else None, now)
        print(f"ghost: visitor {self.visitor} arrived, "
              + (f"replaying the previous visitor ({self.playing['dur']:.0f} s"
                 f"{', with voice' if self.playing['voice'] is not None else ', silent'})"
                 if self.playing else "no ghost yet"), flush=True)

    def handoff(self):
        """The main person was replaced by somebody else with no empty pause in between: close the
        current visit now, so the next update() starts a new one."""
        if self.active:
            print("ghost: the main person changed", flush=True)
            self._end()

    def _end(self):
        self.active = False
        clip = self.voice.end() if self.voice else None
        if self.rec and self.rec[-1][0] - self.rec[0][0] >= self.min_len:
            base = self.rec[0][0]
            self.saved = {"times": [t - base for t, _ in self.rec], "poses": [p for _, p in self.rec],
                          "dur": self.rec[-1][0] - base, "voice": clip}
            print(f"ghost: visitor {self.visitor} left, saved {self.saved['dur']:.0f} s of motion"
                  + (f" and {len(clip) / self.voice.sr:.0f} s of voice" if clip is not None else ", no voice"),
                  flush=True)
        else:
            print(f"ghost: visitor {self.visitor} left too quickly to record; keeping the earlier ghost", flush=True)
        self.rec, self.playing = [], None

    def status(self):
        if not self.active:
            return "waiting" if self.saved is None else "ghost ready"
        return f"visitor {self.visitor}, " + ("ghost playing" if self.playing else "no ghost yet")

    def close(self):
        if self.voice:
            self.voice.close()
