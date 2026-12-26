"""Energy VAD + utterance endpointing for the streaming listener.

Feed arbitrary-sized audio chunks in, get complete utterances out. The engine
then matches once per utterance instead of once per sliding window -- the old
0.25 s hop is what made "hello tcet" fire on "hello" before "tcet" was spoken.

Plain energy VAD with hysteresis, not webrtcvad or Silero. A
close-talking laptop mic at 16 kHz does not need a neural VAD, and neither
dependency installs cleanly here. Upgrade path if the demo room turns out
noisy: swap the `rms > self.gate` test in `_push_frame` for a real VAD; the
state machine around it does not change.
"""
import collections

import numpy as np


class Endpointer:
    """Streaming energy VAD with an adaptive noise floor.

    Every constructor argument is a calibration knob -- real mics and real
    rooms need tuning that cannot be predicted from code.
    """

    def __init__(self, sr: int = 16000, frame_ms: int = 20, start_frames: int = 3,
                 hangover_ms: int = 400, min_utterance_s: float = 0.3,
                 max_utterance_s: float = 3.0, preroll_ms: int = 200,
                 gate_mult: float = 3.0, abs_floor: float = 0.005,
                 noise_alpha: float = 0.05, prime_ms: int = 500,
                 warmup_ms: int = 400):
        self.sr = sr
        self.frame_ms = frame_ms
        self.frame = int(sr * frame_ms / 1000)
        self.start_frames = start_frames
        self.hangover_frames = max(1, round(hangover_ms / frame_ms))
        self.min_voiced_frames = max(1, round(min_utterance_s * 1000 / frame_ms))
        self.max_frames = max(1, round(max_utterance_s * 1000 / frame_ms))
        self.max_samples = int(max_utterance_s * sr)
        self.gate_mult = gate_mult
        self.abs_floor = abs_floor
        self.noise_alpha = noise_alpha
        self.prime_frames = max(1, round(prime_ms / frame_ms))
        # Laptop mic arrays (Realtek, and every other AGC'd built-in) open at
        # digital silence and ramp over the first few hundred ms. Priming on
        # that ramp learns a floor of ~0 and the gate collapses to abs_floor,
        # so room hiss reads as speech forever. Throw the ramp away first.
        self.warmup_frames = max(0, round(warmup_ms / frame_ms))
        self._preroll_len = max(0, round(preroll_ms / frame_ms))
        self.reset()

    def reset(self):
        self.noise_rms = 0.0
        self._warmed = 0
        self._primed = 0
        self._prime_rms: list[float] = []
        self._tail = np.zeros(0, np.float32)
        self._preroll = collections.deque(maxlen=self._preroll_len)
        self._speech: list[np.ndarray] = []
        self._in_speech = False
        self._voiced_run = 0
        self._voiced_total = 0
        self._silence_run = 0

    @property
    def gate(self) -> float:
        """Current speech/silence RMS threshold."""
        return max(self.noise_rms * self.gate_mult, self.abs_floor)

    def push(self, chunk) -> list[np.ndarray]:
        """Consume audio, return utterances that ended inside it (usually 0 or 1)."""
        buf = np.concatenate((self._tail, np.asarray(chunk, np.float32).ravel()))
        n_full = len(buf) // self.frame
        self._tail = buf[n_full * self.frame:]
        out = []
        for i in range(n_full):
            utt = self._push_frame(buf[i * self.frame:(i + 1) * self.frame])
            if utt is not None:
                out.append(utt)
        return out

    def flush(self) -> np.ndarray | None:
        """End any in-progress utterance (call when the stream stops)."""
        return self._end() if self._in_speech else None

    def _push_frame(self, f: np.ndarray) -> np.ndarray | None:
        rms = float(np.sqrt(np.mean(f * f)))

        if self._warmed < self.warmup_frames:
            # discard the mic's startup ramp entirely -- it is not the room
            self._warmed += 1
            self._preroll.append(f)
            return None

        if self._primed < self.prime_frames:
            # Cold start: with no floor yet every frame reads as speech, so seed
            # the estimate from the opening audio before arming the detector.
            # Median, not mean: one door slam during priming should not park the
            # gate above the user's voice for the rest of the session.
            # Assumes the room is quiet for the first prime_ms. If the
            # user talks over it the gate sits too high -- `--gate-mult` and
            # re-running listen are the knobs for that.
            self._prime_rms.append(rms)
            self._primed += 1
            if self._primed >= self.prime_frames:
                self.noise_rms = float(np.median(self._prime_rms))
            self._preroll.append(f)
            return None

        voiced = rms > self.gate

        if not self._in_speech:
            self._preroll.append(f)
            if voiced:
                self._voiced_run += 1
            else:
                # adapt the floor on non-speech frames only, so speech cannot
                # drag the gate up behind itself
                self._voiced_run = 0
                self.noise_rms = (rms if self.noise_rms == 0.0 else
                                  (1 - self.noise_alpha) * self.noise_rms
                                  + self.noise_alpha * rms)
            if self._voiced_run >= self.start_frames:
                self._in_speech = True
                self._speech = list(self._preroll)  # pre-roll keeps the onset
                self._preroll.clear()
                self._voiced_total = self._voiced_run
                self._silence_run = 0
            return None

        self._speech.append(f)
        if voiced:
            self._voiced_total += 1
            self._silence_run = 0
        else:
            self._silence_run += 1
        if len(self._speech) >= self.max_frames:
            # Six seconds without a pause is not a phrase -- it is the room
            # (a fan, a crowd) sitting above the gate. The floor only adapts
            # during silence, so without this the gate never catches up and the
            # listener chops noise into max-length blocks forever, never ending
            # a real utterance again. Re-learn the floor from what was heard.
            rms = [float(np.sqrt(np.mean(f * f))) for f in self._speech]
            self.noise_rms = max(self.noise_rms, float(np.median(rms)))
            return self._end()
        if self._silence_run >= self.hangover_frames:
            return self._end()
        return None

    def _end(self) -> np.ndarray | None:
        frames, voiced_total = self._speech, self._voiced_total
        self._speech = []
        self._in_speech = False
        self._voiced_run = self._voiced_total = self._silence_run = 0
        self._preroll.clear()
        if voiced_total < self.min_voiced_frames:
            return None  # cough, click, chair scrape
        return np.concatenate(frames)[:self.max_samples]


if __name__ == "__main__":
    SR = 16000
    rng = np.random.default_rng(0)

    def sil(ms):
        return (rng.standard_normal(int(SR * ms / 1000)) * 0.001).astype(np.float32)

    def speech(ms):
        t = np.arange(int(SR * ms / 1000)) / SR
        return (0.3 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)

    def run(sig, **kw):
        ep = Endpointer(**kw)
        out = []
        for i in range(0, len(sig), 1600):  # 100 ms blocks, unaligned to frames
            out += ep.push(sig[i:i + 1600])
        return out

    # one phrase spoken without an internal gap -> exactly one utterance.
    # This is the regression that matters: the old sliding window matched the
    # "hello" prefix; the endpointer must not emit until the phrase is done.
    one = run(np.concatenate([sil(1200), speech(1200), sil(800)]))
    assert len(one) == 1, f"expected 1 utterance, got {len(one)}"
    assert 1.2 <= len(one[0]) / SR <= 2.1, len(one[0]) / SR

    # short word, real pause, long phrase -> two separate utterances
    two = run(np.concatenate([sil(1200), speech(400), sil(700),
                              speech(1400), sil(800)]))
    assert len(two) == 2, f"expected 2 utterances, got {len(two)}"
    assert len(two[0]) < len(two[1]), "prefix should be shorter than the phrase"

    # a click is not an utterance
    assert run(np.concatenate([sil(1200), speech(80), sil(800)])) == []

    # long speech is force-ended at the ceiling, not buffered forever
    capped = run(np.concatenate([sil(1200), speech(6000), sil(800)]),
                 max_utterance_s=3.0)
    assert capped and all(len(u) / SR <= 3.0 + 1e-6 for u in capped)

    # noise floor adapts upward in a loud room instead of gating on hiss
    loud = Endpointer()
    loud.push((rng.standard_normal(SR) * 0.02).astype(np.float32))
    assert loud.gate > 0.005, f"gate did not adapt: {loud.gate}"

    # Regression: an AGC'd laptop mic array opens at digital silence and ramps
    # into its real noise floor. Priming across the ramp used to learn ~0, drop
    # the gate to abs_floor, and read 74% of room hiss as speech. Measured on
    # the Realtek array: 400 ms of ~0 then a 0.0116 floor.
    ramp = np.concatenate([(rng.standard_normal(int(SR * 0.4)) * 1e-5),
                           (rng.standard_normal(int(SR * 1.4)) * 0.0116)]).astype(np.float32)
    agc = Endpointer()
    agc.push(ramp)
    assert agc.gate > 0.02, f"primed on the ramp, not the room: gate={agc.gate}"
    assert run(np.concatenate([ramp, sil(400), speech(1000), sil(800)])) != [], \
        "endpointer went deaf after ramp priming"

    # Regression: the room gets louder than the gate (people talking, a fan).
    # The endpointer must not stay stuck chopping noise into max-length blocks:
    # it re-learns the floor, goes quiet, and still catches the next phrase.
    room = (rng.standard_normal(SR * 12) * 0.012).astype(np.float32)
    stuck = Endpointer(gate_mult=2.0)
    out = []
    for i in range(0, SR * 2, 1600):                        # quiet room to prime
        out += stuck.push(sil(100))
    for i in range(0, len(room), 1600):                     # then 12 s of noise
        out += stuck.push(room[i:i + 1600])
    assert len(out) <= 2, f"kept emitting noise blocks: {len(out)}"
    loud_phrase = np.concatenate([speech(1200) + room[:int(SR * 1.2)],
                                  room[:int(SR * 0.8)]])
    after = []
    for i in range(0, len(loud_phrase), 1600):
        after += stuck.push(loud_phrase[i:i + 1600])
    assert len(after) == 1 and len(after[0]) / SR < 2.5, [len(a) / SR for a in after]

    print("vad.py self-check OK "
          f"(gate={Endpointer().gate:.4f}, adapted={loud.gate:.4f})")
