"""Voice verification: ECAPA-TDNN speaker embeddings (SpeechBrain, VoxCeleb).

Replaces Resemblyzer's GE2E. On clean Speech Commands the two were level
(text-dependent EER 0.67% vs 1.04%, about one trial in 700 apart), but with room
noise added to the trials ECAPA made roughly half the errors -- the situation a
demo room actually produces (Testing/bench_speaker.py, 12 targets x 3 words,
600 impostor trials, clean enrollment):

                  GE2E     ECAPA
    20 dB noise   4.17%    2.17%
    10 dB noise  12.50%    6.33%
     5 dB noise  21.83%    9.17%

ECAPA also leaves a far wider gap between the owner and strangers (genuine mean
0.72, impostor mean 0.14, against GE2E's 0.93 / 0.69), so a plain cosine
threshold works without a background cohort to normalise against.

Threshold is automatic and per phrase. Strangers sit near IMPOSTOR_REF whatever
the room; the owner sits near the consistency of their own enrollment takes
(leave-one-out). The threshold goes halfway between the two, clamped to the band
where the phrase-length sweep (Testing/bench_speaker_phrase.py, 7 targets x 60
impostors) showed a good trade-off:

    thr 0.30   clean FAR 6.7%  FRR 0%   | 10 dB FAR 1.7%  FRR  6%
    thr 0.40   clean FAR 1.0%  FRR 0%   | 10 dB FAR 0.0%  FRR 22%
    thr 0.45   clean FAR 0.2%  FRR 0%   | 10 dB FAR 0.0%  FRR 39%

A consistent enrollment (takes agreeing at ~0.75) hits the 0.40 cap; a noisy one
lands lower, which is the point -- enrolling in a noisy room produces takes that
agree less, and the threshold follows them down instead of rejecting the owner.
"""
import threading
from pathlib import Path

import numpy as np

SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
SAVEDIR = Path(__file__).resolve().parent / "pretrained" / "ecapa"

# Where a stranger's score sits. 0.14 on clean recordings (60 speakers), but on
# a SHARED laptop microphone everyone picks up the same muffling and room echo
# and strangers rise to 0.21-0.30 (Testing/bench_speaker_models.py, "laptop"
# condition). The live demo is the shared-mic case, so the reference is 0.25.
IMPOSTOR_REF = 0.25
# Capped at 0.40, not 0.45: the realistic demo is enroll at home, present in a
# noisier room. At 10 dB with a clean enrollment the 0.45 cap rejected the owner
# 39% of the time against 22% at 0.40, and strangers stayed at 0% either way
# (1% at 0.40 in a quiet room).
# Live rehearsal on the laptop mic: a friend saying the exact phrase scored
# 0.44-0.59 while the owner scored 0.44-0.77 depending on distance. With the
# shared-mic reference above, a consistent enrollment now lands near 0.56.
# Enroll from the spot you will speak from, so live scores match the takes.
THRESHOLD_BAND = (0.35, 0.60)

_enc = None
_lock = threading.Lock()


def encoder():
    global _enc
    if _enc is None:
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy
        # Load from the local copy when it exists: pointing SpeechBrain at the
        # hub id makes it check the network even when every file is present.
        local = (SAVEDIR / "hyperparams.yaml").exists()
        _enc = EncoderClassifier.from_hparams(
            source=str(SAVEDIR) if local else SOURCE, savedir=str(SAVEDIR),
            run_opts={"device": "cpu"}, local_strategy=LocalStrategy.COPY)
        torch.set_grad_enabled(False)
    return _enc


def available() -> bool:
    try:
        encoder()
        return True
    except Exception:
        return False


def embed(y: np.ndarray) -> np.ndarray:
    """16 kHz waveform -> 192-d unit vector."""
    import torch
    with _lock, torch.inference_mode():
        e = encoder().encode_batch(torch.from_numpy(np.ascontiguousarray(y, np.float32))[None])
    e = e.squeeze().numpy().astype(np.float32)
    return e / (np.linalg.norm(e) + 1e-9)


def centroid(vectors) -> np.ndarray:
    c = np.mean(np.asarray(vectors, np.float32), axis=0)
    return c / (np.linalg.norm(c) + 1e-9)


def similarity(a, b) -> float:
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return float(a @ b / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9))


def calibrate(vectors) -> tuple[float, list[float]]:
    """Enrollment embeddings -> (threshold, each take's leave-one-out score)."""
    loo = [similarity(v, centroid([u for j, u in enumerate(vectors) if j != i]))
           for i, v in enumerate(vectors)]
    own = float(np.median(loo))
    thr = float(np.clip(IMPOSTOR_REF + 0.5 * (own - IMPOSTOR_REF), *THRESHOLD_BAND))
    return round(thr, 3), [round(v, 3) for v in loo]


if __name__ == "__main__":
    from audio import SR
    rng = np.random.default_rng(0)

    def voice(f0, secs, seed):
        r = np.random.default_rng(seed)
        t = np.arange(int(SR * secs)) / SR
        w = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 12))
        w *= 1 + 0.3 * np.sin(2 * np.pi * 4 * t)
        w += 0.02 * r.standard_normal(t.shape)
        return (w / np.abs(w).max() * 0.7).astype(np.float32)

    e = embed(voice(120, 2.0, 1))
    assert e.shape == (192,) and abs(np.linalg.norm(e) - 1) < 1e-3
    assert np.isfinite(embed(voice(120, 0.3, 1))).all(), "0.3 s must not break it"

    thr, loo = calibrate([embed(voice(120, 2.0, s)) for s in (1, 2, 3, 4)])
    assert THRESHOLD_BAND[0] <= thr <= THRESHOLD_BAND[1] and len(loo) == 4
    # threshold follows the enrollment: identical takes -> top of the band
    assert calibrate([e, e, e])[0] == THRESHOLD_BAND[1]
    print(f"speaker.py self-check OK (ECAPA 192-d, synthetic threshold {thr}, loo {loo})")
