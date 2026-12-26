"""Audio in: load, resample to 16 kHz, trim silence, normalise level.

Whisper and ECAPA both take the waveform directly, so there is no feature
extraction here any more -- only the clean-up that must be identical for
enrollment takes and live utterances.
"""
import numpy as np
import librosa

SR = 16000
MIN_SECONDS = 0.3
MAX_SECONDS = 6.0            # a long phrase must reach the recogniser whole
MIN_SAMPLES = int(SR * MIN_SECONDS)
MAX_SAMPLES = int(SR * MAX_SECONDS)


def load_wav(path: str) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y


def preprocess_var(y: np.ndarray) -> np.ndarray:
    """Raw 16 kHz waveform -> silence-trimmed, peak-normalised, 0.3-6.0 s long."""
    y = np.asarray(y, np.float32)
    if len(y):
        y, _ = librosa.effects.trim(y, top_db=25)
    peak = np.abs(y).max() if len(y) else 0.0
    if peak > 1e-4:
        y = y * (0.95 / peak)
    if len(y) < MIN_SAMPLES:
        y = np.pad(y, (0, MIN_SAMPLES - len(y)))
    elif len(y) > MAX_SAMPLES:
        y = y[:MAX_SAMPLES]          # keep the head: the phrase starts at its onset
    return y.astype(np.float32)


def add_noise(y: np.ndarray, noise: np.ndarray | None, snr_db: float,
              rng: np.random.Generator | None = None) -> np.ndarray:
    """Mix noise (real room audio, or white noise if none) into y at snr_db. Tests only."""
    rng = rng or np.random.default_rng()
    y = np.asarray(y, np.float32)
    if noise is None or len(noise) < 8:
        n = rng.standard_normal(len(y)).astype(np.float32)
    else:
        tiled = np.tile(np.asarray(noise, np.float32), int(np.ceil(len(y) / len(noise))))
        off = int(rng.integers(0, max(1, len(tiled) - len(y) + 1)))
        n = tiled[off:off + len(y)]
    ny = float(np.sqrt(np.mean(y ** 2))) + 1e-9
    nn = float(np.sqrt(np.mean(n ** 2))) + 1e-9
    return (y + n * ny / (nn * 10 ** (snr_db / 20))).astype(np.float32)


def resample_to_sr(y: np.ndarray, orig_sr: int) -> np.ndarray:
    """Any capture rate -> 16 kHz, through the same resampler for every path."""
    if orig_sr == SR:
        return np.asarray(y, np.float32)
    return librosa.resample(np.asarray(y, np.float32), orig_sr=orig_sr,
                            target_sr=SR).astype(np.float32)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    two = preprocess_var(rng.standard_normal(SR * 2).astype(np.float32) * 0.1)
    assert abs(len(two) - SR * 2) < SR * 0.1
    assert len(preprocess_var(rng.standard_normal(SR * 9).astype(np.float32) * 0.1)) == MAX_SAMPLES
    assert len(preprocess_var(rng.standard_normal(SR // 20).astype(np.float32) * 0.1)) == MIN_SAMPLES
    assert abs(np.abs(two).max() - 0.95) < 1e-3
    assert len(resample_to_sr(np.zeros(44100, np.float32), 44100)) == SR
    print("audio.py self-check OK")
