"""Input device selection and mic calibration profile.

The demo moved from an external USB mic to the laptop built-in. Those two
differ in noise floor, gain, and AGC behaviour by more than any threshold can
absorb, so the device is an explicit, persisted choice rather than "whatever
PortAudio picks today", and the room gets measured instead of guessed.

Profile lives next to prototypes.json because it has the same lifecycle: it
describes the rig an enrollment was captured on, and it goes stale the moment
that rig changes.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from audio import SR

ROOT = Path(__file__).resolve().parent.parent
PROFILE = ROOT / "Embeddings" / "mic_profile.json"


def list_devices() -> list[dict]:
    import sounddevice as sd
    default = default_index()
    return [{"index": i, "name": d["name"],
             "channels": d["max_input_channels"],
             "default_samplerate": int(d["default_samplerate"]),
             "is_default": i == default}
            for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]


def default_index() -> int | None:
    import sounddevice as sd
    # sd.default.device is an _InputOutputPair: sequence-like but not a tuple,
    # so index it rather than type-checking it
    d = sd.default.device
    try:
        i = d[0]
    except (TypeError, IndexError):
        i = d
    return None if i is None or int(i) < 0 else int(i)


def device_name(index: int | None) -> str:
    import sounddevice as sd
    try:
        return sd.query_devices(default_index() if index is None else index)["name"]
    except Exception:
        return "unknown"


def load_profile() -> dict:
    return json.loads(PROFILE.read_text()) if PROFILE.exists() else {}


def save_profile(**fields) -> dict:
    p = load_profile() | fields | {"updated": datetime.now(timezone.utc).isoformat()}
    PROFILE.parent.mkdir(exist_ok=True)
    PROFILE.write_text(json.dumps(p, indent=1))
    return p


def resolve_device(index: int | None = None) -> int | None:
    """Explicit index > saved profile > system default."""
    if index is not None:
        return index
    saved = load_profile().get("device_index")
    return saved if saved is not None else None


def mic_id(index: int | None = None) -> str:
    """Identifies the rig an enrollment was captured on."""
    return device_name(resolve_device(index))


def _stats(y: np.ndarray) -> dict:
    peak = float(np.abs(y).max()) if len(y) else 0.0
    rms = float(np.sqrt(np.mean(y * y))) if len(y) else 0.0
    dbfs = 20 * np.log10(rms + 1e-12)
    return {"rms": round(rms, 6), "peak": round(peak, 4),
            "dbfs": round(float(dbfs), 1),
            "clipped_pct": round(float(np.mean(np.abs(y) > 0.99) * 100), 3)}


def calibrate(device: int | None = None, silence_s: float = 3.0,
              prompt=print, capture_speech=None) -> dict:
    """Measure the room, then one spoken sample. Returns and stores the profile.

    capture_speech is injectable so the self-check can run without a mic.
    """
    device = resolve_device(device)
    name = device_name(device)

    if capture_speech is None:
        import sounddevice as sd
        prompt(f"  device: {name}")
        prompt(f"  measuring room noise, stay silent for {silence_s:.0f}s...")
        room = sd.rec(int(silence_s * SR), samplerate=SR, channels=1,
                      dtype="float32", device=device)
        sd.wait()
        room = room[:, 0]

        from cli import record_utterance
        prompt("  now say your keyword once...")
        speech = record_utterance(device=device)
    else:
        room, speech = capture_speech()

    r, s = _stats(room), _stats(speech)
    snr = round(s["dbfs"] - r["dbfs"], 1)

    # Put the gate between noise and speech in log space -- the geometric mean.
    # Too close to the floor and hiss triggers the endpointer; too close to
    # speech and quiet syllables get cut off mid-phrase.
    ratio = s["rms"] / max(r["rms"], 1e-6)
    gate_mult = float(np.clip(np.sqrt(ratio), 2.0, 8.0))

    profile = save_profile(
        device_index=device, device_name=name,
        noise_rms=r["rms"], noise_dbfs=r["dbfs"],
        speech_rms=s["rms"], speech_dbfs=s["dbfs"],
        speech_peak=s["peak"], clipped_pct=s["clipped_pct"],
        snr_db=snr, gate_mult=round(gate_mult, 2),
        headroom_db=round(float(-20 * np.log10(max(s["peak"], 1e-6))), 1),
        speech_seconds=round(len(speech) / SR, 2))

    warnings = []
    if s["clipped_pct"] > 0.1:
        warnings.append("input is CLIPPING -- lower the mic gain in Windows sound settings")
    if snr < 15:
        warnings.append(f"low SNR ({snr} dB) -- move closer to the mic or quieten the room")
    if profile["headroom_db"] > 20:
        warnings.append(f"very quiet ({profile['headroom_db']} dB headroom) -- raise the mic gain")
    profile["warnings"] = warnings
    return profile


if __name__ == "__main__":
    rng = np.random.default_rng(0)

    def fake():
        room = (rng.standard_normal(int(SR * 3)) * 0.002).astype(np.float32)
        t = np.arange(int(SR * 1.5)) / SR
        speech = (0.4 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)
        return room, speech

    saved = PROFILE.read_text() if PROFILE.exists() else None
    try:
        p = calibrate(capture_speech=fake, prompt=lambda *a: None)
        assert p["snr_db"] > 20, p["snr_db"]
        assert 2.0 <= p["gate_mult"] <= 8.0, p["gate_mult"]
        assert p["clipped_pct"] == 0.0
        assert not p["warnings"], p["warnings"]
        assert load_profile()["gate_mult"] == p["gate_mult"], "profile did not persist"

        # a clipped, noisy sample must be called out, not quietly accepted
        def bad():
            room = (rng.standard_normal(int(SR * 3)) * 0.05).astype(np.float32)
            return room, np.clip(room[:SR] * 30, -1, 1).astype(np.float32)

        assert calibrate(capture_speech=bad, prompt=lambda *a: None)["warnings"]
    finally:
        if saved is not None:
            PROFILE.write_text(saved)
        elif PROFILE.exists():
            PROFILE.unlink()

    print("mic.py self-check OK")
