"""System test on the real engine (real Whisper, real ECAPA, no microphone).

Enroll "can you pass me the bottle" from 5 takes of one voice (David), plus a
second phrase "open the door", then run every other clip through match():

  genuine      the same voice saying the phrase, with room noise added so no
               test clip is identical to an enrollment take     -> detected
  near-miss    8 phrases that differ by one or two words          -> rejected
  other voice  Zira saying the exact phrase                       -> rejected_speaker
  unrelated    other sentences, and "close the door"              -> rejected

Needs Testing/tts (powershell -File Testing\\make_tts.ps1) and, for room noise,
the Speech Commands background clips under Datasets/.

    AI_Model\\.venv\\Scripts\\python.exe Testing\\test_system.py
"""
import json
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "AI_Model"))
from audio import add_noise, load_wav                       # noqa: E402
from engine import KWSEngine, PhraseStore                    # noqa: E402

TTS = ROOT / "Testing" / "tts"
NOISE_FILE = ROOT / "Datasets" / "SpeechCommands" / "speech_commands_v0.02" / "_background_noise_" / "doing_the_dishes.wav"


def clip(voice, key, rate):
    y, _ = sf.read(TTS / f"{voice}__{key}__r{rate}.wav", dtype="float32")
    return y


def main():
    if not TTS.exists():
        sys.exit("Testing/tts missing -- run: powershell -File Testing\\make_tts.ps1")
    noise = load_wav(str(NOISE_FILE)) if NOISE_FILE.exists() else None
    rng = np.random.default_rng(0)
    eng = KWSEngine(store=PhraseStore(Path(tempfile.mkdtemp()) / "phrases.json"))
    eng.warm()

    t = time.perf_counter()
    info = eng.enroll("can you pass me the bottle", [clip("david", "target", r) for r in range(5)])
    info2 = eng.enroll("open the door", [clip("david", "t2_open", r) for r in range(5)])
    print(f"enrolled 2 phrases in {time.perf_counter() - t:.1f}s")
    print("  references:", info["references"], "| voice threshold", info["speaker_threshold"],
          "| language", info["language"])
    print("  references:", info2["references"], "| voice threshold", info2["speaker_threshold"])

    cases = []   # (group, label, audio, expected_ok)
    for r in range(5):
        for snr in (30, 20, 10):
            cases.append(("genuine", f"target r{r} {snr}dB",
                          add_noise(clip("david", "target", r), noise, snr, rng), "detected"))
        cases.append(("genuine", f"open-the-door r{r} 20dB",
                      add_noise(clip("david", "t2_open", r), noise, 20, rng), "detected"))
    for key in ("nm_please", "nm_this", "nm_that", "nm_trailing", "nm_could",
                "nm_water", "nm_short", "nm_canI"):
        for r in range(5):
            cases.append(("near-miss", f"{key} r{r}", clip("david", key, r), "reject"))
    for r in range(5):
        cases.append(("other voice", f"zira target r{r}", clip("zira", "target", r), "rejected_speaker"))
    for key in ("other_time", "other_lights", "t2_close"):
        for r in range(5):
            cases.append(("unrelated", f"{key} r{r}", clip("david", key, r), "reject"))

    tally = defaultdict(Counter)
    lat, failures = [], []
    for group, label, y, want in cases:
        res = eng.match(y)
        lat.append(res["latency_ms"])
        got = res["status"]
        ok = got == want if want != "reject" else got != "detected"
        tally[group]["ok" if ok else "wrong"] += 1
        if not ok:
            failures.append(f"{group:11s} {label:24s} -> {got:18s} heard {res['transcript']!r} "
                            f"voice {res['speaker_score']} ({res['explanation']})")

    print()
    summary = {}
    for group in ("genuine", "near-miss", "other voice", "unrelated"):
        c = tally[group]
        n = c["ok"] + c["wrong"]
        summary[group] = {"correct": c["ok"], "total": n}
        print(f"  {group:12s} {c['ok']:3d}/{n:<3d} correct")
    a = np.array(lat)
    print(f"  latency per utterance: mean {a.mean():.0f} ms, p95 {np.percentile(a, 95):.0f} ms")
    for f in failures:
        print("  FAIL", f)
    (ROOT / "Testing" / "system_results.json").write_text(json.dumps(
        {"summary": summary, "latency_ms_mean": round(float(a.mean()), 1),
         "latency_ms_p95": round(float(np.percentile(a, 95)), 1),
         "failures": failures}, indent=2))
    print("\nwrote Testing/system_results.json")
    assert tally["near-miss"]["wrong"] == 0, "a near-miss phrase was detected"
    assert tally["unrelated"]["wrong"] == 0, "an unrelated phrase was detected"
    print("PASS" if not failures else f"PASS on the hard guards; {len(failures)} misses above")


if __name__ == "__main__":
    main()
