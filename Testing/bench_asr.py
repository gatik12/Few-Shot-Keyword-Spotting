"""Which Whisper model transcribes the TTS phrase set EXACTLY, and how fast.

Exactness is what the matcher needs: a word-level match accepts only when every
word agrees, so a model that drops or adds a word causes a miss or a false fire.
"""
import glob, os, sys, time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
import nvidia
for p in nvidia.__path__:
    for d in glob.glob(os.path.join(p, "*", "bin")):
        os.add_dll_directory(d)
        os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
from faster_whisper import WhisperModel

TEXT = {
    "target": "can you pass me the bottle", "nm_please": "can you please pass me the bottle",
    "nm_this": "can you pass me this", "nm_that": "can you pass me that",
    "nm_trailing": "can you pass me the bottle please", "nm_could": "could you pass me the bottle",
    "nm_water": "can you pass me the water", "nm_short": "pass me the bottle",
    "nm_canI": "can I pass you the bottle", "other_time": "what time is it",
    "other_lights": "turn on the lights", "t2_open": "open the door", "t2_close": "close the door",
}


def norm(t):
    keep = [c if (c.isalnum() or c.isspace()) else " " for c in t.upper()]
    return " ".join("".join(keep).split())


clips = []
for f in sorted((ROOT / "Testing" / "tts").glob("*.wav")):
    voice, key, _ = f.stem.split("__")
    y, sr = sf.read(f, dtype="float32")
    assert sr == 16000
    clips.append((voice, key, y))

models = sys.argv[1:] or ["base", "small", "large-v3-turbo"]
for name in models:
    m = WhisperModel(name, device="cuda", compute_type="float16")
    list(m.transcribe(clips[0][2], language="en", beam_size=5, temperature=0.0,
                      without_timestamps=True)[0])                    # warm
    ok, ts, wrong = 0, [], []
    for voice, key, y in clips:
        t = time.perf_counter()
        segs, _ = m.transcribe(y, language="en", beam_size=5, temperature=0.0,
                               without_timestamps=True, condition_on_previous_text=False)
        txt = norm("".join(s.text for s in segs))      # consuming the generator runs the model
        ts.append((time.perf_counter() - t) * 1000)
        if txt == norm(TEXT[key]):
            ok += 1
        else:
            wrong.append(f"{voice}/{key}: {txt!r}")
    a = np.array(ts)
    print(f"{name:15s} exact {ok:3d}/{len(clips)} ({ok/len(clips):.1%})  "
          f"mean {a.mean():6.1f} ms  p95 {np.percentile(a, 95):6.1f} ms")
    for w in wrong[:8]:
        print("     ", w)
    del m
