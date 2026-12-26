"""Real human voices: many Speech Commands speakers, through the real engine.

For each speaker with enough recordings, their i-th "<a>" + i-th "<b>" take make
their i-th two-word phrase "<a> <b>". Five phrases enroll; the speaker's other
phrases are genuine trials; "<a> <c>" in the SAME voice is the near-miss (one
word different); another speaker saying "<a> <b>" is the wrong-voice trial.

This is the hard case -- one-second clips recorded on thousands of different
phones, glued together -- so it measures the floor, not the demo.

    AI_Model\\.venv\\Scripts\\python.exe Testing\\test_real_voices.py
"""
import json
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "AI_Model"))
from audio import load_wav                                   # noqa: E402
from engine import EnrollmentError, KWSEngine, PhraseStore   # noqa: E402

D = ROOT / "Datasets" / "SpeechCommands" / "speech_commands_v0.02"
TRIPLES = [("backward", "forward", "follow"), ("learn", "visual", "left"),
           ("follow", "forward", "four"), ("happy", "house", "high"),
           ("marvin", "tree", "three")]
PER_TRIPLE = 4


def by_speaker(word):
    d = defaultdict(list)
    for f in sorted((D / word).glob("*.wav")):
        d[f.name.split("_")[0]].append(f)
    return d


def pair(x, y):
    return np.concatenate([load_wav(str(x)), load_wav(str(y))]).astype(np.float32)


def main():
    eng = KWSEngine(store=PhraseStore(Path(tempfile.mkdtemp()) / "p.json"))
    eng.warm()
    tally = defaultdict(Counter)
    notes = []
    for a, b, c in TRIPLES:
        A, B, C = by_speaker(a), by_speaker(b), by_speaker(c)
        spk = [s for s in sorted(A) if s in B and s in C
               and min(len(A[s]), len(B[s])) >= 6 and len(C[s]) >= 1][:PER_TRIPLE]
        others = [s for s in sorted(A) if s in B and s not in spk][:3]
        for s in spk:
            eng.store.data.clear()
            phrase = f"{a} {b}"
            try:
                eng.enroll(phrase, [pair(A[s][i], B[s][i]) for i in range(5)])
            except EnrollmentError as e:
                tally["enrollment"]["refused"] += 1
                notes.append(f"{phrase:18s} {s}: enrollment refused -- {str(e)[:110]}")
                continue
            tally["enrollment"]["ok"] += 1
            n = min(len(A[s]), len(B[s]))
            for i in range(5, n):
                r = eng.match(pair(A[s][i], B[s][i]))
                ok = r["status"] == "detected"
                tally["genuine"]["ok" if ok else "wrong"] += 1
                if not ok:
                    notes.append(f"{phrase:18s} {s}: genuine missed -> {r['status']} "
                                 f"heard {r['transcript']!r} voice {r['speaker_score']}")
            r = eng.match(pair(A[s][min(5, len(A[s]) - 1)], C[s][0]))
            ok = r["status"] != "detected"
            tally["near-miss"]["ok" if ok else "wrong"] += 1
            if not ok:
                notes.append(f"{phrase:18s} {s}: NEAR-MISS FIRED heard {r['transcript']!r}")
            for o in others:
                r = eng.match(pair(A[o][0], B[o][0]))
                ok = r["status"] != "detected"
                tally["other voice"]["ok" if ok else "wrong"] += 1
                if not ok:
                    notes.append(f"{phrase:18s} {s}: WRONG VOICE ACCEPTED ({o}) score {r['speaker_score']}")
    print()
    for g in ("enrollment", "genuine", "near-miss", "other voice"):
        c = tally[g]
        good = c["ok"]
        tot = sum(c.values())
        print(f"  {g:12s} {good:3d}/{tot:<3d} {'' if g != 'enrollment' else '(refused = takes disagreed)'}")
    for n in notes:
        print("   ", n)
    (ROOT / "Testing" / "real_voices_results.json").write_text(json.dumps(
        {g: dict(c) for g, c in tally.items()} | {"notes": notes}, indent=2))


if __name__ == "__main__":
    main()
