"""Speech to text, and the word-level phrase match that decides detection.

Detection compares WORDS, not sounds. The previous design embedded audio with a
small CNN and compared vectors; it could not tell "can you pass me the bottle"
from "can you pass me this", because the two share most of their sound. Then a
character-level text comparison with a 25% tolerance was tried, and it let
"can you PLEASE pass me the bottle" through -- one inserted word is only 21% of
the characters. A near-miss phrase is, by definition, a small fraction of the
text, so any percentage tolerance lets some of them through.

So the rule is: the heard words must match an enrolled phrase word for word --
same number of words, same order -- and the only tolerance is per word, for
spelling noise in the transcript ("BOTTEL" for "BOTTLE"). An inserted, missing
or different word is always a rejection.

Model: faster-whisper. On an NVIDIA GPU it runs large-v3-turbo; without one it
falls back to base on the CPU. Measured on this laptop (RTX 3060, 130 synthetic
phrase clips, beam 5, temperature 0):

    GPU  base            exact 130/130   46 ms
    GPU  small           exact 130/130  105 ms
    GPU  large-v3-turbo  exact 130/130  299 ms     <- default with a GPU
    CPU  base (int8)                    ~1500 ms   <- fallback

Every model was exact on clean synthetic speech; turbo is chosen because it is
the most accurate on real voices, accents and noise, and the GPU makes it cheap.

temperature=0 is deliberate. faster-whisper otherwise re-decodes with random
sampling when it judges a result poor, and identical audio then gives
different transcripts ("Back and forth." / "Back to the floor." were measured
on one clip) -- a matcher cannot work on a transcriber that changes its mind.
"""
import glob
import os
import threading
import unicodedata

import numpy as np

GPU_MODEL = os.environ.get("KWS_WHISPER_GPU", "large-v3-turbo")
CPU_MODEL = os.environ.get("KWS_WHISPER_CPU", "base")

# Per-word spelling tolerance: two words count as the same when they are at
# least this similar (optimal-string-alignment distance, so a swapped pair of
# letters costs one edit). BOTTLE/BOTTEL 0.83 and PASS/PAST 0.75 are equal;
# THE/THIS 0.50, ME/MY and anything under four letters must match exactly.
WORD_SIMILARITY = 0.75
MIN_FUZZY_LEN = 4

# Whisper hallucinates on noise and silence: pure silence decodes to "you",
# kitchen noise to "Amen." or "Thank you.". No confidence threshold removes
# that -- measured, room noise produced "Thank you." at an average
# log-probability of -0.15, while real speakers went as low as -1.5 -- so the
# decision never filters on confidence. Protection is structural: the endpointer
# does not send silence here, a hallucination does not match an enrolled phrase
# word for word, and noise does not match the owner's voice. The log-probability
# is returned only so the dashboard can leave obvious noise out of its feed.
NOISE_LOGPROB = -0.8

_model = None
_lock = threading.Lock()          # one decode at a time: listener and /record share it
device = None
model_name = None


def _cuda_dlls():
    """cuBLAS / cuDNN ship as pip wheels; Windows will not find their DLLs
    unless they are on the search path before CTranslate2 loads them."""
    try:
        import nvidia
    except ImportError:
        return
    for p in nvidia.__path__:
        for d in glob.glob(os.path.join(p, "*", "bin")):
            os.add_dll_directory(d)
            os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]


def _open(name, **kw):
    from faster_whisper import WhisperModel
    try:                                   # cached: never touch the network
        return WhisperModel(name, local_files_only=True, **kw)
    except Exception:                      # first run: download once
        return WhisperModel(name, **kw)


def load():
    global _model, device, model_name
    if _model is not None:
        return _model
    _cuda_dlls()
    import ctranslate2
    if ctranslate2.get_cuda_device_count() > 0:
        try:
            m = _open(GPU_MODEL, device="cuda", compute_type="float16")
            # decode once now: a missing CUDA library fails here, at startup,
            # instead of on the first thing the user says
            list(m.transcribe(np.zeros(16000, np.float32), language="en")[0])
            _model, device, model_name = m, "cuda", GPU_MODEL
            return _model
        except Exception as e:
            print(f"Whisper on GPU unavailable ({e}); using the CPU model")
    _model = _open(CPU_MODEL, device="cpu", compute_type="int8", cpu_threads=4)
    device, model_name = "cpu", CPU_MODEL
    return _model


def normalise(text: str) -> str:
    """Upper-case; keep letters, digits and combining marks; everything else is a space.

    Combining marks matter: Devanagari vowel signs (the "ै" in "कैसे") are marks,
    not letters, and dropping them would split every Hindi word in half.
    """
    out = [ch if unicodedata.category(ch)[0] in "LNM" else " " for ch in text.upper()]
    return " ".join("".join(out).split())


def detect_language(y: np.ndarray) -> str:
    with _lock:
        lang, _, _ = load().detect_language(np.ascontiguousarray(y, np.float32))
    return lang


def transcribe(y: np.ndarray, language: str | None = None) -> tuple[str, str, float]:
    """16 kHz waveform -> (normalised transcript, language, average log-probability)."""
    with _lock:
        segs, info = load().transcribe(
            np.ascontiguousarray(y, np.float32), language=language,
            beam_size=5, temperature=0.0, without_timestamps=True,
            condition_on_previous_text=False, vad_filter=False)
        segs = list(segs)                  # the generator is where decoding happens
    text = normalise(" ".join(s.text for s in segs))
    logp = min((s.avg_logprob for s in segs), default=-9.0)
    return text, (language or info.language), round(float(logp), 3)


# -- word matching -----------------------------------------------------------

def _osa(a: str, b: str) -> int:
    """Optimal string alignment: Levenshtein plus adjacent transposition."""
    d = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


def same_word(a: str, b: str) -> bool:
    if a == b:
        return True
    if min(len(a), len(b)) < MIN_FUZZY_LEN:
        return False
    return 1 - _osa(a, b) / max(len(a), len(b)) >= WORD_SIMILARITY


def align(ref: str, hyp: str) -> list[tuple[str, str, str]]:
    """Word alignment -> [(op, ref_word, hyp_word)], op in '=', 'sub', 'del', 'ins'.

    'del' = a word of the enrolled phrase that was not heard,
    'ins' = a word that was heard but is not in the phrase.
    """
    r, h = ref.split(), hyp.split()
    D = [[i + j if i * j == 0 else 0 for j in range(len(h) + 1)] for i in range(len(r) + 1)]
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1,
                          D[i - 1][j - 1] + (not same_word(r[i - 1], h[j - 1])))
    ops, i, j = [], len(r), len(h)
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (not same_word(r[i - 1], h[j - 1])):
            ops.append(("=" if same_word(r[i - 1], h[j - 1]) else "sub", r[i - 1], h[j - 1]))
            i, j = i - 1, j - 1
        elif i and D[i][j] == D[i - 1][j] + 1:
            ops.append(("del", r[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", h[j - 1]))
            j -= 1
    return ops[::-1]


def word_errors(ref: str, hyp: str) -> int:
    return sum(op != "=" for op, _, _ in align(ref, hyp))


def matches(hyp: str, references) -> bool:
    """True when the heard words are, word for word, one of the references."""
    return bool(hyp) and any(word_errors(r, hyp) == 0 for r in references)


def explain(ref: str, hyp: str) -> str:
    """Plain-English reason a transcript is not the phrase, for the dashboard."""
    parts = []
    for op, r, h in align(ref, hyp):
        if op == "ins":
            parts.append(f'extra word "{h.lower()}"')
        elif op == "del":
            parts.append(f'missing "{r.lower()}"')
        elif op == "sub":
            parts.append(f'"{h.lower()}" instead of "{r.lower()}"')
    return ", ".join(parts) if parts else "same words"


if __name__ == "__main__":
    assert normalise("  Can you pass me the bottle? ") == "CAN YOU PASS ME THE BOTTLE"
    assert normalise("कैसे हैं आप लोग") == "कैसे हैं आप लोग", "Devanagari marks must survive"

    P = "CAN YOU PASS ME THE BOTTLE"
    # genuine, and genuine with transcript spelling noise
    assert matches(P, [P]) and matches("CAN YOU PASS ME THE BOTTEL", [P])
    assert matches("CAN YOU PAST ME THE BOTTLE", [P])
    # the failures this module exists to reject -- one word inserted, dropped,
    # swapped or appended is always a rejection, however long the phrase is
    for near in ("CAN YOU PLEASE PASS ME THE BOTTLE", "CAN YOU PASS ME THIS",
                 "CAN YOU PASS ME THAT", "CAN YOU PASS ME THE BOTTLE PLEASE",
                 "COULD YOU PASS ME THE BOTTLE", "CAN YOU PASS ME THE WATER",
                 "PASS ME THE BOTTLE", "CAN I PASS YOU THE BOTTLE", "", "WHAT TIME IS IT"):
        assert not matches(near, [P]), near
    assert same_word("BOTTLE", "BOTTEL") and not same_word("THE", "THIS")
    assert not same_word("ME", "MY") and not same_word("FORWARD", "BACKWARD")

    assert explain(P, "CAN YOU PLEASE PASS ME THE BOTTLE") == 'extra word "please"'
    assert "missing" in explain(P, "CAN YOU PASS ME THIS")
    assert explain(P, P) == "same words"
    print("asr.py self-check OK (word matching)")

    # silence is transcribed as something ("YOU" with turbo) -- what matters is
    # that the hallucination can never be mistaken for an enrolled phrase
    t, lang, logp = transcribe(np.zeros(16000 * 2, np.float32), "en")
    assert not matches(t, [P]), t
    print(f"asr.py model check OK: {model_name} on {device}; silence -> {t!r} "
          f"(logprob {logp}), which matches no phrase")
