"""Phrase spotting engine: enroll a phrase from a few takes, then detect it --
the exact words, in the owner's voice -- in live microphone audio.

Per utterance:

    endpointed audio -> trim + level-normalise -> length pre-check
      -> Whisper transcript (language fixed at enrollment)          asr.py
      -> word-for-word match against the phrase's references        asr.py
      -> ECAPA voice match against the owner's centroid             speaker.py
      -> detected | rejected_unknown | rejected_ambiguous | rejected_speaker

Enrollment and live detection capture audio through the same path -- the
laptop microphone via sounddevice, the same endpointer, the same resampler --
so a phrase is always compared against takes that went through identical
processing (see record_take).
"""
import json
import queue
import threading
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import asr
import mic
import speaker as spk
from audio import SR, load_wav, preprocess_var, resample_to_sr
from vad import Endpointer

ROOT = Path(__file__).resolve().parent.parent
STORE_FILE = ROOT / "Embeddings" / "phrases.json"
SCHEMA = 4

MIN_TAKES, MAX_TAKES = 3, 10
COOLDOWN_SECONDS = 1.5          # after a detection, the same speech cannot fire twice
MAX_UTTERANCE_S = 6.0           # long phrases must not be cut off by the endpointer

# Only utterances roughly the length of some enrolled phrase are transcribed.
# Wide on purpose -- this is a cost filter, not a decision: it stops the
# listener spending a Whisper pass on a long conversation, and must never
# reject someone saying their phrase a little fast or slow.
LENGTH_RANGE = (0.5, 2.5)
LENGTH_SLACK_S = 0.3


class EnrollmentError(ValueError):
    """Enrollment refused, with a message the user can act on."""


def _now():
    return datetime.now(timezone.utc).isoformat()


def build_references(typed: str, takes: list[str]) -> tuple[list[str], list[int]]:
    """What the phrase is allowed to sound like as text -> (references, misheard take indices).

    Normal case: most takes transcribe to exactly the words the user typed, so the
    typed words are the reference, plus the spelling variants the model actually
    produced for this voice ("BOTTEL"). Takes that heard DIFFERENT words are left
    out -- a misheard take as a reference would teach the system to accept the
    wrong words.

    Otherwise the typed text is not what the model writes -- a phrase in another
    script ("Kaise hein aaplog" typed, Devanagari heard), a name, a typo -- and the
    reference is whatever the takes consistently agree on. If they do not agree,
    enrollment is refused: there is no stable phrase to detect.
    """
    typed = asr.normalise(typed)
    agree = [i for i, t in enumerate(takes) if t and asr.word_errors(typed, t) == 0]
    need = (len(takes) + 1) // 2
    if len(agree) >= need:
        refs = [typed] + [takes[i] for i in agree]
        return list(dict.fromkeys(refs)), [i for i in range(len(takes)) if i not in agree]

    clusters = [[j for j, u in enumerate(takes) if u and asr.word_errors(t, u) == 0]
                for t in takes]
    best = max(clusters, key=len)
    if len(best) < need:
        heard = "; ".join(f'take {i + 1}: "{t.lower() or "(nothing)"}"' for i, t in enumerate(takes))
        raise EnrollmentError(
            f"Your takes were heard as different words each time ({heard}). "
            "Record again, saying the phrase the same way each time.")
    refs = list(dict.fromkeys(takes[j] for j in best))
    return refs, [i for i in range(len(takes)) if i not in best]


class PhraseStore:
    def __init__(self, path: Path = STORE_FILE):
        self.path = path
        raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.data = {k: v for k, v in raw.items() if v.get("schema") == SCHEMA}

    def save(self):
        self.path.parent.mkdir(exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1, ensure_ascii=False), encoding="utf-8")

    def put(self, phrase: str, entry: dict):
        self.data[phrase] = entry
        self.save()

    def delete(self, phrase: str):
        self.data.pop(phrase, None)
        self.save()


class KWSEngine:
    def __init__(self, verify_speaker: bool = True, store: PhraseStore | None = None):
        self.store = store or PhraseStore()
        self.verify_speaker = verify_speaker

    def warm(self) -> dict:
        """Load both models now so the first thing the user says is not slow."""
        t = time.perf_counter()
        asr.transcribe(np.zeros(SR, np.float32), "en")  # loads Whisper
        spk.embed(np.zeros(SR, np.float32))
        return {"warmup_ms": round((time.perf_counter() - t) * 1000, 1),
                "asr_model": asr.model_name, "asr_device": asr.device}

    # -- enrollment ---------------------------------------------------------
    def enroll(self, phrase: str, wavs: list[np.ndarray], mic_id: str | None = None,
               heard: list[tuple[str, str]] | None = None) -> dict:
        """3-10 takes of the phrase -> stored profile.

        `heard` = (transcript, language) per take when the caller already
        transcribed them (the /record path does, to show the user each take).
        """
        phrase = " ".join(phrase.split())
        if not phrase:
            raise EnrollmentError("Type the phrase you are going to say.")
        if not MIN_TAKES <= len(wavs) <= MAX_TAKES:
            raise EnrollmentError(f"Record {MIN_TAKES}-{MAX_TAKES} takes (got {len(wavs)}).")
        clean = [preprocess_var(y) for y in wavs]

        # One language for the phrase, by majority, so every take -- and every
        # later utterance -- is transcribed the same way.
        langs = [h[1] for h in heard] if heard else [asr.detect_language(c) for c in clean]
        language = Counter(langs).most_common(1)[0][0]
        takes = [h[0] if h and h[1] == language else asr.transcribe(c, language)[0]
                 for h, c in zip(heard or [None] * len(clean), clean)]

        refs, misheard = build_references(phrase, takes)

        vecs = [spk.embed(c) for c in clean]
        thr, loo = spk.calibrate(vecs)
        durations = [len(c) / SR for c in clean]

        similar = [p for p, v in self.store.data.items()
                   if p != phrase and any(asr.word_errors(a, b) <= 1
                                          for a in refs for b in v["references"])]
        self.store.put(phrase, {
            "schema": SCHEMA, "text": phrase, "language": language,
            "references": refs, "takes": takes, "misheard": misheard,
            "speaker_vector": [round(float(x), 6) for x in spk.centroid(vecs)],
            "speaker_threshold": thr, "speaker_consistency": loo,
            "duration_mean": round(float(np.mean(durations)), 3),
            "duration_std": round(float(np.std(durations)), 3),
            "n_samples": len(wavs), "mic_id": mic_id, "created": _now(),
            "asr_model": asr.model_name,
        })
        return {"keyword": phrase, "language": language, "transcripts": takes,
                "references": refs, "misheard": misheard,
                "speaker_threshold": thr, "speaker_consistency": loo,
                "durations": [round(d, 3) for d in durations], "similar_to": similar}

    def enroll_files(self, phrase: str, paths: list[str], **kw) -> dict:
        return self.enroll(phrase, [load_wav(p) for p in paths], **kw)

    # -- detection ----------------------------------------------------------
    def match(self, y: np.ndarray) -> dict:
        t0 = time.perf_counter()
        clean = preprocess_var(y)
        dur = len(clean) / SR
        phrases = self.store.data
        res = {"status": "rejected_unknown", "keyword": None, "best_match": None,
               "transcript": None, "language": None, "asr_logprob": None,
               "reason": None, "explanation": None,
               "speaker_score": None, "speaker_threshold": None,
               "duration_s": round(dur, 3), "expected_duration_s": None}

        def done(**kw):
            res.update(kw)
            res["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            res["timestamp"] = _now()
            return res

        if not phrases:
            return done(status="no_keywords")

        allowed = [p for p, v in phrases.items()
                   if v["duration_mean"] * LENGTH_RANGE[0] - LENGTH_SLACK_S
                   <= dur <= v["duration_mean"] * LENGTH_RANGE[1] + LENGTH_SLACK_S]
        if not allowed:
            near = min(phrases, key=lambda p: abs(phrases[p]["duration_mean"] - dur))
            return done(reason="length", best_match=near,
                        expected_duration_s=phrases[near]["duration_mean"],
                        explanation=f"{dur:.1f} s is far from the {phrases[near]['duration_mean']:.1f} s phrase")

        decoded = {lang: asr.transcribe(clean, lang)
                   for lang in {phrases[p]["language"] for p in allowed}}
        heard = {lang: d[0] for lang, d in decoded.items()}

        def errors(p):
            return min(asr.word_errors(r, heard[phrases[p]["language"]])
                       for r in phrases[p]["references"])

        closest = min(allowed, key=errors)
        text = heard[phrases[closest]["language"]]
        res.update(best_match=closest, transcript=text, language=phrases[closest]["language"],
                   expected_duration_s=phrases[closest]["duration_mean"],
                   asr_logprob=decoded[phrases[closest]["language"]][2])
        if not text:
            return done(reason="no_words", explanation="no words were heard")

        hits = [p for p in allowed if asr.matches(heard[phrases[p]["language"]], phrases[p]["references"])]
        if not hits:
            ref = min(phrases[closest]["references"], key=lambda r: asr.word_errors(r, text))
            return done(reason="words", explanation=asr.explain(ref, text))
        if len(hits) > 1:
            exact = [p for p in hits if asr.normalise(p) == heard[phrases[p]["language"]]]
            if len(exact) != 1:
                return done(status="rejected_ambiguous", best_match=hits[0],
                            explanation="matches more than one enrolled phrase: " +
                                        " / ".join(f'"{p}"' for p in hits))
            hits = exact
        kw = hits[0]
        p = phrases[kw]
        res.update(best_match=kw, transcript=heard[p["language"]], language=p["language"],
                   expected_duration_s=p["duration_mean"])

        if self.verify_speaker:
            score = spk.similarity(spk.embed(clean), p["speaker_vector"])
            res.update(speaker_score=round(score, 3), speaker_threshold=p["speaker_threshold"])
            if score < p["speaker_threshold"]:
                return done(status="rejected_speaker", reason="voice",
                            explanation="right words, different voice")
        return done(status="detected", keyword=kw, explanation="right words" +
                    (", right voice" if self.verify_speaker else ""))


def surfaced(res: dict) -> bool:
    """Which live results go to the dashboard.

    Every decision about actual words is shown -- including rejections, so the
    screen always answers "what did it hear, and why no?". Utterances filtered
    on length alone, or with no words in them, are not: in a live room that is
    most coughs, chair scrapes and background noise.
    """
    return (res.get("status") in ("detected", "rejected_speaker", "rejected_ambiguous")
            or (res.get("status") == "rejected_unknown" and res.get("reason") == "words"
                and (res.get("asr_logprob") or 0) >= asr.NOISE_LOGPROB))


def _device_rate(device) -> int:
    import sounddevice as sd
    try:
        return int(sd.query_devices(mic.resolve_device(device), "input")["default_samplerate"])
    except Exception:
        return SR


def record_take(device=None, timeout_s: float = 8.0, on_progress=None) -> np.ndarray:
    """Capture ONE spoken utterance from the microphone -> 16 kHz waveform.

    This is how enrollment takes are recorded: the same device, native capture
    rate, endpointer and resampler as the live listener, so the phrase profile
    and the live audio it is compared against have been through identical
    processing. (Enrolling through the browser's microphone path and detecting
    through Windows' was a measured source of mismatch in the previous version.)

    on_progress(state, level) is called with state "calibrating", "listening",
    "speech" and finally "done", and level = the RMS of the latest frame.
    """
    import sounddevice as sd
    native = _device_rate(device)
    ep = Endpointer(native, max_utterance_s=MAX_UTTERANCE_S)
    q: queue.Queue = queue.Queue()
    report = on_progress or (lambda state, level: None)

    with sd.InputStream(samplerate=native, channels=1, blocksize=ep.frame,
                        device=mic.resolve_device(device),
                        callback=lambda d, f, t, s: q.put(d[:, 0].copy())):
        primed, last = 0, 0.0
        while primed < native * 1.2:          # > endpointer warm-up + priming
            chunk = q.get(timeout=3)
            ep.push(chunk)
            primed += len(chunk)
            if time.time() - last > 0.1:
                report("calibrating", float(np.sqrt(np.mean(chunk ** 2))))
                last = time.time()
        report("listening", 0.0)
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                chunk = q.get(timeout=0.5)
            except queue.Empty:
                continue
            utts = ep.push(chunk)
            if time.time() - last > 0.1:
                report("speech" if ep._in_speech else "listening",
                       float(np.sqrt(np.mean(chunk ** 2))))
                last = time.time()
            if utts:
                report("done", 0.0)
                return resample_to_sr(utts[0], native)
        utt = ep.flush()
        report("done", 0.0)
        if utt is None:
            raise TimeoutError("Didn't hear anything. Speak a little louder or closer, then try again.")
        return resample_to_sr(utt, native)


class StreamListener:
    """Continuous listening: endpoint utterances, match each one, report results."""

    def __init__(self, engine: KWSEngine, on_event, device: int | None = None, **vad_kwargs):
        self.engine = engine
        self.on_event = on_event
        self.device = device
        self.vad_kwargs = {"max_utterance_s": MAX_UTTERANCE_S} | vad_kwargs
        self.capture_sr = None
        self._stop = threading.Event()
        self._thread = None
        self.running = False

    def start(self):
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self.running = True

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        self.running = False

    def _run(self):
        import sounddevice as sd
        native = _device_rate(self.device)
        self.capture_sr = native
        ep = Endpointer(native, **self.vad_kwargs)
        q: queue.Queue = queue.Queue()

        try:
            with sd.InputStream(samplerate=native, channels=1, blocksize=ep.frame,
                                device=mic.resolve_device(self.device),
                                callback=lambda d, f, t, s: q.put(d[:, 0].copy())):
                # 1.5 s of room: primes the endpointer's noise floor before it arms
                primed = 0
                while primed < native * 1.5 and not self._stop.is_set():
                    try:
                        chunk = q.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    ep.push(chunk)
                    primed += len(chunk)
                if self._stop.is_set():
                    return
                self.on_event({"listener": "armed"})

                last_fire_end = 0.0
                while not self._stop.is_set():
                    try:
                        chunk = q.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    for utt in ep.push(chunk):
                        end_t = time.time()
                        if end_t - last_fire_end < COOLDOWN_SECONDS:
                            continue
                        # one bad utterance must not end live detection
                        try:
                            res = self.engine.match(resample_to_sr(utt, native))
                            if res.get("status") == "detected":
                                last_fire_end = end_t
                            if surfaced(res):
                                self.on_event(res)
                        except Exception:
                            traceback.print_exc()
        except Exception as e:           # device vanished, permission denied, ...
            traceback.print_exc()
            self.on_event({"listener": "error", "message": str(e)})
        finally:
            self.running = False


if __name__ == "__main__":
    # decision logic without a microphone; models are real
    import tempfile
    assert build_references("Can you pass me the bottle",
                            ["CAN YOU PASS ME THE BOTTLE"] * 4 + ["CAN YOU PASS ME THE BORDER"]) == \
        (["CAN YOU PASS ME THE BOTTLE"], [4])
    refs, bad = build_references("Kaise hein aaplog", ["कैसे हैं आप लोग"] * 4 + ["कैसे हो"])
    assert refs == ["कैसे हैं आप लोग"] and bad == [4], (refs, bad)
    try:
        build_references("hello", ["A B", "C D", "E F"])
        raise AssertionError("inconsistent takes must be refused")
    except EnrollmentError:
        pass

    eng = KWSEngine(store=PhraseStore(Path(tempfile.mkdtemp()) / "p.json"))
    assert eng.match(np.zeros(SR, np.float32))["status"] == "no_keywords"
    json.dumps(eng.match(np.zeros(SR, np.float32)), allow_nan=False)

    long_res = {"status": "rejected_unknown", "reason": "length"}
    assert not surfaced(long_res) and surfaced({"status": "rejected_unknown", "reason": "words"})
    assert not surfaced({"status": "rejected_unknown", "reason": "words", "asr_logprob": -1.2})
    assert surfaced({"status": "detected"}) and surfaced({"status": "rejected_speaker"})
    print("engine.py self-check OK")
