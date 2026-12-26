"""FastAPI AI service.

  uvicorn service:app --port 8001 --host 127.0.0.1

Enrollment:  POST /record (repeat 3-10x) -> POST /enroll with the take ids
Detection:   POST /listen/start, results arrive on GET /events (SSE)
Also:        /health, /keywords, DELETE /keywords/{phrase}, /match (one file),
             /devices, /settings/speaker_verification

/events carries three kinds of message: detection results (they have a
"status"), recording progress ({"record": state, "level": rms}) and listener
state ({"listener": "armed" | "error"}). The Node backend persists only the
first kind.
"""
import asyncio
import io
import json
import threading
import time
import uuid
from collections import deque

import librosa
import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

import asr
import mic
from audio import SR, preprocess_var
from engine import (MAX_TAKES, EnrollmentError, KWSEngine, StreamListener,
                    record_take)

app = FastAPI(title="Phrase Spotting AI Service")
# Dashboard only: with "*", any website open in the browser could record from the
# microphone and read the transcript.
app.add_middleware(CORSMiddleware,
                   allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])
engine: KWSEngine | None = None
listener: StreamListener | None = None
subscribers: list[asyncio.Queue] = []
recent_events: deque = deque(maxlen=200)
loop: asyncio.AbstractEventLoop | None = None
start_time = time.time()
warm: dict = {}

# Takes recorded but not yet enrolled. Small and short-lived: a take is only
# useful for the enrollment it was recorded for.
takes: dict[str, dict] = {}
takes_lock = threading.Lock()
TAKE_TTL_S = 15 * 60
recording = threading.Lock()      # one microphone recording at a time

BULK_FIELDS = ("speaker_vector",)


@app.on_event("startup")
async def startup():
    global engine, loop, warm
    loop = asyncio.get_running_loop()
    engine = KWSEngine(verify_speaker=bool(mic.load_profile().get("speaker_verification", True)))
    warm = await asyncio.to_thread(engine.warm)
    print(f"models warm: {warm}")


def publish(event: dict):  # called from worker threads
    if "status" in event:
        recent_events.appendleft(event)

    def _push():
        for q in subscribers:
            q.put_nowait(event)
    loop.call_soon_threadsafe(_push)


def read_upload(f: UploadFile) -> np.ndarray:
    try:
        y, sr = sf.read(io.BytesIO(f.file.read()), dtype="float32", always_2d=True)
    except Exception as exc:
        raise HTTPException(400, "not a readable audio file") from exc
    y = y[:, 0]
    return librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y


@app.get("/health")
def health():
    return {
        "status": "ok",
        "listening": bool(listener and listener.running),
        "keywords": len(engine.store.data),
        "speaker_verification": engine.verify_speaker,
        "asr_model": warm.get("asr_model"), "asr_device": warm.get("asr_device"),
        "speaker_model": "ECAPA-TDNN",
        "mic": mic.device_name(mic.resolve_device()),
        "capture_sr": listener.capture_sr if listener else None,
        "models_warm": bool(warm),
        "warmup_ms": warm.get("warmup_ms"),
        "uptime_s": round(time.time() - start_time, 1),
    }


@app.post("/settings/speaker_verification")
def set_speaker_verification(enabled: bool = Form(...)):
    """Require the owner's voice, or accept anyone who says the exact words."""
    engine.verify_speaker = bool(enabled)
    mic.save_profile(speaker_verification=bool(enabled))
    return {"speaker_verification": engine.verify_speaker}


@app.get("/devices")
def devices():
    return {"devices": mic.list_devices(), "profile": mic.load_profile()}


@app.post("/devices/select")
def select_device(index: int = Form(...)):
    if index not in {d["index"] for d in mic.list_devices()}:
        raise HTTPException(400, f"no input device with index {index}")
    if listener and listener.running:
        raise HTTPException(409, "stop listening before changing the microphone")
    p = mic.save_profile(device_index=index, device_name=mic.device_name(index))
    return {"device_index": index, "device_name": p["device_name"]}


# -- enrollment -------------------------------------------------------------

@app.post("/record")
def record():
    """Record one take from the microphone and say what was heard.

    Blocks until the speaker stops (or 8 s of silence); progress streams on
    /events as {"record": state, "level": rms} so the page can animate.
    """
    if listener and listener.running:
        raise HTTPException(409, "Stop listening before recording a take.")
    if not recording.acquire(blocking=False):
        raise HTTPException(409, "Already recording.")
    try:
        y = record_take(on_progress=lambda s, lvl: publish({"record": s, "level": round(lvl, 4)}))
    except TimeoutError as e:           # NOT 408: browsers silently retry a 408
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(500, f"Microphone error: {e}")
    finally:
        recording.release()

    text, language, _ = asr.transcribe(preprocess_var(y))
    peak = float(np.abs(y).max()) if len(y) else 0.0
    take_id = uuid.uuid4().hex[:12]
    now = time.time()
    with takes_lock:
        for k in [k for k, v in takes.items() if now - v["t"] > TAKE_TTL_S]:
            del takes[k]
        takes[take_id] = {"y": y, "text": text, "language": language, "t": now}
    return {"take_id": take_id, "duration": round(len(preprocess_var(y)) / SR, 3),
            "peak": round(peak, 3), "clipped": peak >= 0.99, "quiet": peak < 0.05,
            "transcript": text, "language": language}


@app.post("/test")
def test_once():
    """Record one utterance and decide on it exactly as live listening would.
    Nothing is stored and no action fires -- a rehearsal for the demo."""
    if listener and listener.running:
        raise HTTPException(409, "Stop listening before testing.")
    if not recording.acquire(blocking=False):
        raise HTTPException(409, "Already recording.")
    try:
        y = record_take(on_progress=lambda s, lvl: publish({"record": s, "level": round(lvl, 4)}))
    except TimeoutError as e:           # NOT 408: browsers silently retry a 408
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(500, f"Microphone error: {e}")
    finally:
        recording.release()
    return engine.match(y)


@app.delete("/takes/{take_id}")
def drop_take(take_id: str):
    with takes_lock:
        takes.pop(take_id, None)
    return {"dropped": take_id}


@app.post("/enroll")
def enroll(keyword: str = Form(...), take_ids: list[str] = Form(None),
           files: list[UploadFile] = File(None), mic_id: str = Form(None)):
    """Create (or replace) a phrase from recorded take ids, or from WAV uploads."""
    if take_ids:
        with takes_lock:
            missing = [t for t in take_ids if t not in takes]
            if missing:
                raise HTTPException(410, "Some takes expired. Record them again.")
            chosen = [takes[t] for t in take_ids]
        wavs = [c["y"] for c in chosen]
        heard = [(c["text"], c["language"]) for c in chosen]
        mic_id = mic_id or mic.mic_id()
    elif files:
        wavs, heard = [read_upload(f) for f in files], None
        mic_id = mic_id or "upload"
    else:
        raise HTTPException(400, "send take_ids from /record, or WAV files")
    if len(wavs) > MAX_TAKES:
        raise HTTPException(400, f"at most {MAX_TAKES} takes")
    try:
        info = engine.enroll(keyword, wavs, mic_id=mic_id, heard=heard)
    except EnrollmentError as e:
        raise HTTPException(422, str(e))
    with takes_lock:
        for t in take_ids or []:
            takes.pop(t, None)
    return info


@app.get("/keywords")
def keywords():
    return {k: {kk: vv for kk, vv in v.items() if kk not in BULK_FIELDS}
            for k, v in engine.store.data.items()}


@app.delete("/keywords/{keyword}")
def delete_keyword(keyword: str):
    if keyword not in engine.store.data:
        raise HTTPException(404, "unknown phrase")
    engine.store.delete(keyword)
    return {"deleted": keyword}


# -- detection --------------------------------------------------------------

@app.post("/match")
def match(file: UploadFile = File(...)):
    """One recording in, one decision out -- the same decision live listening makes."""
    return engine.match(read_upload(file))


@app.post("/listen/start")
def listen_start(device: int = Form(None)):
    global listener
    if listener and listener.running:
        return {"listening": True}
    if not recording.acquire(blocking=False):
        raise HTTPException(409, "A take is being recorded.")
    recording.release()
    d = mic.resolve_device(device)
    listener = StreamListener(engine, publish, device=d,
                              gate_mult=mic.load_profile().get("gate_mult", 3.0))
    listener.start()
    return {"listening": True, "device": mic.device_name(d)}


@app.post("/listen/stop")
def listen_stop():
    global listener
    if listener:
        listener.stop()
        listener = None
    return {"listening": False}


@app.get("/listen/status")
def listen_status():
    return {"listening": bool(listener and listener.running),
            "recent_events": list(recent_events)[:20]}


@app.get("/events")
async def events():
    q: asyncio.Queue = asyncio.Queue()
    subscribers.append(q)

    async def gen():
        try:
            yield "data: " + json.dumps({"status": "connected"}) + "\n\n"
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15)
                    yield "data: " + json.dumps(ev, ensure_ascii=False) + "\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            subscribers.remove(q)

    return StreamingResponse(gen(), media_type="text/event-stream")
