# Few-Shot Phrase Spotting — Your Words, Your Voice

Teach the laptop a phrase in a few takes. From then on it listens, and fires only
when **those exact words** are spoken **in your voice**. Everything runs on the
laptop — no cloud.

## Set up (once)

Needs Windows 10/11, a microphone, and:

- [Python 3.12](https://www.python.org/downloads/)
- [Node.js](https://nodejs.org/) 20.19+ or 22.12+
- [MongoDB Community Server](https://www.mongodb.com/try/download/community), installed as a Windows service (the installer's default)
- Optional: an NVIDIA GPU. Without one, a smaller Whisper model runs on the CPU.

```powershell
git clone https://github.com/SHAMIMxTITAN/FewShotKWS-Final.git
cd FewShotKWS-Final

py -3.12 -m venv AI_Model\.venv
AI_Model\.venv\Scripts\python.exe -m pip install -r AI_Model\requirements.txt

npm ci --prefix Backend
npm ci --prefix Frontend

# downloads the speech and voice models (up to about 2 GB, once) and checks them
AI_Model\.venv\Scripts\python.exe AI_Model\engine.py
```

After that everything runs offline.

## Start it

Double-click **`START.bat`**. It starts every service, waits until they answer,
and opens the dashboard at http://localhost:5173.

1. Type your phrase and record 5 takes. Each take shows what was heard.
2. Press **Enroll phrase**.
3. Press **Start listening** and say it. Every decision appears with what was
   heard and why.

## How it decides

```
microphone -> endpointer (one utterance at a time)
           -> Whisper: what words were said?           must match word for word
           -> ECAPA:   whose voice is it?              must match your takes
           -> Detected | Different words | Wrong voice
```

- **Exact words.** One extra, missing or different word is a rejection:
  "can you **please** pass me the bottle" does not fire "can you pass me the
  bottle". The only tolerance is spelling noise in the transcript (BOTTEL/BOTTLE).
- **Your voice.** The threshold is set automatically from how consistent your own
  takes were — nothing to tune. For the best result, record your takes in the room
  where you will use it: the threshold adapts to that room.
- **Same microphone path.** Takes are recorded by the service through the same
  microphone, endpointer and resampler as live listening.
- **Any language.** Whisper is multilingual; the phrase's language is fixed at
  enrollment.

| Part | Model | Where |
|---|---|---|
| Speech to text | Whisper large-v3-turbo (faster-whisper, float16) | NVIDIA GPU, ~0.3 s |
| … fallback | Whisper base (int8) | CPU, ~1.5 s |
| Voice | ECAPA-TDNN (SpeechBrain, VoxCeleb) | CPU, ~0.2 s |

## Measured

| Test | Result |
|---|---|
| Synthetic voices, `Testing/test_system.py` — phrase with room noise to 10 dB | 20/20 detected |
| … 8 one-word-off near-misses × 5 speeds | 40/40 rejected |
| … exact phrase, different voice | 5/5 rejected |
| … unrelated sentences incl. "close the door" vs "open the door" | 15/15 rejected |
| Real voices, `Testing/test_real_voices.py` — near-misses | 10/10 rejected |
| … wrong voice saying the exact phrase | 29/30 rejected (the 1 was against a poor enrollment, score 0.427 vs 0.40) |
| … genuine | 14/16 (both misses: one speaker Whisper could not understand) |
| Voice model under room noise, `bench_speaker.py`, EER 20 / 10 / 5 dB | ECAPA 2.2 / 6.3 / 9.2 % vs GE2E 4.2 / 12.5 / 21.8 % |

## Layout

| Folder | Contents |
|---|---|
| `AI_Model/` | `asr.py` (Whisper + word matching), `speaker.py` (ECAPA), `engine.py` (enroll, match, listener), `service.py` (FastAPI :8001), `vad.py`, `audio.py`, `mic.py` |
| `Frontend/` | React 19 + Vite dashboard (:5173) |
| `Backend/` | Node + Express + MongoDB (:5000): detection log, analytics, actions |
| `Testing/` | system tests and benchmarks; `make_tts.ps1` regenerates the synthetic voices |
| `Embeddings/` | your enrolled phrases (`phrases.json`) — stays on this machine |
| `Deployment/` | `START.ps1` (what `START.bat` runs) |

## Tests

`test_real_voices.py` and the `bench_*` scripts need Google's
[Speech Commands v0.02](http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz)
unpacked to `Datasets\SpeechCommands\speech_commands_v0.02`. The rest run without it.

```powershell
AI_Model\.venv\Scripts\python.exe AI_Model\asr.py          # word matching + model check
AI_Model\.venv\Scripts\python.exe AI_Model\engine.py
powershell -File Testing\make_tts.ps1                       # once
AI_Model\.venv\Scripts\python.exe Testing\test_system.py
AI_Model\.venv\Scripts\python.exe Testing\test_real_voices.py   # needs Datasets\
```
