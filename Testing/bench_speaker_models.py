"""Voice models head-to-head on phrase-length, text-dependent trials.

ECAPA-TDNN (current) vs WeSpeaker ResNet34-LM vs WeSpeaker ResNet293-LM, and
ECAPA+ResNet293 fused. Three conditions:
  clean      - as recorded
  noise10    - trials with room noise at 10 dB, clean enrollment
  laptop     - EVERY clip (enrollment, owner, strangers) through the same
               simulated laptop mic: band-limited 250-4500 Hz, a room echo and
               20 dB room noise. A shared channel pulls different people
               together -- the failure seen live.
Reports EER and the worst-case gap (lowest owner score - highest stranger score).
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import scipy.signal as sig
import torch
import torchaudio.compliance.kaldi as kaldi

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "AI_Model"))
from audio import load_wav, preprocess_var
import speaker as ecapa

D = ROOT / "Datasets" / "SpeechCommands" / "speech_commands_v0.02"
NOISE = load_wav(str(D / "_background_noise_" / "doing_the_dishes.wav"))
rng = np.random.default_rng(0)
RIR = (rng.standard_normal(int(16000 * 0.25)) * np.exp(-np.arange(int(16000 * 0.25)) / 1600)).astype(np.float32)
RIR[0] = 1.0
BAND = sig.butter(4, [250, 4500], btype="band", fs=16000, output="sos")


def wespeaker(name):
    s = ort.InferenceSession(str(ROOT / "AI_Model" / "pretrained" / "wespeaker" / name),
                             providers=["CPUExecutionProvider"])
    def f(y):
        feats = kaldi.fbank(torch.from_numpy(y)[None] * 32768, num_mel_bins=80, frame_length=25,
                            frame_shift=10, dither=0.0, sample_frequency=16000, window_type="hamming")
        feats = feats - feats.mean(0, keepdim=True)
        e = s.run(None, {"feats": feats.numpy()[None]})[0][0]
        return e / np.linalg.norm(e)
    return f


def noisy(y, snr, seed):
    off = seed % (len(NOISE) - len(y))
    n = NOISE[off:off + len(y)]
    return y + n * np.sqrt((np.mean(y ** 2) + 1e-12) / ((np.mean(n ** 2) + 1e-12) * 10 ** (snr / 10)))


def laptop(y, seed):
    y = sig.sosfilt(BAND, np.convolve(y, RIR)[:len(y)]).astype(np.float32)
    return noisy(y, 20, seed).astype(np.float32)


a, b = defaultdict(list), defaultdict(list)
for w, d in (("backward", a), ("forward", b)):
    for f in sorted((D / w).glob("*.wav")):
        d[f.name.split("_")[0]].append(f)
targets = [s for s in sorted(a) if s in b and min(len(a[s]), len(b[s])) >= 6][:20]
pool = [s for s in sorted(a) if s in b and s not in targets][:60]


def phrase(s, i):
    return np.concatenate([load_wav(str(a[s][i])), load_wav(str(b[s][i]))]).astype(np.float32)


def eer(g, i):
    best = 1.0
    for t in np.unique(np.r_[g, i]):
        best = min(best, max((i >= t).mean(), (g < t).mean()))
    return best


MODELS = {"ECAPA (now)": ecapa.embed, "ResNet34": wespeaker("voxceleb_resnet34_LM.onnx"),
          "ResNet293": wespeaker("voxceleb_resnet293_LM.onnx")}
COND = {"clean": (lambda y, k: y, lambda y, k: y),
        "noise10": (lambda y, k: y, lambda y, k: noisy(y, 10, k)),
        "laptop": (laptop, laptop)}

for cname, (enr_fx, test_fx) in COND.items():
    scores = {}
    for mname, emb in MODELS.items():
        E = lambda y: emb(preprocess_var(y))
        imp = [E(test_fx(phrase(s, 0), 7 + j)) for j, s in enumerate(pool)]
        g, im = [], []
        for s in targets:
            c = np.mean([E(enr_fx(phrase(s, i), 100 + i)) for i in range(5)], 0)
            c /= np.linalg.norm(c)
            g += [float(c @ E(test_fx(phrase(s, i), i))) for i in range(5, min(len(a[s]), len(b[s])))]
            im += [float(c @ e) for e in imp]
        scores[mname] = (np.array(g), np.array(im))
    ge, ie = scores["ECAPA (now)"]; gr, ir = scores["ResNet293"]
    scores["ECAPA+ResNet293"] = ((ge + gr) / 2, (ie + ir) / 2)
    print(f"\n[{cname}]  genuine n={len(ge)}, stranger n={len(ie)}")
    for mname, (g, im) in scores.items():
        print(f"  {mname:16s} EER {eer(g, im):6.2%}   owner min {g.min():.3f} mean {g.mean():.3f} | "
              f"stranger max {im.max():.3f} mean {im.mean():.3f} | gap {g.min() - im.max():+.3f}")
