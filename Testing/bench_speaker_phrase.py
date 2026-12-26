"""ECAPA voice threshold on PHRASE-length utterances (~2 s, two words), many speakers.

Each speaker's i-th "backward" + i-th "forward" take form their i-th phrase. 5 phrases
enroll; the rest are genuine trials; other speakers' phrases are impostor trials
(same text -- a stranger saying your exact phrase). Clean, and at 10 dB room noise
with a clean enrollment. Also reports the enrollment's own leave-one-out scores,
which is what an automatic per-user threshold has to be derived from.
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "AI_Model"))
from audio import load_wav, preprocess_var
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

D = ROOT / "Datasets" / "SpeechCommands" / "speech_commands_v0.02"
enc = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                     savedir=str(ROOT / "AI_Model" / "pretrained" / "ecapa"),
                                     run_opts={"device": "cpu"}, local_strategy=LocalStrategy.COPY)
NOISE = load_wav(str(D / "_background_noise_" / "doing_the_dishes.wav"))


def embed(y):
    with torch.inference_mode():
        e = enc.encode_batch(torch.from_numpy(y)[None]).squeeze().numpy()
    return e / np.linalg.norm(e)


def noisy(y, snr, seed):
    off = seed % (len(NOISE) - len(y))
    n = NOISE[off:off + len(y)]
    return y + n * np.sqrt((np.mean(y ** 2) + 1e-12) / ((np.mean(n ** 2) + 1e-12) * 10 ** (snr / 10)))


a, b = defaultdict(list), defaultdict(list)
for w, d in (("backward", a), ("forward", b)):
    for f in sorted((D / w).glob("*.wav")):
        d[f.name.split("_")[0]].append(f)
targets = [s for s in sorted(a) if s in b and min(len(a[s]), len(b[s])) >= 6][:20]
pool = [s for s in sorted(a) if s in b and s not in targets][:60]
print(f"targets (>=6 takes of both words): {len(targets)} | impostor speakers: {len(pool)}")


def phrase(s, i):
    return np.concatenate([load_wav(str(a[s][i])), load_wav(str(b[s][i]))]).astype(np.float32)


for snr in (None, 10):
    gen, imp, loo_min = [], [], []
    imp_emb = [embed(preprocess_var(phrase(s, 0) if snr is None else noisy(phrase(s, 0), snr, 7)))
               for s in pool]
    for s in targets:
        E = [embed(preprocess_var(phrase(s, i))) for i in range(5)]
        c = np.mean(E, 0); c /= np.linalg.norm(c)
        loo = []
        for i in range(5):
            o = np.mean([E[j] for j in range(5) if j != i], 0); o /= np.linalg.norm(o)
            loo.append(float(E[i] @ o))
        loo_min.append(min(loo))
        n_ok = min(len(a[s]), len(b[s]))
        for i in range(5, n_ok):
            y = phrase(s, i)
            gen.append(float(c @ embed(preprocess_var(y if snr is None else noisy(y, snr, i)))))
        imp += [float(c @ e) for e in imp_emb]
    g, im = np.array(gen), np.array(imp)
    print(f"\n[{'clean' if snr is None else f'{snr} dB'}] genuine n={len(g)} mean {g.mean():.3f} min {g.min():.3f} | "
          f"impostor n={len(im)} mean {im.mean():.3f} max {im.max():.3f}")
    print(f"   enrollment leave-one-out min: median {np.median(loo_min):.3f}  range {min(loo_min):.3f}-{max(loo_min):.3f}")
    for t in (0.25, 0.30, 0.35, 0.40, 0.45):
        print(f"   thr {t:.2f}: FAR {(im >= t).mean():6.2%} ({(im >= t).sum():2d}/{len(im)})  "
              f"FRR {(g < t).mean():6.2%} ({(g < t).sum():2d}/{len(g)})")
