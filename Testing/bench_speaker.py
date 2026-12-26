"""Speaker verification head-to-head: GE2E (Resemblyzer, the old model) vs ECAPA-TDNN.

Text-dependent, like the product: every speaker says the SAME word. For each
target speaker, 5 takes form the enrollment centroid; the target's remaining takes
are genuine trials, other speakers saying the same word are impostor trials.
Reports raw-cosine EER -- lower is better -- on ~1 s utterances, the hard case.
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "AI_Model"))
from audio import load_wav, preprocess_var

D = ROOT / "Datasets" / "SpeechCommands" / "speech_commands_v0.02"
WORDS, N_TARGETS, N_ENROLL, N_IMP = ["backward", "learn", "forward"], 12, 5, 30


def eer(gen, imp):
    s = np.r_[gen, imp]; y = np.r_[np.ones(len(gen)), np.zeros(len(imp))]
    best = 1.0
    for t in np.unique(s):
        far, frr = (imp >= t).mean(), (gen < t).mean()
        best = min(best, max(far, frr))
    return best


def ge2e():
    from resemblyzer import VoiceEncoder
    enc = VoiceEncoder("cpu", verbose=False)
    return lambda y: enc.embed_utterance(y)


def ecapa():
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    enc = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                         savedir=str(ROOT / "AI_Model" / "pretrained" / "ecapa"),
                                         run_opts={"device": "cpu"}, local_strategy=LocalStrategy.COPY)
    def f(y):
        with torch.inference_mode():
            e = enc.encode_batch(torch.from_numpy(y)[None]).squeeze().numpy()
        return e / np.linalg.norm(e)
    return f


_num = [a for a in sys.argv[1:] if not a.startswith('--')]
SNR_DB = float(_num[0]) if _num else None
NOISE = load_wav(str(D / "_background_noise_" / "doing_the_dishes.wav"))
cache = {}
def wav(p, enroll=False):
    """Test trials get room noise at SNR_DB; enrollment stays clean -- enroll in
    a quiet room, use it in a noisy one, which is the realistic failure."""
    key = (p, enroll)
    if key not in cache:
        y = load_wav(str(p)).astype(np.float32)
        if SNR_DB is not None and not enroll:
            off = hash(str(p)) % (len(NOISE) - len(y))
            n = NOISE[off:off + len(y)]
            ps, pn = np.mean(y ** 2) + 1e-12, np.mean(n ** 2) + 1e-12
            y = y + n * np.sqrt(ps / (pn * 10 ** (SNR_DB / 10)))
        cache[key] = preprocess_var(y)
    return cache[key]


for name, make in ((("ECAPA (new)", ecapa),) if "--ecapa" in sys.argv else (("GE2E  (old)", ge2e), ("ECAPA (new)", ecapa))):
    embed = make()
    gen_all, imp_all = [], []
    for w in WORDS:
        by = defaultdict(list)
        for f in sorted((D / w).glob("*.wav")):
            by[f.name.split("_")[0]].append(f)
        targets = [s for s in sorted(by) if len(by[s]) >= N_ENROLL + 2][:N_TARGETS]
        others = [s for s in sorted(by) if s not in targets][:N_IMP]
        imp_emb = [embed(wav(by[s][0])) for s in others]
        for s in targets:
            c = np.mean([embed(wav(f, enroll=True)) for f in by[s][:N_ENROLL]], 0)
            c /= np.linalg.norm(c)
            gen_all += [float(c @ embed(wav(f))) for f in by[s][N_ENROLL:]]
            imp_all += [float(c @ e) for e in imp_emb]
    g, i = np.array(gen_all), np.array(imp_all)
    if "ECAPA" in name:   # THRESHOLD SWEEP
        for t in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
            print(f"      thr {t:.2f}: FAR {(i >= t).mean():.3%} ({(i >= t).sum()}/{len(i)})  "
                  f"FRR {(g < t).mean():.3%} ({(g < t).sum()}/{len(g)})")
        print(f"      impostor max {i.max():.3f}  p99 {np.percentile(i, 99):.3f} | "
              f"genuine min {g.min():.3f}  p5 {np.percentile(g, 5):.3f}")
    print(f"[{SNR_DB} dB] {name}  EER {eer(g, i):.3%}   genuine n={len(g)} mean {g.mean():.3f}   "
          f"impostor n={len(i)} mean {i.mean():.3f}")
