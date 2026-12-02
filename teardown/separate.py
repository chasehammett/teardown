"""Stem separation with Demucs (htdemucs_6s: drums, bass, vocals, guitar, piano, other).

Falls back to a harmonic/percussive split when Demucs or PyTorch is not installed.
"""
from __future__ import annotations

import logging
from typing import Callable, Dict

import numpy as np

from . import audio as A

log = logging.getLogger(__name__)

STEM_ORDER = ["drums", "bass", "vocals", "guitar", "piano", "other"]


def demucs_available() -> bool:
    try:
        import demucs  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def _device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def separate(mix: np.ndarray, model_name: str = "htdemucs_6s",
             progress: Callable[[float], None] | None = None) -> Dict[str, np.ndarray]:
    """mix: (2, n) at 44.1k. Returns {stem: (2, n)}."""
    if not demucs_available():
        log.warning("Demucs not installed, using HPSS fallback (drums vs. everything else)")
        return hpss_fallback(mix)

    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model(model_name)
    model.eval()
    wav = torch.from_numpy(mix.copy())
    if model.samplerate != A.SR:
        import torchaudio.functional as F
        wav = F.resample(wav, A.SR, model.samplerate)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav = (wav - mean) / std

    device = _device()

    # Demucs reports chunk progress through tqdm; wrap it to feed our progress callback.
    import demucs.apply as dapply

    class _Prog:
        def __init__(self, it, **kw):
            self.it = list(it)

        def __iter__(self):
            n = len(self.it)
            for i, x in enumerate(self.it):
                yield x
                if progress:
                    progress((i + 1) / n)

    def run(dev):
        orig = dapply.tqdm.tqdm
        dapply.tqdm.tqdm = _Prog
        try:
            with torch.no_grad():
                return apply_model(model, wav[None], device=dev, shifts=1, split=True,
                                   overlap=0.25, progress=True)[0]
        finally:
            dapply.tqdm.tqdm = orig

    try:
        out = run(device)
    except Exception as e:  # MPS occasionally lacks an op; retry on CPU
        if device == "cpu":
            raise
        log.warning("Demucs on %s failed (%s), retrying on CPU", device, e)
        out = run("cpu")
    out = out * std + mean
    if model.samplerate != A.SR:
        import torchaudio.functional as F
        out = F.resample(out, model.samplerate, A.SR)
    stems = {}
    n = mix.shape[1]
    for i, name in enumerate(model.sources):
        s = out[i].cpu().numpy().astype(np.float32)
        if s.shape[1] < n:
            s = np.pad(s, ((0, 0), (0, n - s.shape[1])))
        stems[name] = s[:, :n]
    if progress:
        progress(1.0)
    return stems


def hpss_fallback(mix: np.ndarray) -> Dict[str, np.ndarray]:
    import librosa
    out_h, out_p = [], []
    for ch in mix:
        D = librosa.stft(ch)
        H, P = librosa.decompose.hpss(D, margin=2.0)
        out_h.append(librosa.istft(H, length=len(ch)))
        out_p.append(librosa.istft(P, length=len(ch)))
    return {"drums": np.array(out_p, dtype=np.float32), "other": np.array(out_h, dtype=np.float32)}
