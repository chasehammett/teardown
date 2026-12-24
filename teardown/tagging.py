"""Instrument naming: AudioSet-trained Audio Spectrogram Transformer run on each isolated stem.

Model: MIT/ast-finetuned-audioset-10-10-0.4593 (527 AudioSet classes, ~350 MB, downloaded on first use).
Each stem is tagged on its loudest stretches, then per section. Only labels that make sense for that
stem are considered (a bass stem can be an electric bass, upright bass or synth bass, not a trumpet).
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np

from . import audio as A

log = logging.getLogger(__name__)
MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
SR = 16000
WIN = 10.24  # seconds per model window

# AudioSet label -> producer-facing name
NAMES = {
    # keys
    "Piano": "Piano", "Electric piano": "Electric piano (Rhodes/Wurli)", "Organ": "Organ",
    "Electronic organ": "Electronic organ", "Hammond organ": "Hammond organ", "Harpsichord": "Harpsichord",
    "Keyboard (musical)": "Keys", "Synthesizer": "Synth", "Sampler": "Sampler", "Accordion": "Accordion",
    # guitars / plucked
    "Electric guitar": "Electric guitar", "Acoustic guitar": "Acoustic guitar", "Guitar": "Guitar",
    "Steel guitar, slide guitar": "Steel / slide guitar", "Banjo": "Banjo", "Mandolin": "Mandolin",
    "Ukulele": "Ukulele", "Sitar": "Sitar", "Harp": "Harp", "Zither": "Zither",
    "Plucked string instrument": "Plucked strings",
    # strings
    "String section": "String section", "Bowed string instrument": "Strings", "Violin, fiddle": "Violin",
    "Cello": "Cello", "Double bass": "Upright bass", "Orchestra": "Orchestra",
    # winds / brass
    "Brass instrument": "Brass", "Trumpet": "Trumpet", "Trombone": "Trombone", "French horn": "French horn",
    "Saxophone": "Saxophone", "Clarinet": "Clarinet", "Flute": "Flute", "Harmonica": "Harmonica",
    "Wind instrument, woodwind instrument": "Woodwinds", "Bagpipes": "Bagpipes",
    # mallets / bells
    "Marimba, xylophone": "Marimba", "Vibraphone": "Vibraphone", "Glockenspiel": "Glockenspiel",
    "Steelpan": "Steel pan", "Tubular bells": "Tubular bells", "Bell": "Bells", "Mallet percussion": "Mallets",
    "Theremin": "Theremin",
    # bass
    "Bass guitar": "Electric bass",
    # drums / percussion
    "Drum kit": "Drum kit", "Drum machine": "Drum machine", "Snare drum": "Snare", "Bass drum": "Kick",
    "Hi-hat": "Hi-hat", "Cymbal": "Cymbals", "Tambourine": "Tambourine", "Clapping": "Claps",
    "Cowbell": "Cowbell", "Tabla": "Tabla", "Timpani": "Timpani", "Drum roll": "Drum roll",
    "Scratching (performance technique)": "DJ scratches", "Beatboxing": "Beatbox",
    # voice
    "Singing": "Vocal", "Male singing": "Male vocal", "Female singing": "Female vocal",
    "Child singing": "Child vocal", "Choir": "Choir", "Rapping": "Rap vocal",
    "Synthetic singing": "Processed vocal (auto-tune/vocoder)", "Humming": "Humming", "Whistling": "Whistling",
    "Speech": "Spoken vocal / sample",
}

MELODIC = ["Piano", "Electric piano", "Organ", "Electronic organ", "Hammond organ", "Harpsichord",
           "Keyboard (musical)", "Synthesizer", "Sampler", "Accordion", "Electric guitar", "Acoustic guitar",
           "Guitar", "Steel guitar, slide guitar", "Banjo", "Mandolin", "Ukulele", "Sitar", "Harp", "Zither",
           "Plucked string instrument", "String section", "Bowed string instrument", "Violin, fiddle", "Cello",
           "Orchestra", "Brass instrument", "Trumpet", "Trombone", "French horn", "Saxophone", "Clarinet",
           "Flute", "Harmonica", "Wind instrument, woodwind instrument", "Bagpipes", "Marimba, xylophone",
           "Vibraphone", "Glockenspiel", "Steelpan", "Tubular bells", "Bell", "Mallet percussion", "Theremin",
           "Scratching (performance technique)"]
ALLOWED = {
    "bass": ["Bass guitar", "Double bass", "Synthesizer", "Cello", "Brass instrument", "Organ"],
    "drums": ["Drum kit", "Drum machine", "Snare drum", "Bass drum", "Hi-hat", "Cymbal", "Tambourine", "Clapping",
              "Cowbell", "Tabla", "Timpani", "Drum roll", "Scratching (performance technique)", "Beatboxing",
              "Mallet percussion", "Marimba, xylophone", "Glockenspiel"],
    "vocals": ["Singing", "Male singing", "Female singing", "Child singing", "Choir", "Rapping",
               "Synthetic singing", "Humming", "Whistling", "Speech"],
    "piano": ["Piano", "Electric piano", "Organ", "Electronic organ", "Hammond organ", "Harpsichord",
              "Keyboard (musical)", "Synthesizer", "Sampler", "Accordion", "Marimba, xylophone", "Vibraphone",
              "Glockenspiel", "Mallet percussion", "Harp", "Bell", "Tubular bells", "Steelpan"],
    "guitar": ["Electric guitar", "Acoustic guitar", "Guitar", "Steel guitar, slide guitar", "Banjo", "Mandolin",
               "Ukulele", "Sitar", "Harp", "Plucked string instrument", "Synthesizer"],
    "other": MELODIC,
}
# Generic parents: only reported if no more specific label under them clears the bar
GENERIC = {"Guitar", "Keyboard (musical)", "Plucked string instrument", "Bowed string instrument",
           "Brass instrument", "Wind instrument, woodwind instrument", "Mallet percussion", "Singing",
           "Orchestra", "Drum"}
SPECIFIC_OF = {
    "Guitar": ["Electric guitar", "Acoustic guitar", "Steel guitar, slide guitar"],
    "Keyboard (musical)": ["Piano", "Electric piano", "Organ", "Electronic organ", "Hammond organ",
                           "Synthesizer", "Harpsichord"],
    "Bowed string instrument": ["String section", "Violin, fiddle", "Cello"],
    "Brass instrument": ["Trumpet", "Trombone", "French horn"],
    "Mallet percussion": ["Marimba, xylophone", "Vibraphone", "Glockenspiel"],
    "Singing": ["Male singing", "Female singing", "Child singing", "Choir", "Rapping", "Synthetic singing"],
    "Plucked string instrument": ["Electric guitar", "Acoustic guitar", "Steel guitar, slide guitar", "Banjo",
                                  "Mandolin", "Ukulele", "Sitar", "Harp"],
    "Orchestra": ["String section", "Violin, fiddle", "Cello", "Brass instrument", "Trumpet", "French horn",
                  "Flute", "Clarinet"],
}

_MODEL = None


def available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


def _load():
    global _MODEL
    if _MODEL is None:
        import torch
        from transformers import ASTForAudioClassification, AutoFeatureExtractor
        fe = AutoFeatureExtractor.from_pretrained(MODEL_ID)
        model = ASTForAudioClassification.from_pretrained(MODEL_ID).eval()
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        try:
            model = model.to(dev)
        except Exception:
            dev = "cpu"
        model.teardown_device = dev
        labels = model.config.id2label
        idx = {v: int(k) for k, v in labels.items()}
        _MODEL = (fe, model, idx, torch)
    return _MODEL


def _probs(chunks: List[np.ndarray]) -> np.ndarray:
    """Mean sigmoid probabilities over 16 kHz mono chunks."""
    fe, model, _, torch = _load()
    out = []
    for i in range(0, len(chunks), 4):
        batch = chunks[i:i + 4]
        inp = fe(batch, sampling_rate=SR, return_tensors="pt")
        inp = {k: v.to(model.teardown_device) for k, v in inp.items()}
        with torch.no_grad():
            out.append(torch.sigmoid(model(**inp).logits).float().cpu().numpy())
    return np.concatenate(out).mean(axis=0)


def _chunks(y16: np.ndarray, start: float, end: float, max_chunks: int) -> List[np.ndarray]:
    """Loudest WIN-second windows inside [start, end)."""
    a, b = int(start * SR), min(len(y16), int(end * SR))
    seg = y16[a:b]
    n = int(WIN * SR)
    if len(seg) <= n:
        return [seg] if len(seg) > SR // 2 else []
    hop = n // 2
    cands = [(float(np.sqrt(np.mean(seg[i:i + n] ** 2))), i) for i in range(0, len(seg) - n + 1, hop)]
    cands.sort(reverse=True)
    return [seg[i:i + n] for _, i in cands[:max_chunks]]


def _pick(stem: str, probs: np.ndarray, idx: Dict[str, int], thr: float, top: int) -> List[dict]:
    allowed = [l for l in ALLOWED.get(stem, MELODIC) if l in idx]
    scored = sorted(((float(probs[idx[l]]), l) for l in allowed), reverse=True)
    out = []
    for p, l in scored:
        if p < thr:
            break
        if l in GENERIC and any(probs[idx[s]] >= thr * 0.6 for s in SPECIFIC_OF.get(l, []) if s in idx):
            continue  # a more specific instrument already explains it
        out.append({"name": NAMES.get(l, l), "label": l, "confidence": round(p, 2)})
        if len(out) >= top:
            break
    if not out and scored and scored[0][0] >= 0.05:  # a weak guess, flagged; below 5% it's noise
        p, l = scored[0]
        if l != "Scratching (performance technique)":
            out.append({"name": NAMES.get(l, l), "label": l, "confidence": round(p, 2), "weak": True})
    return out


def _refine(stem: str, names: List[dict], tone_centroid: Optional[float]) -> List[dict]:
    if stem == "bass" and names and names[0]["label"] == "Synthesizer":
        names[0]["name"] = "Sub / 808 bass" if (tone_centroid or 999) < 220 else "Synth bass"
    if stem == "drums":
        kit = [n for n in names if n["label"] in ("Drum kit", "Drum machine")]
        rest = [n for n in names if n["label"] not in ("Drum kit", "Drum machine", "Snare drum", "Bass drum",
                                                         "Hi-hat", "Cymbal")]
        names = kit[:1] + rest if kit else names
    seen, out = set(), []
    for n in names:
        if n["name"] not in seen:
            seen.add(n["name"])
            out.append(n)
    return out


def tag(stems: Dict[str, np.ndarray], present: set, sections, grid, centroids: Dict[str, float],
        progress=None) -> Dict[str, dict]:
    """Returns {stem: {"names": [...], "by_section": {section: [...]}, "primary": str}}."""
    import librosa
    _, _, idx, _ = _load()
    out = {}
    todo = [s for s in ("vocals", "drums", "bass", "piano", "guitar", "other") if s in stems and s in present]
    for k, stem in enumerate(todo):
        if progress:
            progress(k / max(1, len(todo)), stem)
        y16 = librosa.resample(A.mono(stems[stem]), orig_sr=A.SR, target_sr=SR).astype(np.float32)
        dur = len(y16) / SR
        top = 3 if stem in ("other", "piano", "guitar", "drums") else 2
        names = _pick(stem, _probs(_chunks(y16, 0, dur, 4)), idx, 0.12, top) if dur > 1 else []
        names = _refine(stem, names, centroids.get(stem))
        by_sec = {}
        if stem in ("other", "piano", "guitar", "vocals"):
            for s in sections:
                t0 = float(grid.beat_to_time(s.start_bar * grid.beats_per_bar))
                t1 = float(grid.beat_to_time((s.start_bar + s.bars) * grid.beats_per_bar))
                ch = _chunks(y16, t0, t1, 1)
                if not ch or np.sqrt(np.mean(np.concatenate(ch) ** 2)) < 1e-3:
                    continue
                sn = _pick(stem, _probs(ch), idx, 0.15, 2)
                by_sec[s.name] = [n["name"] for n in sn if not n.get("weak")]
        primary = names[0]["name"] if names and not names[0].get("weak") else None
        out[stem] = {"names": names, "by_section": by_sec, "primary": primary}
    return out


def short_name(stem: str, primary: Optional[str]) -> Optional[str]:
    """Compact name for MIDI track labels: 'Electric piano (Rhodes/Wurli)' -> 'Electric Piano'."""
    if not primary:
        return None
    s = primary.split(" (")[0]
    return " ".join(w if w.isupper() else w[:1].upper() + w[1:] for w in s.split())


PIANO_LABELS = ("Piano", "Electric piano", "Keyboard (musical)", "Harpsichord")


def piano_score(audio: np.ndarray) -> float:
    """How much a recording (or stem) sounds like piano/keys, 0..1 (max over piano-family labels)."""
    import librosa
    _, _, idx, _ = _load()
    y16 = librosa.resample(A.mono(audio), orig_sr=A.SR, target_sr=SR).astype(np.float32)
    ch = _chunks(y16, 0, len(y16) / SR, 4)
    if not ch:
        return 0.0
    p = _probs(ch)
    return float(max(p[idx[l]] for l in PIANO_LABELS if l in idx))
