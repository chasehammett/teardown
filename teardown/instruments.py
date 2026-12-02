"""Instrument presence per section + simple tone descriptors per stem."""
from __future__ import annotations

from typing import Dict, List

import librosa
import numpy as np

from .audio import ANALYSIS_SR
from .rhythm import HOP, Grid, beat_sync
from .structure import Section

LABELS = {
    "drums": "Drums / percussion",
    "bass": "Bass",
    "vocals": "Vocals",
    "guitar": "Guitar",
    "piano": "Piano / keys",
    "other": "Synths / pads / other",
}


def analyze(stems_mono: Dict[str, np.ndarray], grid: Grid, sections: List[Section]) -> List[dict]:
    sr = ANALYSIS_SR
    bpb = grid.beats_per_bar
    mix_rms = None
    per_stem = {}
    for name, y in stems_mono.items():
        r = librosa.feature.rms(y=y, hop_length=HOP)
        per_stem[name] = beat_sync(r, grid.beats, sr, agg=np.mean)[0]
        mix_rms = per_stem[name] if mix_rms is None else mix_rms + per_stem[name]
    global_peak = max(float(v.max()) for v in per_stem.values()) + 1e-9

    out = []
    for name, y in stems_mono.items():
        r = per_stem[name]
        db = librosa.amplitude_to_db(r + 1e-9, ref=global_peak)
        active = db > -35  # beat is "on" if within 35 dB of the loudest stem moment
        share = float(np.mean(r) / (np.mean(mix_rms) + 1e-9))
        if active.mean() < 0.03 or share < 0.02:
            present = False
        else:
            present = True
        cent = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=HOP)[0]
        loud = librosa.feature.rms(y=y, hop_length=HOP)[0]
        c = float(np.average(cent, weights=loud + 1e-9)) if loud.sum() > 0 else 0.0
        flat = float(np.average(librosa.feature.spectral_flatness(y=y, hop_length=HOP)[0], weights=loud + 1e-9))
        by_section = {}
        for s in sections:
            a, b = s.start_bar * bpb, (s.start_bar + s.bars) * bpb
            by_section[s.name] = round(float(active[a:b].mean()) if b > a else 0.0, 2)
        out.append({
            "stem": name,
            "label": LABELS.get(name, name.title()),
            "present": present,
            "mix_share": round(share, 3),
            "active_fraction": round(float(active.mean()), 2),
            "brightness_hz": round(c),
            "tone": _tone(name, c, flat),
            "by_section": by_section,
        })
    order = ["drums", "bass", "guitar", "piano", "other", "vocals"]
    out.sort(key=lambda d: order.index(d["stem"]) if d["stem"] in order else 99)
    return out


def _tone(stem: str, centroid: float, flatness: float) -> str:
    if stem == "bass":
        if centroid < 250:
            return "sub-heavy, round (sine/808 or muted electric)"
        if centroid < 700:
            return "warm with some growl (electric bass or saw-based synth)"
        return "bright and edgy (pick, distortion or reese-style synth)"
    if stem == "drums":
        if flatness > 0.3:
            return "noisy, trashy top end (live room or saturated kit)"
        return "tight and punchy" if centroid < 3000 else "bright, hat/cymbal-forward"
    if centroid < 1200:
        b = "dark / warm"
    elif centroid < 2800:
        b = "balanced"
    else:
        b = "bright / airy"
    if stem == "other" and flatness > 0.15:
        b += ", noisy texture (pads, FX, risers)"
    return b
