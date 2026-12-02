"""Audio -> notes. Pitched stems via Spotify Basic Pitch (ONNX), drums via band-split onset detection.

All notes come back in *beat* units on the detected grid, so they line up with the
project tempo no matter how the original drifted.
"""
from __future__ import annotations

import contextlib
import io
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import librosa
import numpy as np

from . import audio as A
from .rhythm import Grid

log = logging.getLogger(__name__)

KICK, SNARE, HAT = 36, 38, 42  # Ableton Drum Rack: C1, D1, F#1


@dataclass
class Note:
    start: float     # beats from first downbeat
    dur: float       # beats
    pitch: int
    vel: int


def basic_pitch_available() -> bool:
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            logging.getLogger().disabled = True
            import basic_pitch.inference  # noqa: F401
        return True
    except Exception as e:  # pragma: no cover
        log.warning("Basic Pitch unavailable: %s", e)
        return False
    finally:
        logging.getLogger().disabled = False


STEM_PARAMS = {
    "bass":   dict(minimum_frequency=30, maximum_frequency=400, onset_threshold=0.5, frame_threshold=0.3,
                   minimum_note_length=90, mono=True),
    "vocals": dict(minimum_frequency=80, maximum_frequency=1300, onset_threshold=0.55, frame_threshold=0.35,
                   minimum_note_length=90, mono=True),
    "guitar": dict(minimum_frequency=70, maximum_frequency=2000, onset_threshold=0.5, frame_threshold=0.3,
                   minimum_note_length=80, mono=False),
    "piano":  dict(minimum_frequency=27, maximum_frequency=4200, onset_threshold=0.5, frame_threshold=0.3,
                   minimum_note_length=80, mono=False),
    "other":  dict(minimum_frequency=50, maximum_frequency=4000, onset_threshold=0.55, frame_threshold=0.3,
                   minimum_note_length=100, mono=False),
}


def pitched(stem_name: str, stem_audio: np.ndarray, grid: Grid, workdir: Path) -> List[Note]:
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    params = dict(STEM_PARAMS.get(stem_name, STEM_PARAMS["other"]))
    mono = params.pop("mono")
    path = workdir / f"_bp_{stem_name}.wav"
    A.write(path, A.mono(stem_audio)[None], subtype="FLOAT")
    onnx = Path(ICASSP_2022_MODEL_PATH)
    if onnx.suffix != ".onnx":
        cand = onnx.parent / "nmp.onnx"
        onnx = cand if cand.exists() else onnx
    with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
        _, _, events = predict(str(path), onnx, melodia_trick=True, **params)
    path.unlink(missing_ok=True)
    notes = []
    for start, end, pitch, amp, _ in events:
        b0, b1 = grid.time_to_beat([start, end])
        notes.append(Note(float(b0), float(max(b1 - b0, 0.05)), int(pitch), int(np.clip(30 + amp * 100, 1, 127))))
    notes.sort(key=lambda n: (n.start, n.pitch))
    if mono:
        notes = _monophonic(notes, prefer_low=stem_name == "bass")
    return notes


def _monophonic(notes: List[Note], prefer_low: bool) -> List[Note]:
    out: List[Note] = []
    for n in notes:
        if out and n.start < out[-1].start + out[-1].dur - 1e-3:
            prev = out[-1]
            if abs(n.start - prev.start) < 0.125:  # simultaneous: keep one
                keep_new = (n.pitch < prev.pitch) if prefer_low else (n.vel > prev.vel)
                if keep_new:
                    out[-1] = n
                continue
            prev.dur = n.start - prev.start  # truncate previous
        out.append(n)
    return out


def drums(drum_audio: np.ndarray, grid: Grid) -> List[Note]:
    """Find drum onsets, then classify each by how much each frequency band *rises* at the hit.

    Kick = rise in 30-120 Hz, snare = rise in 1.5-5 kHz (crack/wires), hat = rise above 7 kHz.
    Rises are normalised by this song's own loud hits, so mix level doesn't matter.
    """
    y = A.mono(drum_audio)
    sr = A.SR
    hop = 256
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

    def band(lo, hi):
        return S[(freqs >= lo) & (freqs < hi)].sum(axis=0)

    bands = {"low": band(30, 120), "mid": band(160, 1000), "crack": band(1500, 5000), "top": band(7000, 16000)}
    full = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    on_frames = librosa.onset.onset_detect(onset_envelope=full, sr=sr, hop_length=hop, delta=0.07, wait=2)
    if len(on_frames) == 0:
        return []

    def rise(x, f):
        post = x[f:f + 3].max() if f < len(x) else 0.0
        pre = x[max(0, f - 5):max(1, f - 1)].mean()
        return max(0.0, post - pre)

    R = {k: np.array([rise(v, f) for f in on_frames]) for k, v in bands.items()}
    ref = {k: np.percentile(v, 95) + 1e-9 for k, v in R.items()}
    n = {k: R[k] / ref[k] for k in R}

    notes: List[Note] = []
    for i, f in enumerate(on_frames):
        b = float(grid.time_to_beat(librosa.frames_to_time(f, sr=sr, hop_length=hop)))
        is_kick = n["low"][i] > 0.3
        is_snare = n["crack"][i] > 0.3 and n["mid"][i] > 0.15 and n["crack"][i] > 0.5 * n["low"][i]
        hat_need = 0.55 if is_snare else 0.2
        is_hat = n["top"][i] > hat_need and n["top"][i] > 1.2 * n["crack"][i] * (0.3 if not is_snare else 1.0)
        if is_kick:
            notes.append(Note(b, 0.25, KICK, int(np.clip(50 + 70 * min(n["low"][i], 1), 1, 127))))
        if is_snare:
            notes.append(Note(b, 0.25, SNARE, int(np.clip(50 + 70 * min(n["crack"][i], 1), 1, 127))))
        if is_hat:
            notes.append(Note(b, 0.125, HAT, int(np.clip(40 + 70 * min(n["top"][i], 1), 1, 127))))
    notes.sort(key=lambda x: (x.start, x.pitch))
    return notes


def fill_masked_hats(notes: List[Note], beats_per_bar: int) -> List[Note]:
    """Hats under a snare are often inaudible to any detector. If a bar's hats run a steady 8th or
    16th pattern on every non-snare slot, continue that pattern through the snare slots.
    Only used on the quantized part; the as-played part keeps detected hits only."""
    from collections import defaultdict
    hats, snares = defaultdict(set), defaultdict(set)
    vel = defaultdict(list)
    for n in notes:
        bar = int(np.floor(n.start / beats_per_bar + 1e-6))
        pos = round(n.start - bar * beats_per_bar, 3)
        if n.pitch == HAT:
            hats[bar].add(pos)
            vel[bar].append(n.vel)
        elif n.pitch == SNARE:
            snares[bar].add(pos)
    added = []
    for bar, hs in hats.items():
        for step in (0.25, 0.5):
            slots = {round(i * step, 3) for i in range(int(beats_per_bar / step))}
            masked = slots & snares[bar]
            if masked and (slots - masked) <= hs and len(hs) >= len(slots) // 2:
                for pos in masked - hs:
                    added.append(Note(bar * beats_per_bar + pos, step / 2, HAT, int(np.median(vel[bar]))))
                break
    return sorted(notes + added, key=lambda n: (n.start, n.pitch))


def quantize(notes: List[Note], step: float = 0.25, strength: float = 1.0) -> List[Note]:
    out = []
    for n in notes:
        q = round(n.start / step) * step
        s = n.start + (q - n.start) * strength
        e = n.start + n.dur
        qe = max(round(e / step) * step, q + step)
        e2 = e + (qe - e) * strength
        out.append(Note(s, max(e2 - s, step / 2), n.pitch, n.vel))
    # de-duplicate identical pitch at identical position
    seen, dedup = set(), []
    for n in out:
        k = (round(n.start, 4), n.pitch)
        if k in seen:
            continue
        seen.add(k)
        dedup.append(n)
    return dedup


def drum_pattern(notes: List[Note], beats_per_bar: int, nbars: int) -> Dict[str, object]:
    """Most common one-bar 16th-note pattern per drum voice + how often it occurs."""
    steps = beats_per_bar * 4
    grid = np.zeros((nbars, 3, steps), dtype=bool)
    idx = {KICK: 0, SNARE: 1, HAT: 2}
    for n in notes:
        bar = int(np.floor(n.start / beats_per_bar))
        st = int(round((n.start - bar * beats_per_bar) * 4))
        if st == steps:
            bar, st = bar + 1, 0
        if 0 <= bar < nbars and 0 <= st < steps and n.pitch in idx:
            grid[bar, idx[n.pitch], st] = True
    keys = [g.tobytes() for g in grid if g.any()]
    if not keys:
        return {}
    from collections import Counter
    common, cnt = Counter(keys).most_common(1)[0]
    pat = np.frombuffer(common, dtype=bool).reshape(3, steps)
    fmt = lambda row: "".join("x" if v else "." for v in row)
    return {"kick": fmt(pat[0]), "snare": fmt(pat[1]), "hat": fmt(pat[2]),
            "bars_matching": int(cnt), "bars_with_drums": len(keys)}
