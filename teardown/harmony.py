"""Key detection and chord recognition (beat-synchronous chroma + HMM smoothing)."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List, Optional

import librosa
import numpy as np

from .audio import ANALYSIS_SR
from .rhythm import HOP, Grid, beat_sync

SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
FLAT_MAJOR = {5, 10, 3, 8, 1, 6}          # F Bb Eb Ab Db Gb
FLAT_MINOR = {2, 7, 0, 5, 10, 3}          # d g c f bb eb

# quality -> (intervals, weights, prior)
QUALITIES = {
    "":     ([0, 4, 7], [1.0, 0.8, 0.9], 1.00),
    "m":    ([0, 3, 7], [1.0, 0.8, 0.9], 1.00),
    "7":    ([0, 4, 7, 10], [1.0, 0.8, 0.9, 0.7], 0.94),
    "maj7": ([0, 4, 7, 11], [1.0, 0.8, 0.9, 0.7], 0.93),
    "m7":   ([0, 3, 7, 10], [1.0, 0.8, 0.9, 0.7], 0.94),
    "dim":  ([0, 3, 6], [1.0, 0.8, 0.8], 0.90),
    "sus4": ([0, 5, 7], [1.0, 0.8, 0.9], 0.90),
    "sus2": ([0, 2, 7], [1.0, 0.8, 0.9], 0.88),
}

# Krumhansl-Kessler key profiles
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
MAJOR_SCALE = [0, 2, 4, 5, 7, 9, 11]
MINOR_SCALE = [0, 2, 3, 5, 7, 8, 10]


@dataclass
class Key:
    tonic: int
    mode: str  # "major" | "minor"
    confidence: float
    name: str
    camelot: str
    alternatives: List[str]


@dataclass
class Chord:
    start_beat: int
    beats: int
    root: Optional[int]       # None = no chord
    quality: str
    bass: Optional[int]
    name: str
    roman: str
    confidence: float

    def to_dict(self):
        return asdict(self)


def spell(pc: int, key: Optional[Key]) -> str:
    if key is None:
        return SHARP[pc % 12]
    flats = key.tonic in (FLAT_MAJOR if key.mode == "major" else FLAT_MINOR)
    return (FLAT if flats else SHARP)[pc % 12]


def camelot(tonic: int, mode: str) -> str:
    major_pc = tonic if mode == "major" else (tonic + 3) % 12
    n = (8 + 7 * major_pc) % 12 or 12
    return f"{n}{'B' if mode == 'major' else 'A'}"


def chord_templates():
    labels, T, priors = [], [], []
    for root in range(12):
        for q, (iv, w, prior) in QUALITIES.items():
            t = np.zeros(12)
            for i, wt in zip(iv, w):
                t[(root + i) % 12] = wt
            labels.append((root, q))
            T.append(t / np.linalg.norm(t))
            priors.append(prior)
    return labels, np.array(T), np.array(priors)


def roman(root: int, quality: str, key: Key) -> str:
    deg = (root - key.tonic) % 12
    numerals = {0: "I", 1: "bII", 2: "II", 3: "bIII", 4: "III", 5: "IV", 6: "#IV",
                7: "V", 8: "bVI", 9: "VI", 10: "bVII", 11: "VII"}
    if key.mode == "minor":
        numerals.update({3: "III", 8: "VI", 10: "VII", 4: "#III", 9: "#VI", 11: "#VII"})
    n = numerals[deg]
    minorish = quality in ("m", "m7", "dim")
    if minorish:
        n = n.replace("I", "i").replace("V", "v")
    suffix = {"": "", "m": "", "7": "7", "maj7": "maj7", "m7": "7", "dim": "°",
              "sus4": "sus4", "sus2": "sus2"}[quality]
    return n + suffix


def detect_key(chroma_mean: np.ndarray, chord_hist: Optional[np.ndarray] = None,
               first: Optional[tuple] = None, last: Optional[tuple] = None) -> Key:
    """chroma_mean: 12-vector. chord_hist: (12 roots, 2) duration of major/minor-ish chords."""
    c = chroma_mean / (chroma_mean.sum() + 1e-9)
    scores = []
    for tonic in range(12):
        for mode, prof, scale in (("major", KK_MAJOR, MAJOR_SCALE), ("minor", KK_MINOR, MINOR_SCALE)):
            r = np.corrcoef(c, np.roll(prof, tonic))[0, 1]
            if chord_hist is not None and chord_hist.sum() > 0:
                h = chord_hist / chord_hist.sum()
                # tonic chord weight: I in major, i in minor
                tonic_w = h[tonic, 0] if mode == "major" else h[tonic, 1]
                diat = sum(h[(tonic + d) % 12].sum() for d in scale)
                r = r + 0.35 * tonic_w + 0.6 * diat
            # Songs usually open (and often close) on the tonic chord
            want = (tonic, 0 if mode == "major" else 1)
            if first is not None and first == want:
                r += 0.15
            if last is not None and last == want:
                r += 0.1
            scores.append((r, tonic, mode))
    scores.sort(reverse=True)
    best, second = scores[0], scores[1]
    conf = float(np.clip((best[0] - second[0]) * 4, 0, 1))
    k = Key(tonic=best[1], mode=best[2], confidence=conf, name="", camelot=camelot(best[1], best[2]),
            alternatives=[])
    k.name = f"{spell(k.tonic, k)} {k.mode}"
    for s in scores[1:3]:
        kk = Key(s[1], s[2], 0, "", "", [])
        k.alternatives.append(f"{spell(s[1], kk)} {s[2]}")
    return k


def analyze(harmonic: np.ndarray, bass: Optional[np.ndarray], grid: Grid):
    """harmonic, bass: mono at ANALYSIS_SR. Returns (key, chords, beat_chroma)."""
    sr = ANALYSIS_SR
    # Upper harmony: from C3 up, so bass harmonics (e.g. the 5th partial) don't fake chord tones
    chroma = librosa.feature.chroma_cqt(y=harmonic, sr=sr, hop_length=HOP, bins_per_octave=36,
                                        fmin=librosa.note_to_hz("C3"), n_octaves=5)
    beats = grid.beats
    bc = beat_sync(chroma, beats, sr)
    energy = beat_sync(librosa.feature.rms(y=harmonic, hop_length=HOP), beats, sr, agg=np.mean)[0]
    bass_bc = None
    if bass is not None and np.abs(bass).mean() > 1e-4:
        # Fundamentals only (C1-B2): first two partials share the root's pitch class
        bchroma = librosa.feature.chroma_cqt(y=bass, sr=sr, hop_length=HOP, fmin=librosa.note_to_hz("C1"),
                                             n_octaves=2, bins_per_octave=36)
        bass_bc = librosa.util.normalize(beat_sync(bchroma, beats, sr), axis=0)

    labels, T, priors = chord_templates()
    nb = librosa.util.normalize(bc, axis=0)
    sim = (T @ nb) * priors[:, None]          # (n_chords, n_beats)
    if bass_bc is not None:
        roots = np.array([r for r, _ in labels])
        sim = sim + 0.25 * bass_bc[roots, :]

    # Pass 1: rough chords -> key
    rough = sim.argmax(axis=0)
    hist = np.zeros((12, 2))
    for i in rough:
        r, q = labels[i]
        hist[r, 1 if q in ("m", "m7", "dim") else 0] += 1
    # opening / closing chord (majority over the first and last 2 bars that have harmony)
    voiced = [i for i in range(len(rough)) if energy[i] > np.percentile(energy, 95) * 0.1]
    def majority(idx):
        if not idx:
            return None
        r, q = labels[np.bincount([rough[i] for i in idx]).argmax()]
        return (r, 1 if q in ("m", "m7", "dim") else 0)
    span = grid.beats_per_bar  # the opening bar, not a 2-bar majority (ties on I-V openings)
    key = detect_key(chroma.mean(axis=1), hist, majority(voiced[:span]), majority(voiced[-span:]))

    # Pass 2: diatonic prior + HMM smoothing
    scale = MAJOR_SCALE if key.mode == "major" else MINOR_SCALE
    diatonic = {(key.tonic + d) % 12 for d in scale}
    if key.mode == "minor":
        diatonic.add((key.tonic + 7) % 12)  # harmonic-minor V
    prior = np.array([1.0 if r in diatonic else 0.9 for r, _ in labels])
    sim = sim * prior[:, None]

    silent = energy < (np.percentile(energy, 95) * 0.05 + 1e-6)
    n_states = len(labels) + 1  # + no-chord
    beta = 25.0
    logits = np.vstack([sim * beta, np.full((1, sim.shape[1]), 0.55 * beta)])
    logits[:-1, silent] -= 10
    logits[-1, silent] += 10
    probs = np.exp(logits - logits.max(axis=0, keepdims=True))
    probs /= probs.sum(axis=0, keepdims=True)
    trans = librosa.sequence.transition_loop(n_states, 0.92)
    path = librosa.sequence.viterbi(probs, trans)

    # Collapse into segments
    chords: List[Chord] = []
    for i, s in enumerate(path):
        if chords and chords[-1]._state == s:  # type: ignore[attr-defined]
            chords[-1].beats += 1
            chords[-1]._conf.append(probs[s, i])  # type: ignore[attr-defined]
            continue
        c = Chord(start_beat=i, beats=1, root=None, quality="", bass=None, name="N.C.", roman="", confidence=0)
        c._state = s  # type: ignore[attr-defined]
        c._conf = [probs[s, i]]  # type: ignore[attr-defined]
        chords.append(c)

    # Absorb one-beat blips into the previous chord
    merged: List[Chord] = []
    for c in chords:
        if merged and c.beats == 1 and c._state != merged[-1]._state:  # type: ignore[attr-defined]
            merged[-1].beats += 1
            continue
        if merged and c._state == merged[-1]._state:  # type: ignore[attr-defined]
            merged[-1].beats += c.beats
            continue
        merged.append(c)

    for c in merged:
        s = c._state  # type: ignore[attr-defined]
        c.confidence = float(np.mean(c._conf))  # type: ignore[attr-defined]
        if s < len(labels):
            r, q = labels[s]
            c.root, c.quality = r, q
            name = spell(r, key) + q
            if bass_bc is not None:
                seg = bass_bc[:, c.start_beat:c.start_beat + c.beats].mean(axis=1)
                b = int(seg.argmax())
                tones = [(r + i) % 12 for i in QUALITIES[q][0]]
                if b != r and b in tones and seg[b] > 1.3 * seg[r]:
                    c.bass = b
                    name += "/" + spell(b, key)
            c.name = name
            c.roman = roman(r, q, key) + ("" if c.bass is None else "/" + spell(c.bass, key))
        del c._state, c._conf  # type: ignore[attr-defined]
    return key, merged, bc


# Albrecht & Shanahan (2013) key profiles, from a corpus of popular and classical music
AS_MAJOR = np.array([0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.080, 0.008, 0.081])
AS_MINOR = np.array([0.220, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.062, 0.022, 0.061, 0.052])


def key_from_notes(notes, chords: List[Chord]) -> Key:
    """Key from accurately transcribed notes (piano model) plus the detected chords.

    Duration-weighted pitch-class histogram vs Albrecht-Shanahan profiles, combined with the same
    chord cues as detect_key (tonic-chord share, diatonic fit, opening/closing chord).
    On 8 piano test pieces: 7/8 correct vs 4/8 for the chroma-based estimate."""
    h = np.zeros(12)
    for n in notes:
        h[n.pitch % 12] += min(n.dur, 2.0)
    ch = [c for c in chords if c.root is not None]
    hist = np.zeros((12, 2))
    for c in ch:
        hist[c.root, 1 if c.quality in ("m", "m7", "dim") else 0] += c.beats
    q = lambda c: (c.root, 1 if c.quality in ("m", "m7", "dim") else 0)
    first, last = (q(ch[0]), q(ch[-1])) if ch else (None, None)
    hh = hist / max(hist.sum(), 1e-9)
    scores = []
    for t in range(12):
        for mode, prof, scale in (("major", AS_MAJOR, MAJOR_SCALE), ("minor", AS_MINOR, MINOR_SCALE)):
            r = 0.75 * float(np.corrcoef(h, np.roll(prof, t))[0, 1]) if h.sum() else 0.0
            tw = hh[t, 0] if mode == "major" else hh[t, 1]
            diat = sum(hh[(t + d) % 12].sum() for d in scale)
            want = (t, 0 if mode == "major" else 1)
            r += 0.35 * tw + 0.6 * diat + (0.15 if first == want else 0) + (0.1 if last == want else 0)
            scores.append((r, t, mode))
    scores.sort(reverse=True)
    best, second = scores[0], scores[1]
    k = Key(tonic=best[1], mode=best[2], confidence=float(np.clip((best[0] - second[0]) * 4, 0, 1)), name="",
            camelot=camelot(best[1], best[2]), alternatives=[])
    k.name = f"{spell(k.tonic, k)} {k.mode}"
    for sc in scores[1:3]:
        kk = Key(sc[1], sc[2], 0, "", "", [])
        k.alternatives.append(f"{spell(sc[1], kk)} {sc[2]}")
    return k


def respell(chords: List[Chord], key: Key) -> None:
    """Recompute chord names and Roman numerals for a (new) key."""
    for c in chords:
        if c.root is None:
            continue
        c.name = spell(c.root, key) + c.quality + ("" if c.bass is None else "/" + spell(c.bass, key))
        c.roman = roman(c.root, c.quality, key) + ("" if c.bass is None else "/" + spell(c.bass, key))
