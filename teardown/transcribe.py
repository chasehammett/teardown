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
    amp: float = 0.0  # model confidence 0..1 (pitched parts)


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


# Decoding settings per stem, chosen by scoring against synthetic ground truth (tests/notes_eval.py).
# onset: Basic Pitch onset threshold. Polyphonic stems use a stricter onset to avoid chopped held notes.
STEM_PARAMS = {
    "bass":   dict(min_freq=30, max_freq=400, onset=0.4, frame=0.3, min_frames=8),
    "vocals": dict(min_freq=70, max_freq=1400, onset=0.5, frame=0.3, min_frames=8),
    "guitar": dict(min_freq=70, max_freq=2500, onset=0.6, frame=0.3, min_frames=11),
    "piano":  dict(min_freq=27, max_freq=4200, onset=0.6, frame=0.3, min_frames=11),
    "other":  dict(min_freq=50, max_freq=4200, onset=0.6, frame=0.3, min_frames=11),
}

_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        from basic_pitch import ICASSP_2022_MODEL_PATH
        from basic_pitch.inference import Model
        onnx = Path(ICASSP_2022_MODEL_PATH)
        if onnx.suffix != ".onnx":
            cand = onnx.parent / "nmp.onnx"
            onnx = cand if cand.exists() else onnx
        _MODEL = Model(onnx)
    return _MODEL


def raw_notes(stem_name: str, stem_audio: np.ndarray, grid: Grid, workdir: Path) -> List[Note]:
    """Basic Pitch inference + decoding, converted onto the beat grid."""
    from basic_pitch.inference import run_inference
    from basic_pitch.note_creation import model_output_to_notes

    prm = dict(STEM_PARAMS.get(stem_name, STEM_PARAMS["other"]))
    if stem_name == "bass":
        # 128 ms minimum (best on test material) unless the song's 16th notes are shorter than that
        sixteenth = 15.0 / grid.bpm
        fps = 22050 / 256
        prm["min_frames"] = 11 if sixteenth >= 0.128 else max(7, int(0.9 * sixteenth * fps))
    path = workdir / f"_bp_{stem_name}.wav"
    A.write(path, A.mono(stem_audio)[None], subtype="FLOAT")
    with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
        out = run_inference(str(path), _model())
        _, events = model_output_to_notes(out, onset_thresh=prm["onset"], frame_thresh=prm["frame"],
                                          min_note_len=prm["min_frames"], min_freq=prm["min_freq"],
                                          max_freq=prm["max_freq"], infer_onsets=False, melodia_trick=False)
    path.unlink(missing_ok=True)
    notes = []
    for start, end, pitch, amp, _ in events:
        b0, b1 = grid.time_to_beat([start, end])
        notes.append(Note(float(b0), float(max(b1 - b0, 0.05)), int(pitch),
                          int(np.clip(30 + amp * 100, 1, 127)), float(amp)))
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


# ---------------------------------------------------------------- cleanup rules

def _grid_dist(b: float, step: float = 0.5) -> float:
    return abs(b / step - round(b / step)) * step


def merge_fragments(notes: List[Note], gap: float = 0.35, tol: float = 0.05) -> List[Note]:
    """Join a same-pitch note that starts right after another one *off* the 8th grid.

    On test material, real re-attacks land within 0.04 beat of the 8th grid while model
    fragments of one held note land a median 0.12 beat off it."""
    out: List[Note] = []
    for n in sorted(notes, key=lambda x: (x.pitch, x.start)):
        if out and out[-1].pitch == n.pitch and n.start - (out[-1].start + out[-1].dur) < gap \
                and _grid_dist(n.start) > tol:
            pr = out[-1]
            pr.dur = max(pr.dur, n.start + n.dur - pr.start)
            pr.amp = max(pr.amp, n.amp)
            pr.vel = max(pr.vel, n.vel)
            continue
        out.append(Note(n.start, n.dur, n.pitch, n.vel, n.amp))
    return sorted(out, key=lambda x: (x.start, x.pitch))


def attack_beats(audio: np.ndarray, grid: Grid, rise_db: float = 4.0) -> np.ndarray:
    """Beat positions where the stem's level jumps by > rise_db within ~15 ms (a real note attack)."""
    y = A.mono(audio)
    fh = 128
    env = librosa.feature.rms(y=y, frame_length=512, hop_length=fh)[0]
    lvl = 20 * np.log10(env + 1e-6)
    k = max(1, int(0.015 * A.SR / fh))
    rise = lvl - np.r_[np.full(k, lvl[0]), lvl[:-k]]
    times = np.where(rise > rise_db)[0] * fh / A.SR
    return np.asarray(grid.time_to_beat(times)) if len(times) else np.array([])


def merge_unattacked(notes: List[Note], audio: np.ndarray, grid: Grid, tol: float = 0.1) -> List[Note]:
    """Monophonic parts: a same-pitch note that follows straight on with no attack in the audio is
    the model splitting one note in two, so join them. Measured on test bass: +1 to +9 F1 points."""
    at = attack_beats(audio, grid)
    out: List[Note] = []
    for x in notes:
        if out and out[-1].pitch == x.pitch and x.start - (out[-1].start + out[-1].dur) < 0.05:
            near = float(np.min(np.abs(at - x.start))) if len(at) else 9.0
            if near > tol:
                out[-1].dur = x.start + x.dur - out[-1].start
                continue
        out.append(Note(x.start, x.dur, x.pitch, x.vel, x.amp))
    return out


def drop_harmonics(notes: List[Note]) -> List[Note]:
    """Remove overtone ghosts: a quiet note an octave/12th/2 octaves above a louder note starting with it."""
    keep = []
    for n in notes:
        ghost = any(m is not n and (n.pitch - m.pitch) in (12, 19, 24, 28, 31) and abs(n.start - m.start) < 0.2
                    and ((n.amp < 0.72 * m.amp and n.amp < 0.5) or (n.amp < 0.85 * m.amp and n.amp < 0.42))
                    for m in notes)
        if not ghost:
            keep.append(n)
    return keep


def _is_block(n: Note, notes: List[Note], bpb: int) -> bool:
    """Sustained chord member: rings with other long notes from the same onset."""
    on_bar = _grid_dist(n.start, bpb) < 0.15
    peers = [m for m in notes if m is not n and abs(m.start - n.start) < 0.15 and m.dur >= 2.0]
    if n.dur >= 2.5 and on_bar and peers:
        return True
    return len(peers) >= 2 and n.dur >= 1.5 and abs(n.dur - float(np.median([p.dur for p in peers]))) < 0.35 * n.dur


def melody_line(notes: List[Note], bpb: int, w_jump: float = 0.02, floor: float = 0.3):
    """Pick the single most melodic line through a part (weighted interval scheduling).

    Score per note: confidence above a floor, a small bonus for sitting above the harmony.
    Transition cost: leaps bigger than a whole step. Sustained chord blocks stay in the harmony.
    Returns (melody, harmony)."""
    blocks = [n for n in notes if _is_block(n, notes, bpb)]
    bid = {id(n) for n in blocks}
    C = sorted((n for n in notes if id(n) not in bid), key=lambda n: n.start)
    if not C:
        return [], list(notes)
    hp = float(np.median([b.pitch for b in blocks])) if blocks else 60.0
    sc = [c.amp - floor + 0.08 * float(np.clip((c.pitch - hp) / 12, -1, 1)) for c in C]
    best, prev = list(sc), [-1] * len(C)
    far_best, far_idx, k_far = 0.0, -1, 0   # best line that ended long ago: resume after any gap, no leap cost
    for i, c in enumerate(C):
        while k_far < i and C[k_far].start < c.start - 8:
            if best[k_far] > far_best:
                far_best, far_idx = best[k_far], k_far
            k_far += 1
        if far_idx >= 0 and far_best + sc[i] > best[i]:
            best[i], prev[i] = far_best + sc[i], far_idx
        for j in range(k_far, i):
            d = C[j]
            if c.start < d.start + 0.1:
                continue
            if d.start + min(d.dur, 2.0) * 0.5 > c.start + 0.05:
                continue
            v = best[j] + sc[i] - w_jump * max(0, abs(c.pitch - d.pitch) - 2)
            if v > best[i]:
                best[i], prev[i] = v, j
    i = int(np.argmax(best))
    path = []
    while i != -1:
        path.append(i)
        i = prev[i]
    mel = [Note(C[k].start, C[k].dur, C[k].pitch, C[k].vel, C[k].amp) for k in reversed(path) if sc[k] > -0.15]
    for a, b in zip(mel, mel[1:]):
        if a.start + a.dur > b.start:
            a.dur = max(0.05, b.start - a.start)
    chosen = {(round(m.start, 4), m.pitch) for m in mel}
    harmony = [n for n in notes if (round(n.start, 4), n.pitch) not in chosen]
    return mel, harmony


def tie_held(notes: List[Note], bpb: int, change_beats, touch: float = 0.08) -> List[Note]:
    """Harmony parts: a same-pitch note that continues with no gap is one held note, unless the
    restrike lands on a bar line or a chord change (then it's a real re-attack)."""
    out: List[Note] = []
    cb = np.array(sorted(change_beats)) if len(change_beats) else np.array([])
    for n in sorted(notes, key=lambda x: (x.pitch, x.start)):
        if out and out[-1].pitch == n.pitch:
            pr = out[-1]
            gap = n.start - (pr.start + pr.dur)
            on_bar = _grid_dist(n.start, bpb) < 0.15
            at_change = len(cb) and np.min(np.abs(cb - n.start)) < 0.15
            if gap < touch and not on_bar and not at_change:
                pr.dur = max(pr.dur, n.start + n.dur - pr.start)
                continue
        out.append(Note(n.start, n.dur, n.pitch, n.vel, n.amp))
    return sorted(out, key=lambda x: (x.start, x.pitch))


def is_real_lead(mel: List[Note], harmony: List[Note], bpb: int) -> bool:
    """A part only gets a lead track if its top line moves like a melody, not like the top of the chords."""
    if len(mel) < 8:
        return False
    bars = {int(n.start // bpb) for n in mel}
    per_bar = len(mel) / max(1, len(bars))
    return per_bar >= 1.5 or not harmony


def pitched_parts(stem_name: str, stem_audio: np.ndarray, grid: Grid, workdir: Path,
                  change_beats=()) -> Dict[str, List[Note]]:
    """Transcribe one stem into its musical parts.

    bass   -> {"bass"}
    vocals -> {"vocals"}               one line
    others -> {"<stem>_lead", "<stem>_harmony"}   melody line split from the chords/pads
    """
    bpb = grid.beats_per_bar
    notes = raw_notes(stem_name, stem_audio, grid, workdir)
    if stem_name == "bass":
        return {"bass": merge_unattacked(_monophonic(notes, prefer_low=True), stem_audio, grid)}
    notes = drop_harmonics(merge_fragments(notes))
    if stem_name == "vocals":
        mel, _ = melody_line(notes, bpb)
        return {"vocals": mel}
    mel, harm = melody_line(notes, bpb)
    harm = tie_held(harm, bpb, change_beats)
    if not is_real_lead(mel, harm, bpb):
        return {f"{stem_name}_harmony": tie_held(notes, bpb, change_beats)}
    return {f"{stem_name}_lead": mel, f"{stem_name}_harmony": harm}


def topline(parts: Dict[str, List[Note]]) -> List[Note]:
    """The song's melody in one track: the vocal where there is one, instrumental leads in the gaps."""
    sources = [parts.get("vocals") or []] + [v for k, v in parts.items() if k.endswith("_lead")]
    if not any(sources):
        return []
    out: List[Note] = []
    taken: List[tuple] = []
    for src in sources:
        for n in src:
            if any(a - 0.05 < n.start < b - 0.05 or a - 0.05 < n.start + n.dur - 0.05 < b for a, b in taken):
                continue
            out.append(Note(n.start, n.dur, n.pitch, n.vel, n.amp))
        for n in src:
            taken.append((n.start, n.start + n.dur))
    out.sort(key=lambda n: n.start)
    for a, b in zip(out, out[1:]):
        if a.start + a.dur > b.start:
            a.dur = max(0.05, b.start - a.start)
    return out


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
