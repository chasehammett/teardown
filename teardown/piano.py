"""Piano transcription with ByteDance's high-resolution piano model (Kong et al., 2021).

Scores 0.96-0.99 onset F1 on MAESTRO test excerpts here, versus 0.52-0.73 for the general
Basic Pitch model (see tests/piano_eval.py). Also returns note velocities and the sustain pedal.
Model: ~165 MB, downloaded once to ~/.cache/teardown/.
"""
from __future__ import annotations

import contextlib
import io
import logging
import os
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from . import audio as A
from .rhythm import Grid
from .transcribe import Note

log = logging.getLogger(__name__)
URL = "https://zenodo.org/record/4034264/files/CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1"
CKPT = Path(os.environ.get("TEARDOWN_CACHE", Path.home() / ".cache" / "teardown")) / "piano_note_F1=0.9677.pth"
_MODEL = None


def available() -> bool:
    try:
        import torch  # noqa: F401
        import piano_transcription_inference  # noqa: F401
        return True
    except Exception:
        return False


def _ensure_checkpoint(progress=None) -> Path:
    if CKPT.exists() and CKPT.stat().st_size > 1.6e8:
        return CKPT
    legacy = Path.home() / "piano_transcription_inference_data" / "note_F1=0.9677_pedal_F1=0.9186.pth"
    if legacy.exists() and legacy.stat().st_size > 1.6e8:
        return legacy
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    tmp = CKPT.with_suffix(".part")
    with urllib.request.urlopen(URL) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if progress and total:
                progress(done / total)
    tmp.rename(CKPT)
    return CKPT


def _model(progress=None):
    global _MODEL
    if _MODEL is None:
        import torch
        from piano_transcription_inference import PianoTranscription
        ckpt = _ensure_checkpoint(progress)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with contextlib.redirect_stdout(io.StringIO()):
            _MODEL = PianoTranscription(device=dev, checkpoint_path=str(ckpt))
    return _MODEL


def transcribe(audio: np.ndarray, grid: Grid, progress=None) -> Tuple[List[Note], List[Tuple[float, int, int]]]:
    """audio: (channels, n) at 44.1 kHz. Returns (notes in beats, sustain CC events [(beat, 64, value)])."""
    import librosa
    from piano_transcription_inference import sample_rate

    model = _model(progress)
    y = librosa.resample(A.mono(audio), orig_sr=A.SR, target_sr=sample_rate).astype(np.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        out = model.transcribe(y, None)
    notes = []
    for e in out["est_note_events"]:
        b0, b1 = grid.time_to_beat([float(e["onset_time"]), float(e["offset_time"])])
        vel = int(np.clip(round(float(e["velocity"])), 1, 127))
        notes.append(Note(float(b0), float(max(b1 - b0, 0.05)), int(e["midi_note"]), vel, vel / 127))
    notes.sort(key=lambda n: (n.start, n.pitch))
    cc = []
    for p in out.get("est_pedal_events", []) or []:
        b0, b1 = grid.time_to_beat([float(p["onset_time"]), float(p["offset_time"])])
        cc += [(float(b0), 64, 127), (float(b1), 64, 0)]
    return notes, cc


def parts(audio: np.ndarray, grid: Grid, progress=None) -> Tuple[Dict[str, List[Note]], List]:
    """{'piano': all notes, 'piano_lead': top melodic line (if it is one), 'piano_harmony': the rest}."""
    from .transcribe import is_real_lead, melody_line

    notes, cc = transcribe(audio, grid, progress)
    out: Dict[str, List[Note]] = {"piano": notes}
    mel, harm = melody_line([Note(n.start, n.dur, n.pitch, n.vel, max(n.amp, 0.31)) for n in notes],
                            grid.beats_per_bar)
    if is_real_lead(mel, harm, grid.beats_per_bar):
        out["piano_lead"] = mel
        out["piano_harmony"] = harm
    return out, cc
