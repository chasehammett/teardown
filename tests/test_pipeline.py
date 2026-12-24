"""End-to-end accuracy tests on synthetic songs with known answers.

Fast tests use the no-stems path (no PyTorch needed). Set TEARDOWN_FULL=1 to also run with Demucs.
"""
import importlib
import json
import os
import sys
from pathlib import Path

import mido
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import evaluate  # noqa: E402
import make_test_song  # noqa: E402

from teardown.pipeline import run  # noqa: E402

VARIANTS = {
    "base": dict(),
    "bb_major_128": dict(bpm=128, transpose=3, major=True),
    "waltz": dict(bpm=96, meter=3, transpose=-2),
    "odd_tempo": dict(bpm=93.5, major=True, transpose=-5),
}


def _make(tmp: Path, name: str, **kw) -> Path:
    importlib.reload(make_test_song)
    make_test_song.configure(**{**dict(bpm=112.0, transpose=0, major=False, meter=4, drift_ms=0.0), **kw})
    wav = tmp / f"{name}.wav"
    make_test_song.main(wav)
    return wav


@pytest.mark.parametrize("name", list(VARIANTS))
def test_no_stems(tmp_path, name):
    wav = _make(tmp_path, name, **VARIANTS[name])
    res = run(wav, tmp_path / "out", name, stems=False)
    rc = evaluate.main(str(wav.with_suffix(".truth.json")), res["out_dir"])
    assert rc == 0


@pytest.mark.skipif(os.environ.get("TEARDOWN_FULL") != "1", reason="set TEARDOWN_FULL=1 to run Demucs tests")
@pytest.mark.parametrize("name", list(VARIANTS))
def test_with_stems(tmp_path, name):
    wav = _make(tmp_path, name, **VARIANTS[name])
    res = run(wav, tmp_path / "out", name, stems=True)
    assert evaluate.main(str(wav.with_suffix(".truth.json")), res["out_dir"]) == 0


def test_bundle_layout(tmp_path):
    wav = _make(tmp_path, "layout")
    res = run(wav, tmp_path / "out", "layout", stems=False)
    out = Path(res["out_dir"])
    a = json.loads((out / "analysis.json").read_text())
    assert (out / "Song Map.md").exists()
    assert (tmp_path / "out" / a["zip"]).exists()
    mf = mido.MidiFile(str(out / a["files"]["all_midi"]))
    assert mf.type == 1, "Ableton splits Type 1 MIDI files into one track per part"
    names = [t.name for t in mf.tracks]
    assert "Drums" in names and "Chords" in names
    tempos = [m for m in mf.tracks[0] if m.type == "set_tempo"]
    assert abs(mido.tempo2bpm(tempos[0].tempo) - a["bpm"]) < 0.01
    # first downbeat of the song lands exactly on a bar line in the padded audio
    import soundfile as sf
    info = sf.info(str(out / a["files"]["reference"]))
    lead_beats = a["lead_in_bars"] * a["beats_per_bar"]
    assert abs(a["audio_pad_s"] + a["first_downbeat_s"] - lead_beats * 60 / a["bpm"]) < 0.002
    assert info.samplerate == 44100


def test_part_transcription(tmp_path):
    """Melody/harmony split and bass cleanup on isolated synthetic parts (no Demucs needed)."""
    import numpy as np
    import soundfile as sf
    from notes_eval import score
    from teardown.rhythm import Grid
    from teardown.transcribe import pitched_parts
    from teardown import audio as A

    importlib.reload(make_test_song)
    make_test_song.configure()
    wav = tmp_path / "parts.wav"
    make_test_song.main(wav, tmp_path / "stems")
    truth = json.loads(wav.with_suffix(".truth.json").read_text())
    grid = Grid(bpm=truth["bpm"], beats=np.array(truth["beat_times"]), beats_per_bar=4, tempo_stable=True,
                tempo_drift_ms=0)
    load = lambda n: A.read(A.to_wav(tmp_path / "stems" / f"{n}.wav", A.tmpdir()))
    notes = truth["notes"]
    f1 = lambda det, tru: score([(n.start, n.dur, n.pitch) for n in det], [tuple(x) for x in tru])[2]

    vox_truth = [x for x in notes["melody"] if 16 <= x[0] < 48 or 80 <= x[0] < 112]
    assert f1(pitched_parts("vocals", load("vox"), grid, tmp_path)["vocals"], vox_truth) >= 0.9
    assert f1(pitched_parts("bass", load("bass"), grid, tmp_path)["bass"], notes["bass"]) >= 0.9

    # pads + synth lead in one stem, like Demucs' "other"
    pad, lead = load("pad"), load("lead")
    parts = pitched_parts("other", pad + lead, grid, tmp_path, [b * 4 for b in range(40)])
    chorus_truth = [x for x in notes["melody"] if 48 <= x[0] < 80 or 112 <= x[0] < 144]
    assert f1(parts["other_lead"], chorus_truth) >= 0.85
    assert f1(parts["other_harmony"], notes["pad"]) >= 0.85


@pytest.mark.skipif(os.environ.get("TEARDOWN_FULL") != "1", reason="downloads the piano model; set TEARDOWN_FULL=1")
@pytest.mark.parametrize("args", [dict(bpm=72), dict(bpm=72, drift=6, transpose=3, minor=True), dict(bpm=112, transpose=-2)])
def test_piano_song(tmp_path, args):
    """Solo piano: tempo (no ballad doubling), beats, smooth tempo map, notes."""
    import make_piano_song
    import piano_eval
    a = dict(bpm=76, drift=0.0, transpose=0, minor=False, bars=24, seed=3)
    a.update(args)
    wav = tmp_path / "piano.wav"
    make_piano_song.main(wav, a["bpm"], a["drift"], a["transpose"], a["minor"], a["bars"], a["seed"])
    res = run(wav, tmp_path / "out", "piano", tags=False, piano_mode="on")
    assert piano_eval.main(str(wav.with_suffix(".truth.json")), res["out_dir"]) in (0, 1)
    truth = json.loads(wav.with_suffix(".truth.json").read_text())
    import numpy as np
    true_bpm = 60 / float(np.median(np.diff(truth["beat_times"])))
    assert abs(res["bpm"] / true_bpm - 1) < 0.03
    est, _ = piano_eval.kit_notes_seconds(Path(res["out_dir"]))
    assert piano_eval.note_f1(est, [tuple(x) for x in truth["notes_s"]])[2] >= 0.85
