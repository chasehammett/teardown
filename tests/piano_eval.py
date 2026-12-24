"""Score a kit made from tests/make_piano_song.py: tempo, beats, tempo-map smoothness, key, notes.

usage: python tests/piano_eval.py song.truth.json "out/song - Teardown"
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import mido
import numpy as np


def kit_notes_seconds(bundle: Path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from teardown.rhythm import Grid
    a = json.loads((bundle / "analysis.json").read_text())
    g = Grid(bpm=a["bpm"], beats=np.array(a["beat_times"]), beats_per_bar=a["beats_per_bar"],
             tempo_stable=a["tempo_stable"], tempo_drift_ms=0)
    lead = a["lead_in_bars"] * a["beats_per_bar"]
    mf = mido.MidiFile(str(bundle / "MIDI" / "All Parts (as played).mid"))
    names = [t.name for t in mf.tracks]
    full = [t for t in mf.tracks if "(all notes)" in (t.name or "")]
    skip = ("Tempo", "Drums", "Chords", "Bass Guide", "Melody", "Lead", "Harmony")
    tracks = full or [t for t in mf.tracks if t.name and not any(s in t.name for s in skip)]
    out = []
    for tr in tracks:
        t, on = 0, {}
        for m in tr:
            t += m.time
            if m.type == "note_on" and m.velocity > 0:
                on[m.note] = t
            elif m.type in ("note_off", "note_on") and m.note in on:
                s = on.pop(m.note)
                b0, b1 = s / mf.ticks_per_beat - lead, t / mf.ticks_per_beat - lead
                out.append((float(g.beat_to_time(b0)), float(g.beat_to_time(b1)), m.note))
    return out, names


def note_f1(est, ref, tol=0.05):
    used, hit = set(), 0
    for s, _, p in sorted(est):
        best = None
        for j, (ts, _, tp) in enumerate(ref):
            if j not in used and tp == p and abs(ts - s) <= tol and (best is None or abs(ts - s) < abs(ref[best][0] - s)):
                best = j
        if best is not None:
            used.add(best)
            hit += 1
    P = hit / len(est) if est else 0
    R = hit / len(ref) if ref else 0
    return P, R, (2 * P * R / (P + R) if P + R else 0)


def main(truth_path, bundle):
    truth = json.loads(Path(truth_path).read_text())
    b = Path(bundle)
    a = json.loads((b / "analysis.json").read_text())
    tb = np.array(truth["beat_times"])
    true_bpm = 60 / float(np.median(np.diff(tb)))
    gb = np.array(a["beat_times"])
    res = {}
    ratio = a["bpm"] / true_bpm
    res["tempo"] = (f"{a['bpm']} vs {true_bpm:.1f}", abs(ratio - 1) < 0.03)
    inr = (gb >= tb[0] - 0.1) & (gb <= tb[-1] + 0.1)
    hit = sum(1 for t in tb if len(gb) and np.min(np.abs(gb - t)) < 0.05)
    extra = int(inr.sum()) - hit
    res["beats within 50 ms"] = (f"{hit}/{len(tb)} (+{max(0, extra)} extra)", hit / len(tb) >= 0.9 and extra <= 0.1 * len(tb))
    jit = lambda bt: float(np.median(np.abs(np.diff(60 / np.diff(bt))))) if len(bt) > 3 else 0
    res["tempo map jumpiness (BPM/beat)"] = (f"{jit(gb[inr]):.2f} vs true {jit(tb):.2f}", jit(gb[inr]) <= max(1.0, 2 * jit(tb)))
    res["key"] = (f"{a['key']['name']} vs {truth['key']}", a["key"]["name"].replace("Db", "C#") == truth["key"].replace("Db", "C#"))
    res["first downbeat"] = (f"{a['first_downbeat_s']} vs {truth['first_downbeat_s']}", abs(a["first_downbeat_s"] - truth["first_downbeat_s"]) < 0.05)
    est, _ = kit_notes_seconds(b)
    P, R, F = note_f1(est, [tuple(x) for x in truth["notes_s"]])
    res["notes (as played)"] = (f"P={P:.2f} R={R:.2f} F1={F:.2f}", F >= 0.9)
    fails = 0
    for k, (v, ok) in res.items():
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {k:<32} {v}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
