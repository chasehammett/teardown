"""Note-level scoring of a Teardown kit's MIDI against synthetic ground truth.

A detected note matches a true note when the pitch is equal and the onset is within `tol` beats.
Precision = matched / detected, recall = matched / true. Each true note can be matched once.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mido


def midi_notes(path: Path, lead_beats: float):
    mf = mido.MidiFile(str(path))
    out = []
    for tr in mf.tracks:
        t, on = 0, {}
        for m in tr:
            t += m.time
            if m.type == "note_on" and m.velocity > 0:
                on[m.note] = t
            elif m.type in ("note_off", "note_on") and m.note in on:
                s = on.pop(m.note)
                out.append((s / mf.ticks_per_beat - lead_beats, (t - s) / mf.ticks_per_beat, m.note))
    return out


def score(det, truth, tol=0.25, pitch_class=False):
    used = set()
    hit = 0
    for s, _, p in sorted(det):
        best = None
        for j, (ts, _, tp) in enumerate(truth):
            if j in used:
                continue
            same = (p % 12 == tp % 12) if pitch_class else p == tp
            if same and abs(ts - s) <= tol and (best is None or abs(ts - s) < abs(truth[best][0] - s)):
                best = j
        if best is not None:
            used.add(best)
            hit += 1
    P = hit / len(det) if det else 0.0
    R = hit / len(truth) if truth else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return P, R, F


def evaluate(truth_path, bundle, parts):
    """parts: {truth_name: [midi file names in MIDI/ (any that exist are merged)]}"""
    truth = json.loads(Path(truth_path).read_text())["notes"]
    b = Path(bundle)
    a = json.loads((b / "analysis.json").read_text())
    lead = a["lead_in_bars"] * a["beats_per_bar"]
    res = {}
    for tname, files in parts.items():
        det = []
        for f in files:
            p = b / "MIDI" / f
            if p.exists():
                det += midi_notes(p, lead)
        res[tname] = score(det, [tuple(x) for x in truth[tname]]) + (len(det), len(truth[tname]))
    return res


if __name__ == "__main__":
    import glob
    bundle = sys.argv[2]
    names = {Path(p).name for p in glob.glob(str(Path(bundle) / "MIDI" / "*.mid"))}
    print("MIDI files:", sorted(names))
    pick = lambda *keys: [n for n in names if any(k in n for k in keys) and not n.startswith("All")]
    parts = {"melody": pick(*sys.argv[3].split(",")) if len(sys.argv) > 3 else pick("Melody (topline)"),
             "pad": pick(*sys.argv[4].split(",")) if len(sys.argv) > 4 else pick("Harmony"),
             "bass": pick(" Bass.mid")}
    for k, (P, R, F, nd, nt) in evaluate(sys.argv[1], bundle, parts).items():
        print(f"{k:7} P={P:.2f} R={R:.2f} F1={F:.2f}  detected={nd} true={nt}  files={parts[k]}")
