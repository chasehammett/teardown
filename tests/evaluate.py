"""Score a Teardown bundle against the synthetic song's ground truth.

usage: python tests/evaluate.py test_song.truth.json "out/test_song - Teardown"
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mido


def notes(path: Path):
    mf = mido.MidiFile(str(path))
    out = []
    for tr in mf.tracks:
        t = 0
        for m in tr:
            t += m.time
            if m.type == "note_on" and m.velocity > 0:
                out.append((t / mf.ticks_per_beat, m.note))
    return out


def main(truth_path: str, bundle: str) -> int:
    truth = json.loads(Path(truth_path).read_text())
    b = Path(bundle)
    a = json.loads((b / "analysis.json").read_text())
    lead = a["lead_in_bars"]
    res = {}
    import numpy as np
    true_bpm = round(60 / float(np.median(np.diff(truth["beat_times"]))), 2)  # median: drifting songs
    res["bpm"] = (a["bpm"], true_bpm, abs(a["bpm"] - true_bpm) < 0.5)
    kn = lambda k: k.replace("Db", "C#").replace("D#", "Eb").replace("Gb", "F#").replace("G#", "Ab").replace("A#", "Bb")
    res["key"] = (a["key"]["name"], truth["key"], kn(a["key"]["name"]) == kn(truth["key"]))
    res["meter"] = (a["time_signature"], truth["time_signature"], a["time_signature"] == truth["time_signature"])
    res["first_downbeat"] = (a["first_downbeat_s"], round(truth["first_downbeat_s"], 3),
                             abs(a["first_downbeat_s"] - truth["first_downbeat_s"]) < (0.035 if truth.get("drift_ms") else 0.010))

    import numpy as np
    tbt = np.array(truth["beat_times"])
    gbt = np.array(a["beat_times"])
    gbt = gbt[(gbt >= tbt[0] - 0.1) & (gbt <= tbt[-1] + 0.1)]
    hit = sum(1 for t in tbt if len(gbt) and np.min(np.abs(gbt - t)) < 0.035)
    res["beats_within_35ms"] = (f"{hit}/{len(tbt)}", "", hit / len(tbt) >= 0.95)
    bars = a["bars"]
    tb = truth["bars"]
    enh = {"Db": "C#", "D#": "Eb", "Gb": "F#", "G#": "Ab", "A#": "Bb"}
    def norm(c):
        r = c[:2] if len(c) > 1 and c[1] in "#b" else c[:1]
        return enh.get(r, r) + c[len(r):]
    hits = sum(1 for i, c in enumerate(tb) if i < len(bars) and [norm(x) for x in bars[i]] == [norm(c)])
    res["chord_bars"] = (f"{hits}/{len(tb)}", "", hits / len(tb) >= 0.9)

    tb_starts = [s["start_bar"] for s in truth["sections"]]
    got = [s["start_bar"] for s in a["sections"]]
    matched = sum(1 for s in tb_starts if any(abs(s - g) <= 1 for g in got))
    res["section_bounds"] = (got, tb_starts, matched == len(tb_starts) and len(got) == len(tb_starts))
    res["section_names"] = ([s["name"] for s in a["sections"]], [s["name"] for s in truth["sections"]], True)

    # Drums: in each drum bar of the truth (verse/chorus), kick on 1&3, snare on 2&4
    drum_file = b / a["files"]["midi"]["drums"]
    dn = notes(drum_file)
    bpb = int(truth["time_signature"].split("/")[0])
    kick_pos, snare_pos = ((0, 2), (1, 3)) if bpb == 4 else ((0,), (1, 2))
    expected, found = 0, 0
    false_pos = 0
    drum_bars = set()
    bar = 0
    for s in truth["sections"]:
        for k in range(s["bars"]):
            if s["name"] in ("Verse", "Chorus"):
                drum_bars.add(bar + k)
        bar += s["bars"]
    hit_set = {(round(t * 4) / 4, p) for t, p in dn}
    for br in drum_bars:
        base = (br + lead) * bpb
        for beat, pitch in [(k, 36) for k in kick_pos] + [(k, 38) for k in snare_pos]:
            expected += 1
            found += (base + beat, pitch) in hit_set
        for h in range(bpb * 2):
            expected += 1
            found += (base + h * 0.5, 42) in hit_set
    allowed = {(round(((br + lead) * bpb + x) * 4) / 4, p) for br in drum_bars
               for x, p in [(k, 36) for k in kick_pos] + [(2.5, 36)] + [(k, 38) for k in snare_pos]
               + [(h * 0.5, 42) for h in range(bpb * 2)]}
    allowed.add((lead * bpb - 1, 38))  # pickup snare
    false_pos = sum(1 for k in hit_set if k not in allowed)
    res["drum_recall"] = (f"{found}/{expected}", "", found / expected >= 0.85)
    res["drum_false_hits"] = (false_pos, f"of {len(hit_set)}", false_pos / max(1, len(hit_set)) < 0.1)

    # Bass: 8th notes on chord roots
    if "bass" in a["files"]["midi"]:
        names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
        alias = {"Db": "C#", "D#": "Eb", "Gb": "F#", "G#": "Ab", "A#": "Bb"}
        def pc(name):
            r = name[:2] if len(name) > 1 and name[1] in "#b" else name[:1]
            return names.index(alias.get(r, r))
        roots = {c: pc(c) for c in tb}
        bn = notes(b / a["files"]["midi"]["bass"])
        ok = sum(1 for t, p in bn if 0 <= int(t // bpb) - lead < len(tb) and p % 12 == roots[tb[int(t // bpb) - lead]])
        res["bass_pitch"] = (f"{ok}/{len(bn)}", "", ok / max(1, len(bn)) >= 0.85)

    width = max(len(k) for k in res)
    fails = 0
    for k, (got_, want, ok) in res.items():
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {k:<{width}}  got={got_}  {('want=' + str(want)) if want != '' else ''}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
