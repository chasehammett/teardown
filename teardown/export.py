"""Write the Ableton bundle: grid-aligned stems, MIDI parts, multitrack MIDI, Song Map."""
from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path
from typing import Dict, List

import mido
import numpy as np

from . import audio as A
from .harmony import QUALITIES, Chord, Key, spell
from .rhythm import Grid
from .structure import Section
from .transcribe import Note

PPQ = 480

STEM_WORD = {"other": "Synth", "piano": "Keys", "guitar": "Guitar"}


def part_order(keys, names: Dict[str, str] | None = None):
    """(key, track label) in the order a producer would lay out the session.

    names: optional {stem: instrument name} from the instrument tagger, e.g. {"other": "Strings"}."""
    names = names or {}
    word = lambda stem: names.get(stem) or STEM_WORD.get(stem, stem.title())
    out = [("drums", "Drums"), ("bass", "Bass"), ("melody", "Melody (topline)"), ("vocals", "Lead Vocal"),
           ("piano", f"{word('piano')} (all notes)")]
    for stem in ("other", "piano", "guitar"):
        out.append((f"{stem}_lead", f"{word(stem)} Lead"))
    out.append(("chords", "Chords"))
    for stem in ("other", "piano", "guitar"):
        unnamed_other = stem == "other" and not names.get("other")
        out.append((f"{stem}_harmony", f"{word(stem)} {'Pads-Harmony' if unnamed_other else 'Harmony'}"))
    out.append(("bass_guide", "Bass Guide (chord roots)"))
    return [(k, lbl) for k, lbl in out if k in keys]



def music_start(mix: np.ndarray, first_note: float | None = None) -> float:
    """When the music starts: the first moment clearly above the file's own opening noise floor
    (room hiss, tape noise), never later than the first transcribed note."""
    y = A.mono(mix)
    hop = 512
    if len(y) < 2048 + hop * 4:
        return 0.0
    frames = np.lib.stride_tricks.sliding_window_view(y[: len(y) // hop * hop], 2048)[::hop]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)) + 1e-12
    db = 20 * np.log10(rms / rms.max())
    opening = db[: max(1, int(3.0 * A.SR / hop))]
    thr = max(-45.0, float(np.percentile(opening, 5)) + 15.0)
    above = np.nonzero(db > thr)[0]
    t = above[0] * hop / A.SR if len(above) else 0.0
    if first_note is not None:
        t = min(t, first_note - 0.1)
    return max(0.0, t - 0.03)


def lead_in_beats(grid: Grid, start: float = 0.0) -> float:
    """Whole bars placed before the first downbeat so a pickup that starts at `start` fits on the grid."""
    b0 = float(grid.time_to_beat(start))
    if b0 > -0.02:
        return 0.0
    bars = math.ceil(-b0 / grid.beats_per_bar - 1e-6)
    return float(bars * grid.beats_per_bar)


def audio_pad_seconds(grid: Grid, lead: float) -> float:
    """Seconds to add (positive) or trim (negative) at the start of the audio so that project beat 0
    (= `lead` beats before the first downbeat) is the first sample of the exported files."""
    return -float(grid.beat_to_time(-lead))


def chord_notes(chords: List[Chord]) -> List[Note]:
    """Voice-led close voicings around middle C."""
    out, prev = [], None
    for c in chords:
        if c.root is None:
            continue
        pcs = [(c.root + i) % 12 for i in QUALITIES[c.quality][0]]
        cands = []
        for inv in range(len(pcs)):
            order = pcs[inv:] + pcs[:inv]
            for base in range(52, 68):
                if base % 12 != order[0]:
                    continue
                v, last = [], base - 1
                for pc in order:
                    n = last + 1
                    while n % 12 != pc:
                        n += 1
                    v.append(n)
                    last = n
                if v[-1] <= 79:
                    cands.append(v)
        if prev is None:
            voicing = min(cands, key=lambda v: abs(np.mean(v) - 62))
        else:
            voicing = min(cands, key=lambda v: sum(min(abs(a - b) for b in prev) for a in v) + abs(np.mean(v) - 62) * 0.3)
        prev = voicing
        for p in voicing:
            out.append(Note(c.start_beat, c.beats, p, 80))
    return out


def bass_guide(chords: List[Chord]) -> List[Note]:
    out = []
    for c in chords:
        if c.root is None:
            continue
        pc = c.bass if c.bass is not None else c.root
        p = 36 + pc if pc >= 4 else 48 + pc  # keep in E1..D#2 range
        out.append(Note(c.start_beat, c.beats, p, 90))
    return out


def _track(name: str, notes: List[Note], lead: float, channel: int = 0, cc=None) -> mido.MidiTrack:
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("track_name", name=name, time=0))
    ev = []
    for beat, ctl, val in (cc or []):
        at = int(round((beat + lead) * PPQ))
        if at >= 0:
            ev.append((at, 0, mido.Message("control_change", control=ctl, value=int(val), channel=channel)))
    for n in notes:
        s = int(round((n.start + lead) * PPQ))
        e = int(round((n.start + n.dur + lead) * PPQ))
        if e <= s:
            e = s + PPQ // 8
        if s < 0:
            continue
        ev.append((s, 1, mido.Message("note_on", note=int(np.clip(n.pitch, 0, 127)), velocity=int(np.clip(n.vel, 1, 127)), channel=channel)))
        ev.append((e, 0, mido.Message("note_off", note=int(np.clip(n.pitch, 0, 127)), velocity=0, channel=channel)))
    ev.sort(key=lambda x: (x[0], x[1]))
    t = 0
    for at, _, msg in ev:
        tr.append(msg.copy(time=at - t))
        t = at
    tr.append(mido.MetaMessage("end_of_track", time=0))
    return tr


def _conductor(grid: Grid, sections: List[Section], lead: float, tempo_map: bool) -> mido.MidiTrack:
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("track_name", name="Tempo", time=0))
    tr.append(mido.MetaMessage("time_signature", numerator=grid.beats_per_bar, denominator=4, time=0))
    ev = [(0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(grid.bpm)))]
    if tempo_map and len(grid.beats) > 2:
        d = np.diff(grid.beats)
        for i, dt in enumerate(d):
            bpm = float(np.clip(60.0 / dt, 30, 300))
            ev.append((int(round((i + lead) * PPQ)), mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm))))
    for s in sections:
        ev.append((int(round((s.start_bar * grid.beats_per_bar + lead) * PPQ)), mido.MetaMessage("marker", text=s.name)))
    ev.sort(key=lambda x: x[0])
    t = 0
    for at, msg in ev:
        tr.append(msg.copy(time=max(0, at - t)))
        t = max(t, at)
    tr.append(mido.MetaMessage("end_of_track", time=0))
    return tr


def write_midi(path: Path, tracks: List[mido.MidiTrack]):
    mf = mido.MidiFile(type=1, ticks_per_beat=PPQ)
    mf.tracks.extend(tracks)
    path.parent.mkdir(parents=True, exist_ok=True)
    mf.save(str(path))


def bars_table(chords: List[Chord], grid: Grid, nbars: int) -> List[List[str]]:
    """For each bar, the chord names sounding in it (in order)."""
    bpb = grid.beats_per_bar
    bars: List[List[str]] = [[] for _ in range(nbars)]
    for c in chords:
        for b in range(c.start_beat, c.start_beat + c.beats):
            bar = b // bpb
            if 0 <= bar < nbars and (not bars[bar] or bars[bar][-1] != c.name):
                bars[bar].append(c.name)
    for i in range(nbars):
        if not bars[i]:
            bars[i] = [bars[i - 1][-1] if i and bars[i - 1] else "N.C."]
    return bars


def build(out_dir: Path, title: str, mix: np.ndarray, stems: Dict[str, np.ndarray], grid: Grid, key: Key,
          chords: List[Chord], sections: List[Section], instruments: List[dict],
          parts: Dict[str, List[Note]], quantized: Dict[str, List[Note]], drum_pat: dict,
          duration: float, warnings: List[str], inst_names: Dict[str, str] | None = None,
          controls: Dict[str, list] | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    starts = [float(grid.beat_to_time(min(n.start for n in v))) for v in parts.values() if v]
    lead = lead_in_beats(grid, music_start(mix, min(starts) if starts else None))
    lead_bars = int(lead // grid.beats_per_bar)
    pad = audio_pad_seconds(grid, lead)
    tempo_map = not grid.tempo_stable
    bpm_str = f"{grid.bpm:.2f}".rstrip("0").rstrip(".")

    # ---- Audio ----
    pad_n = int(round(pad * A.SR))

    def padded(x):
        return np.pad(x, ((0, 0), (pad_n, 0))) if pad_n >= 0 else x[:, -pad_n:]
    stem_files = {}
    A.write(out_dir / "Audio" / f"00 Reference Mix [{bpm_str} BPM].wav", padded(mix))
    for i, name in enumerate(["drums", "bass", "guitar", "piano", "other", "vocals"], start=1):
        if name in stems:
            inst = next((d for d in instruments if d["stem"] == name), None)
            if inst is not None and not inst["present"]:
                continue
            nm = (inst_names or {}).get(name)
            label = name.title() if not nm or nm.lower() == name else f"{name.title()} - {nm}"
            fn = f"{i:02d} {label} [{bpm_str} BPM].wav"
            A.write(out_dir / "Audio" / fn, padded(stems[name]))
            stem_files[name] = f"Audio/{fn}"

    # ---- MIDI ----
    parts = dict(parts)
    parts["chords"] = chord_notes(chords)
    parts["bass_guide"] = bass_guide(chords)
    quantized = dict(quantized)
    quantized["chords"] = parts["chords"]
    quantized["bass_guide"] = parts["bass_guide"]
    midi_files = {}
    all_tracks = [_conductor(grid, sections, lead, tempo_map)]
    all_raw = [_conductor(grid, sections, lead, tempo_map)]
    n = 1
    for key_name, label in part_order(set(quantized), inst_names):
        notes_q = quantized.get(key_name) or []
        if not notes_q:
            continue
        # Drifting / rubato tempo: snapping to a wobbly grid moves notes off the audio; keep real timing
        # (the tempo map in the file keeps it in sync in Live). Steady tempo: quantized.
        part_notes = notes_q
        if tempo_map and key_name in parts and key_name not in ("chords", "bass_guide", "drums"):
            part_notes = parts[key_name]
        ch = 9 if key_name == "drums" else 0
        fn = f"MIDI/{n:02d} {label}.mid"
        cc = (controls or {}).get(key_name)
        write_midi(out_dir / fn, [_conductor(grid, [], lead, tempo_map), _track(label, part_notes, lead, ch, cc)])
        midi_files[key_name] = fn
        all_tracks.append(_track(label, notes_q, lead, ch, cc))
        all_raw.append(_track(label, parts.get(key_name) or notes_q, lead, ch, cc))
        n += 1
    write_midi(out_dir / "MIDI" / "All Parts (quantized).mid", all_tracks)
    write_midi(out_dir / "MIDI" / "All Parts (as played).mid", all_raw)

    # ---- Analysis JSON ----
    nbars = max(1, len(grid.beats) // grid.beats_per_bar)
    bar_chords = bars_table(chords, grid, nbars)
    sec_out = []
    for s in sections:
        prog = [" ".join(bar_chords[b]) for b in range(s.start_bar, min(nbars, s.start_bar + s.bars))]
        d = s.to_dict()
        d.update({"ableton_bar": 1 + lead_bars + s.start_bar,
                  "start_time": round(float(grid.beat_to_time(s.start_bar * grid.beats_per_bar)), 2),
                  "progression": prog})
        sec_out.append(d)

    def rng(notes):
        if not notes:
            return None
        ps = [n.pitch for n in notes]
        return f"{_nn(min(ps))} to {_nn(max(ps))}"

    analysis = {
        "title": title,
        "duration": round(duration, 2),
        "bpm": round(grid.bpm, 2),
        "bpm_alternatives": grid.bpm_alternatives,
        "tempo_stable": grid.tempo_stable,
        "tempo_drift_ms": round(grid.tempo_drift_ms, 1),
        "time_signature": f"{grid.beats_per_bar}/4",
        "meter_confidence": round(grid.meter_confidence, 2),
        "downbeat_confidence": round(grid.downbeat_confidence, 2),
        "first_downbeat_s": round(grid.first_downbeat, 3),
        "lead_in_bars": lead_bars,
        "audio_pad_s": round(pad, 4),
        "key": {"name": key.name, "tonic": spell(key.tonic, key), "mode": key.mode, "camelot": key.camelot,
                "confidence": round(key.confidence, 2), "alternatives": key.alternatives},
        "sections": sec_out,
        "chords": [c.to_dict() for c in chords],
        "bars": bar_chords,
        "beats_per_bar": grid.beats_per_bar,
        "beat_times": [round(float(b), 4) for b in grid.beats],
        "instruments": instruments,
        "drum_pattern": drum_pat,
        "ranges": {stem: rng([n for k, v in parts.items() if k == stem or k.startswith(stem + "_") for n in v])
                   for stem in ("bass", "vocals", "piano", "guitar", "other")},
        "note_counts": {k: len(v) for k, v in quantized.items()},
        "files": {"stems": stem_files, "midi": midi_files,
                  "all_midi": "MIDI/All Parts (quantized).mid",
                  "all_midi_raw": "MIDI/All Parts (as played).mid",
                  "reference": f"Audio/00 Reference Mix [{bpm_str} BPM].wav"},
        "warnings": warnings,
    }
    (out_dir / "analysis.json").write_text(json.dumps(analysis, indent=2))
    (out_dir / "Song Map.md").write_text(song_map_md(analysis))

    # ---- Zip ----
    zpath = out_dir.parent / f"{out_dir.name}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                z.write(p, Path(out_dir.name) / p.relative_to(out_dir))
    analysis["zip"] = zpath.name
    (out_dir / "analysis.json").write_text(json.dumps(analysis, indent=2))
    return analysis


def _nn(p: int) -> str:
    # Ableton octave naming: MIDI 60 = C3
    return f"{['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'][p % 12]}{p // 12 - 2}"


def song_map_md(a: dict) -> str:
    L = []
    L.append(f"# {a['title']}\n")
    k = a["key"]
    L.append(f"**Key** {k['name']} (Camelot {k['camelot']}, confidence {k['confidence']:.0%})  ")
    L.append(f"**Tempo** {a['bpm']} BPM ({'steady' if a['tempo_stable'] else 'drifts, tempo map included'})  ")
    L.append(f"**Time signature** {a['time_signature']}  ")
    m, s = divmod(int(a["duration"]), 60)
    L.append(f"**Length** {m}:{s:02d}  ")
    if k["alternatives"]:
        L.append(f"_Other key candidates: {', '.join(k['alternatives'])}. Half/double time: {', '.join(str(x) for x in a['bpm_alternatives'])} BPM._\n")

    L.append("\n## Ableton setup\n")
    L.append(f"1. New Live Set. Set tempo to **{a['bpm']}** and time signature to **{a['time_signature']}**.")
    if a["tempo_stable"]:
        L.append("2. In Arrangement View, drag `MIDI/All Parts (quantized).mid` onto an empty MIDI track at bar 1. "
                 "Live splits it into one track per part.")
    else:
        L.append("2. The tempo moves in this song. In Arrangement View, drag `MIDI/All Parts (as played).mid` onto an "
                 "empty MIDI track at bar 1 and click **Yes** when Live asks to import tempo: the tempo map makes "
                 "the grid follow the performance. (The quantized file is there too, snapped to that same grid.)")
    L.append("3. Select all files in `Audio/` and drag them to bar 1 (hold Cmd/Ctrl to put each on its own track). "
             "Turn **Warp off** on each clip: the files are already padded so the first downbeat lands on a bar line.")
    L.append("4. Load a Drum Rack on Drums (C1 kick, D1 snare, F#1 hat), a bass synth on Bass, a lead on "
             "Melody (topline), and keys/pads on Chords or the Harmony tracks.")
    L.append("5. Use the stems as reference, mute them as you replace each part with your own sound.")
    if a["lead_in_bars"]:
        L.append(f"\n_The song has {a['lead_in_bars']} bar(s) of lead-in before the first downbeat, so the first full bar is Ableton bar {1 + a['lead_in_bars']}._")

    L.append("\n## Arrangement\n")
    L.append("| Section | Ableton bar | Bars | Time | Energy | Same as |")
    L.append("|---|---|---|---|---|---|")
    for s in a["sections"]:
        t = int(s["start_time"])
        L.append(f"| {s['name']} | {s['ableton_bar']} | {s['bars']} | {t // 60}:{t % 60:02d} | {'▮' * max(1, round(s['energy'] * 5))} | {s['label']} |")

    L.append("\n## Chord chart\n")
    roman = {c["name"]: c["roman"] for c in a["chords"] if c["root"] is not None}
    for s in a["sections"]:
        L.append(f"**{s['name']}** (bar {s['ableton_bar']})  ")
        prog = s["progression"]
        rows = [prog[i:i + 4] for i in range(0, len(prog), 4)]
        for r in rows:
            L.append("`| " + " | ".join(f"{x:<7}" for x in r) + " |`  ")
        uniq = list(dict.fromkeys(n for bar in prog for n in bar.split()))
        L.append("_" + "  ".join(f"{n} = {roman.get(n, '')}" for n in uniq if n in roman) + "_\n")

    if a.get("drum_pattern"):
        d = a["drum_pattern"]
        L.append("## Main drum groove (16ths)\n")
        L.append("```")
        L.append("       " + "".join(str(i // 4 + 1) if i % 4 == 0 else " " for i in range(len(d['kick']))))
        L.append(f"Hat    {d['hat']}")
        L.append(f"Snare  {d['snare']}")
        L.append(f"Kick   {d['kick']}")
        L.append("```")
        L.append(f"_Matches {d['bars_matching']} of {d['bars_with_drums']} bars with drums._\n")

    L.append("## Instruments\n")
    names = [s["name"] for s in a["sections"]]
    L.append("| Part | Sounds like | Tone | Range | " + " | ".join(names) + " |")
    L.append("|---|---|---|---|" + "---|" * len(names))
    for ins in a["instruments"]:
        cells = ["●" if ins["by_section"].get(n, 0) > 0.5 else ("◐" if ins["by_section"].get(n, 0) > 0.15 else "·") for n in names]
        if not ins["present"]:
            continue
        like = ", ".join(n["name"] + (" (maybe)" if n.get("weak") or n["confidence"] < 0.2 else "")
                         for n in ins.get("names", [])) or "?"
        L.append(f"| {ins['label']} | {like} | {ins['tone']} | {a['ranges'].get(ins['stem']) or ''} | " + " | ".join(cells) + " |")
    L.append("\n● playing most of the section · ◐ some of it · not playing\n")
    changes = [(i["label"], sec, nm) for i in a["instruments"] if i["present"]
               for sec, nm in (i.get("names_by_section") or {}).items() if nm]
    if changes:
        L.append("**What's playing by section** (instrument guesses from each stem)\n")
        for s in a["sections"]:
            items = [f"{lbl}: {', '.join(nm)}" for lbl, sec, nm in changes if sec == s["name"]]
            if items:
                L.append(f"- {s['name']}: " + "; ".join(items))
        L.append("")

    if a["warnings"]:
        L.append("## Notes\n")
        for w in a["warnings"]:
            L.append(f"- {w}")
    L.append("\n_Machine transcription. Treat it as a map to check by ear, not a score._")
    return "\n".join(L) + "\n"
