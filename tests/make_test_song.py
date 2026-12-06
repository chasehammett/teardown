"""Synthesize a test song with known ground truth.

112 BPM, E minor, 4/4, 0.4 s of silence + a 1-beat pickup before bar 1.
Form: Intro(4) Verse(8) Chorus(8) Verse(8) Chorus(8) Outro(4)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
BPM = 112.0
BEAT = 60 / BPM
LEAD_SILENCE = 0.4
PICKUP_BEATS = 1

NOTE = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}
CHORDS = {"Em": (4, [0, 3, 7]), "C": (0, [0, 4, 7]), "D": (2, [0, 4, 7]), "G": (7, [0, 4, 7]),
          "Bm": (11, [0, 3, 7]), "Am": (9, [0, 3, 7])}
VERSE = ["Em", "Em", "C", "D"] * 2
CHORUS = ["C", "D", "G", "Bm"] * 2
INTRO = ["Em", "Em", "C", "D"]
FORM = []  # set by configure()


def hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def env(n, a=0.005, r=0.05):
    e = np.ones(n)
    na, nr = int(a * SR), int(r * SR)
    if na:
        e[:na] = np.linspace(0, 1, na)
    if nr and nr < n:
        e[-nr:] *= np.linspace(1, 0, nr)
    return e


def saw(f, n, detune=0.0):
    t = np.arange(n) / SR
    out = np.zeros(n)
    for d in (-detune, 0, detune):
        ph = (t * f * (1 + d)) % 1.0
        out += 2 * ph - 1
    return out / 3


def lowpass(x, cutoff):
    from scipy.signal import butter, sosfilt
    sos = butter(2, cutoff / (SR / 2), output="sos")
    return sosfilt(sos, x)


def highpass(x, cutoff):
    from scipy.signal import butter, sosfilt
    sos = butter(2, cutoff / (SR / 2), btype="high", output="sos")
    return sosfilt(sos, x)


def kick(n):
    t = np.arange(n) / SR
    f = 50 + 90 * np.exp(-t * 35)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9)


def snare(n, rng):
    t = np.arange(n) / SR
    body = np.sin(2 * np.pi * 190 * t) * np.exp(-t * 25)
    noise = highpass(rng.standard_normal(n), 1500) * np.exp(-t * 18)
    return 0.6 * body + 0.5 * noise


def hat(n, rng):
    t = np.arange(n) / SR
    return highpass(rng.standard_normal(n), 8000) * np.exp(-t * 60) * 0.35


def bandpass(x, lo, hi):
    from scipy.signal import butter, sosfilt
    sos = butter(2, [lo / (SR / 2), hi / (SR / 2)], btype="band", output="sos")
    return sosfilt(sos, x)


def voice(f, n):
    """Formant-filtered pulse train with delayed vibrato: a rough sung 'ah'."""
    t = np.arange(n) / SR
    vib = 1 + 0.012 * np.sin(2 * np.pi * 5.5 * t) * np.clip((t - 0.15) / 0.2, 0, 1)
    ph = np.cumsum(f * vib / SR) % 1.0
    src = 2 * ph - 1
    out = 1.0 * bandpass(src, 650, 950) + 0.6 * bandpass(src, 1000, 1300) + 0.25 * bandpass(src, 2600, 3200)
    return out * env(n, 0.04, 0.06)


def synth_lead(f, n):
    t = np.arange(n) / SR
    sq = np.sign(np.sin(2 * np.pi * f * t)) * 0.6 + (2 * ((t * f * 1.003) % 1) - 1) * 0.4
    return lowpass(sq, 3200) * env(n, 0.006, 0.04)


# melody rhythm patterns (start beat, length in beats) for one 4/4 bar / one 3/4 bar
RHYTHMS_4 = [[(0, 1), (1, 0.5), (1.5, 0.5), (2, 1.5), (3.5, 0.5)],
             [(0, 0.5), (0.5, 0.5), (1, 1), (2, 2)],
             [(0, 1.5), (1.5, 0.5), (2, 1), (3, 1)],
             [(0, 2), (2, 1), (3, 0.5), (3.5, 0.5)]]
RHYTHMS_3 = [[(0, 1), (1, 0.5), (1.5, 0.5), (2, 1)], [(0, 2), (2, 1)]]


def write_melody(root, iv, key_tonic, major, bar_idx, lo, rng):
    """Chord tones on strong beats, scale steps on weak 8ths. Returns [(beat, dur, midi)]."""
    scale = [0, 2, 4, 5, 7, 9, 11] if major else [0, 2, 3, 5, 7, 8, 10]
    pcs_scale = {(key_tonic + d) % 12 for d in scale}
    chord_pcs = [(root + i) % 12 for i in iv]
    rhythms = RHYTHMS_4 if METER == 4 else RHYTHMS_3
    pat = rhythms[bar_idx % len(rhythms)]
    cands = lambda pcs: sorted(m for m in range(lo, lo + 13) if m % 12 in pcs)
    notes, prev = [], None
    for beat, dur in pat:
        strong = abs(beat - round(beat)) < 1e-6
        pool = cands(chord_pcs) if strong else cands(pcs_scale)
        if prev is None:
            m = pool[len(pool) // 2]
        else:
            near = sorted(pool, key=lambda x: (abs(x - prev), x))
            m = near[int(rng.integers(0, min(3, len(near))))]
            if m == prev and len(near) > 1:
                m = near[1]
        notes.append((beat, dur, m))
        prev = m
    return notes


def place(buf, sig, at):
    i = int(round(at * SR))
    j = min(len(buf), i + len(sig))
    if i < len(buf):
        buf[i:j] += sig[: j - i]


def configure(bpm=112.0, transpose=0, major=False, meter=4, drift_ms=0.0):
    """Mutate module-level song settings for a variant."""
    global BPM, BEAT, VERSE, CHORUS, INTRO, FORM, METER, TRANSPOSE, MAJOR, DRIFT
    BPM, BEAT, METER, TRANSPOSE, MAJOR, DRIFT = bpm, 60 / bpm, meter, transpose, major, drift_ms
    if major:  # G major: I V vi IV / IV V iii vi ... expressed as names, transposed later
        v, c = ["G", "D", "Em", "C"], ["C", "D", "Bm", "Em"]
    else:
        v, c = ["Em", "Em", "C", "D"], ["C", "D", "G", "Bm"]
    VERSE, CHORUS, INTRO = v * 2, c * 2, list(v)
    FORM = [("Intro", INTRO, dict(drums=False, bass=False, lead=False, amp=0.5)),
            ("Verse", VERSE, dict(drums=True, bass=True, lead=False, sing=True, amp=0.7)),
            ("Chorus", CHORUS, dict(drums=True, bass=True, lead=True, amp=1.0)),
            ("Verse", VERSE, dict(drums=True, bass=True, lead=False, sing=True, amp=0.7)),
            ("Chorus", CHORUS, dict(drums=True, bass=True, lead=True, amp=1.0)),
            ("Outro", INTRO, dict(drums=False, bass=True, lead=False, amp=0.5))]


METER, TRANSPOSE, MAJOR, DRIFT = 4, 0, False, 0.0
NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def chord_name(ch):
    root, iv = CHORDS[ch]
    return NAMES[(root + TRANSPOSE) % 12] + ("m" if iv[1] == 3 else "")


def main(out: Path, stems_dir: Path | None = None):
    rng = np.random.default_rng(7)
    # beat clock with optional human drift (random walk on the beat period)
    total_beats = sum(len(p) for _, p, _ in FORM) * METER + 64
    periods = np.full(total_beats, BEAT)
    if DRIFT:
        walk = np.cumsum(rng.standard_normal(total_beats)) * (DRIFT / 1000) / 6
        periods = BEAT + np.clip(walk, -0.06 * BEAT, 0.06 * BEAT)
    beat_t = np.r_[0, np.cumsum(periods)]
    total_bars = sum(len(p) for _, p, _ in FORM)
    t_bar1 = LEAD_SILENCE + PICKUP_BEATS * BEAT
    T = lambda beat: t_bar1 + float(np.interp(beat, np.arange(len(beat_t)), beat_t))
    dur = T(total_bars * METER) + 2.0
    N = int(dur * SR)
    pad, bass, drums, lead, vox = (np.zeros(N) for _ in range(5))
    truth_notes = {"melody": [], "pad": [], "bass": []}
    key_tonic = ((7 if MAJOR else 4) + TRANSPOSE) % 12
    mrng = np.random.default_rng(11)

    # pickup: a single snare + pad hit on the beat before bar 1
    place(drums, snare(int(0.3 * SR), rng) * 0.6, LEAD_SILENCE)

    bar = 0
    truth_bars, truth_sections = [], []
    for name, prog, opt in FORM:
        truth_sections.append({"name": name, "start_bar": bar, "bars": len(prog)})
        for ch in prog:
            root, iv = CHORDS[ch]
            root = (root + TRANSPOSE) % 12
            b0 = bar * METER
            t = T(b0)
            n = int((T(b0 + METER) - t) * SR)
            # pad: triad around E3-E4
            sig = np.zeros(n)
            for i in iv:
                m = 52 + ((root + i - 4) % 12)
                sig += saw(hz(m), n, detune=0.004)
                truth_notes["pad"].append([b0, METER, m])
            sig = lowpass(sig, 2500) * env(n, 0.03, 0.08) * 0.18 * opt["amp"]
            place(pad, sig, t)
            if opt["bass"]:
                m = 24 + root if root >= 4 else 36 + root  # E1..D#2
                for e in range(METER * 2):
                    nn = int(0.5 * BEAT * SR * 0.9)
                    s = lowpass(saw(hz(m), nn), 500) * env(nn, 0.004, 0.03) * 0.5 * opt["amp"]
                    place(bass, s, T(b0 + e * 0.5))
                    truth_notes["bass"].append([b0 + e * 0.5, 0.45, m])
            if opt["drums"]:
                kicks = (0, 2) if METER == 4 else (0,)
                snares = (1, 3) if METER == 4 else (1, 2)
                for b in range(METER):
                    if b in kicks:
                        place(drums, kick(int(0.4 * SR)) * 0.9, T(b0 + b))
                    if b in snares:
                        place(drums, snare(int(0.3 * SR), rng) * 0.7, T(b0 + b))
                    for h in range(2):
                        place(drums, hat(int(0.08 * SR), rng), T(b0 + b + h * 0.5))
                if opt["amp"] == 1.0 and METER == 4:  # extra kick on the "and" of 3 in choruses
                    place(drums, kick(int(0.4 * SR)) * 0.8, T(b0 + 2.5))
            if opt.get("sing") or opt["lead"]:
                # Verses: a sung-ish formant voice around C4-C5. Choruses: a synth lead an octave up.
                lo = 60 if opt.get("sing") else 72
                for beat, nlen, m in write_melody(root, iv, key_tonic, MAJOR, bar, lo, mrng):
                    nn = int((T(b0 + beat + nlen) - T(b0 + beat)) * SR * 0.92)
                    if opt.get("sing"):
                        place(vox, voice(hz(m), nn) * 0.5, T(b0 + beat))
                    else:
                        place(lead, synth_lead(hz(m), nn) * 0.16, T(b0 + beat))
                    truth_notes["melody"].append([b0 + beat, nlen * 0.92, m])
            truth_bars.append(chord_name(ch))
            bar += 1

    mix = pad + bass + drums * 0.8 + lead + vox
    mix = mix / np.max(np.abs(mix)) * 0.9
    stereo = np.stack([mix, mix], axis=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), stereo, SR, subtype="PCM_16")
    tonic = NAMES[((7 if MAJOR else 4) + TRANSPOSE) % 12]
    truth = {"bpm": BPM, "key": f"{tonic} {'major' if MAJOR else 'minor'}", "time_signature": f"{METER}/4",
             "first_downbeat_s": t_bar1, "drift_ms": DRIFT,
             "beat_times": [round(T(b), 4) for b in range(total_bars * METER)],
             "bars": truth_bars, "sections": truth_sections, "notes": truth_notes}
    out.with_suffix(".truth.json").write_text(json.dumps(truth, indent=2))
    if stems_dir:
        stems_dir.mkdir(parents=True, exist_ok=True)
        for nm, sig in (("pad", pad), ("bass", bass), ("drums", drums), ("lead", lead), ("vox", vox)):
            sf.write(str(stems_dir / f"{nm}.wav"), np.stack([sig, sig], axis=1) * 0.9 / (np.max(np.abs(mix)) + 1e-9), SR)
    print(f"wrote {out} ({dur:.1f}s)")


configure()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="test_song.wav")
    ap.add_argument("--bpm", type=float, default=112.0)
    ap.add_argument("--transpose", type=int, default=0)
    ap.add_argument("--major", action="store_true")
    ap.add_argument("--meter", type=int, default=4)
    ap.add_argument("--drift", type=float, default=0.0, help="human tempo drift amount (ms)")
    ap.add_argument("--stems-dir", type=Path, help="also write each part as its own wav")
    a = ap.parse_args()
    configure(a.bpm, a.transpose, a.major, a.meter, a.drift)
    main(Path(a.out), a.stems_dir)
