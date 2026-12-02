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
FORM = [("Intro", INTRO, dict(drums=False, bass=False, lead=False, amp=0.5)),
        ("Verse", VERSE, dict(drums=True, bass=True, lead=False, amp=0.7)),
        ("Chorus", CHORUS, dict(drums=True, bass=True, lead=True, amp=1.0)),
        ("Verse", VERSE, dict(drums=True, bass=True, lead=False, amp=0.7)),
        ("Chorus", CHORUS, dict(drums=True, bass=True, lead=True, amp=1.0)),
        ("Outro", INTRO, dict(drums=False, bass=True, lead=False, amp=0.5))]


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
            ("Verse", VERSE, dict(drums=True, bass=True, lead=False, amp=0.7)),
            ("Chorus", CHORUS, dict(drums=True, bass=True, lead=True, amp=1.0)),
            ("Verse", VERSE, dict(drums=True, bass=True, lead=False, amp=0.7)),
            ("Chorus", CHORUS, dict(drums=True, bass=True, lead=True, amp=1.0)),
            ("Outro", INTRO, dict(drums=False, bass=True, lead=False, amp=0.5))]


METER, TRANSPOSE, MAJOR, DRIFT = 4, 0, False, 0.0
NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def chord_name(ch):
    root, iv = CHORDS[ch]
    return NAMES[(root + TRANSPOSE) % 12] + ("m" if iv[1] == 3 else "")


def main(out: Path):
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
    pad, bass, drums, lead = (np.zeros(N) for _ in range(4))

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
            sig = lowpass(sig, 2500) * env(n, 0.03, 0.08) * 0.18 * opt["amp"]
            place(pad, sig, t)
            if opt["bass"]:
                m = 24 + root if root >= 4 else 36 + root  # E1..D#2
                for e in range(METER * 2):
                    nn = int(0.5 * BEAT * SR * 0.9)
                    s = lowpass(saw(hz(m), nn), 500) * env(nn, 0.004, 0.03) * 0.5 * opt["amp"]
                    place(bass, s, T(b0 + e * 0.5))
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
            if opt["lead"]:
                # simple melody: chord tones in quarter notes, octave 5
                for b in range(METER):
                    m = 64 + ((root + iv[b % 3] - 4) % 12) + 12
                    nn = int(BEAT * SR * 0.85)
                    tt = np.arange(nn) / SR
                    s = np.sin(2 * np.pi * hz(m) * tt + 0.3 * np.sin(2 * np.pi * 5.5 * tt)) * env(nn, 0.01, 0.05)
                    place(lead, s * 0.22, T(b0 + b))
            truth_bars.append(chord_name(ch))
            bar += 1

    mix = pad + bass + drums * 0.8 + lead
    mix = mix / np.max(np.abs(mix)) * 0.9
    stereo = np.stack([mix, mix], axis=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), stereo, SR, subtype="PCM_16")
    tonic = NAMES[((7 if MAJOR else 4) + TRANSPOSE) % 12]
    truth = {"bpm": BPM, "key": f"{tonic} {'major' if MAJOR else 'minor'}", "time_signature": f"{METER}/4",
             "first_downbeat_s": t_bar1, "drift_ms": DRIFT,
             "beat_times": [round(T(b), 4) for b in range(total_bars * METER)],
             "bars": truth_bars, "sections": truth_sections}
    out.with_suffix(".truth.json").write_text(json.dumps(truth, indent=2))
    print(f"wrote {out} ({dur:.1f}s)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="test_song.wav")
    ap.add_argument("--bpm", type=float, default=112.0)
    ap.add_argument("--transpose", type=int, default=0)
    ap.add_argument("--major", action="store_true")
    ap.add_argument("--meter", type=int, default=4)
    ap.add_argument("--drift", type=float, default=0.0, help="human tempo drift amount (ms)")
    a = ap.parse_args()
    configure(a.bpm, a.transpose, a.major, a.meter, a.drift)
    main(Path(a.out))
