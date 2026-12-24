"""Synthesize a solo pop-piano song with known beats, tempo and notes.

Left hand: broken-chord pattern (root, fifth, octave, third...). Right hand: a written melody.
Piano tone: inharmonic partials with pitch-dependent decay and a hammer click.
Optional human tempo drift (smooth random walk) and a closing ritardando.

usage: python tests/make_piano_song.py out.wav --bpm 72 --drift 4 --transpose 2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
PROG_MAJOR = [(0, [0, 4, 7]), (7, [0, 4, 7]), (9, [0, 3, 7]), (5, [0, 4, 7])]   # I V vi IV
PROG_MINOR = [(0, [0, 3, 7]), (8, [0, 4, 7]), (3, [0, 4, 7]), (10, [0, 4, 7])]  # i VI III VII


def piano_note(midi: int, dur: float, vel: float, rng) -> np.ndarray:
    f0 = 440.0 * 2 ** ((midi - 69) / 12)
    tail = 0.35
    n = int((dur + tail) * SR)
    t = np.arange(n) / SR
    B = 0.0004
    decay = 0.6 + 3.5 * np.exp(-(midi - 21) / 25)          # low notes ring longer
    sig = np.zeros(n)
    for k in range(1, 14):
        fk = k * f0 * np.sqrt(1 + B * k * k)
        if fk > SR / 2 - 500:
            break
        amp = (1 / k ** 1.1) * (0.6 + 0.4 * vel) ** (k / 4)
        sig += amp * np.sin(2 * np.pi * fk * t + rng.uniform(0, 6.28)) * np.exp(-t * k ** 0.7 / decay)
    # damper: release after the key is let go
    rel = np.ones(n)
    k0 = int(dur * SR)
    rel[k0:] = np.exp(-(t[k0:] - dur) / 0.08)
    click = rng.standard_normal(int(0.004 * SR)) * 0.15
    sig[: len(click)] += click
    att = np.minimum(1, t / 0.002)
    return sig * rel * att * vel * 0.25


def main(out: Path, bpm: float, drift: float, transpose: int, minor: bool, bars: int, seed: int):
    rng = np.random.default_rng(seed)
    beat = 60.0 / bpm
    total = bars * 4 + 8
    periods = np.full(total, beat)
    if drift:
        # smooth human drift: low-passed random walk, +- a few percent, plus a ritardando at the end
        walk = np.cumsum(rng.standard_normal(total)) * (drift / 1000)
        walk = np.convolve(walk, np.ones(8) / 8, mode="same")
        periods = beat * (1 + np.clip(walk, -0.08, 0.08))
        periods[-12:] *= np.linspace(1, 1.25, 12)
    lead = 0.6
    clock = lead + np.r_[0, np.cumsum(periods)]
    T = lambda b: float(np.interp(b, np.arange(len(clock)), clock))
    N = int((T(bars * 4) + 3) * SR)
    y = np.zeros(N)
    tonic = (0 + transpose) % 12
    prog = PROG_MINOR if minor else PROG_MAJOR
    scale = [0, 2, 3, 5, 7, 8, 10] if minor else [0, 2, 4, 5, 7, 9, 11]
    notes = []

    def play(b0, blen, m, vel):
        t0 = T(b0)
        d = T(b0 + blen) - t0
        s = piano_note(m, d, vel, rng)
        i = int(t0 * SR)
        j = min(N, i + len(s))
        y[i:j] += s[: j - i]
        notes.append([round(t0, 4), round(t0 + d, 4), m])

    prev = 72 + tonic
    for bar in range(bars):
        root, iv = prog[bar % 4]
        r = (tonic + root) % 12
        b0 = bar * 4
        lo = 36 + r if r < 8 else 24 + r
        pat = [lo, lo + 7, lo + 12, lo + iv[1] + 12, lo + 7, lo + 12, lo + iv[1] + 12, lo + 12]
        for e, m in enumerate(pat):     # left hand: 8th notes
            play(b0 + e * 0.5, 0.5, m, 0.55 + (0.1 if e % 2 == 0 else 0))
        rhythm = [(0, 1), (1, 0.5), (1.5, 0.5), (2, 1.5), (3.5, 0.5)] if bar % 2 == 0 else [(0, 1.5), (1.5, 0.5), (2, 2)]
        chord_pcs = [(r + i) % 12 for i in iv]
        for bb, ln in rhythm:            # right hand melody
            strong = bb == int(bb)
            pcs = chord_pcs if strong else [(tonic + d) % 12 for d in scale]
            cands = sorted((m for m in range(67, 86) if m % 12 in pcs), key=lambda m: abs(m - prev))
            m = cands[int(rng.integers(0, min(2, len(cands))))]
            play(b0 + bb, ln, m, 0.75)
            prev = m
    y = y / (np.max(np.abs(y)) + 1e-9) * 0.9
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), np.stack([y, y], axis=1), SR, subtype="PCM_16")
    beats = [round(T(b), 4) for b in range(bars * 4)]
    names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    truth = {"bpm": bpm, "key": f"{names[tonic]} {'minor' if minor else 'major'}", "time_signature": "4/4",
             "first_downbeat_s": beats[0], "beat_times": beats, "drift": drift, "notes_s": notes}
    out.with_suffix(".truth.json").write_text(json.dumps(truth))
    print(f"wrote {out} ({N / SR:.1f}s, {len(notes)} notes)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--bpm", type=float, default=76)
    ap.add_argument("--drift", type=float, default=0.0)
    ap.add_argument("--transpose", type=int, default=0)
    ap.add_argument("--minor", action="store_true")
    ap.add_argument("--bars", type=int, default=24)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    main(a.out, a.bpm, a.drift, a.transpose, a.minor, a.bars, a.seed)
