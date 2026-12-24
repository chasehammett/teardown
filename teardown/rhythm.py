"""Tempo, beat grid, meter and downbeat estimation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import librosa
import numpy as np

from .audio import ANALYSIS_SR

HOP = 512


@dataclass
class Grid:
    bpm: float
    beats: np.ndarray            # beat times (s), first element is a downbeat
    beats_per_bar: int
    tempo_stable: bool
    tempo_drift_ms: float
    bpm_alternatives: List[float] = field(default_factory=list)
    meter_confidence: float = 0.0
    downbeat_confidence: float = 0.0

    @property
    def period(self) -> float:
        return 60.0 / self.bpm

    @property
    def first_downbeat(self) -> float:
        return float(self.beats[0])

    def time_to_beat(self, t):
        """Fractional beat position (0 = first downbeat). Extrapolates with the median period."""
        t = np.asarray(t, dtype=float)
        idx = np.arange(len(self.beats), dtype=float)
        pos = np.interp(t, self.beats, idx)
        before = t < self.beats[0]
        after = t > self.beats[-1]
        pos = np.where(before, (t - self.beats[0]) / self.period, pos)
        pos = np.where(after, idx[-1] + (t - self.beats[-1]) / self.period, pos)
        return pos

    def beat_to_time(self, b):
        b = np.asarray(b, dtype=float)
        idx = np.arange(len(self.beats), dtype=float)
        t = np.interp(b, idx, self.beats)
        t = np.where(b < 0, self.beats[0] + b * self.period, t)
        t = np.where(b > idx[-1], self.beats[-1] + (b - idx[-1]) * self.period, t)
        return t


def _band_onset(y: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    S = np.abs(librosa.stft(y, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=sr)
    band = (freqs >= lo) & (freqs < hi)
    return librosa.onset.onset_strength(S=librosa.amplitude_to_db(S[band] + 1e-10), sr=sr, hop_length=HOP)


def _sample(env: np.ndarray, times: np.ndarray, sr: int, win: int = 2) -> np.ndarray:
    frames = librosa.time_to_frames(times, sr=sr, hop_length=HOP)
    out = []
    for f in frames:
        a, b = max(0, f - win), min(len(env), f + win + 1)
        out.append(env[a:b].max() if b > a else 0.0)
    return np.array(out)


def beat_sync(feature: np.ndarray, beats: np.ndarray, sr: int, agg=np.median) -> np.ndarray:
    """One column per beat: aggregate of feature frames in [beat_i, beat_i+1)."""
    frames = librosa.time_to_frames(beats, sr=sr, hop_length=HOP)
    n = feature.shape[1]
    out = np.zeros((feature.shape[0], len(beats)), dtype=float)
    for k, f in enumerate(frames):
        a = int(np.clip(f, 0, n - 1))
        b = int(np.clip(frames[k + 1] if k + 1 < len(frames) else f + (frames[-1] - frames[-2] if len(frames) > 1 else 10), a + 1, n))
        out[:, k] = agg(feature[:, a:b], axis=1)
    return out


def _z(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else x * 0


def _comb_search(env: np.ndarray, fps: float, bpm0: float, duration: float):
    """Exact tempo + phase: maximise onset energy sampled on a perfect grid."""
    best = (-1.0, bpm0, 0.0)
    t_env = np.arange(len(env)) / fps
    for lo, hi, step in ((0.9, 1.1, 0.05), (None, None, 0.005)):
        if lo is None:
            c = best[1]
            cands = np.arange(c - 0.1, c + 0.1 + 1e-9, step)
        else:
            cands = np.arange(bpm0 * lo, bpm0 * hi, step)
        for bpm in cands:
            period = 60.0 / bpm
            phases = np.arange(0, period, 0.004)
            n = int(duration / period) + 1
            grid = phases[:, None] + np.arange(n)[None, :] * period
            vals = np.interp(grid, t_env, env, right=0.0).sum(axis=1) / n
            k = int(np.argmax(vals))
            if vals[k] > best[0]:
                best = (float(vals[k]), float(bpm), float(phases[k]))
    return best[1], best[2]


def _pll(env: np.ndarray, fps: float, start: float, period0: float, duration: float) -> np.ndarray:
    """Follow a drifting pulse from a confident starting beat, forwards and backwards."""
    t_env = np.arange(len(env)) / fps
    thr = np.percentile(env, 75)

    def run(direction):
        beats, b, per = [start], start, period0
        while True:
            pred = b + direction * per
            if pred < 0 or pred > duration:
                break
            win = 0.12 * per
            m = (t_env >= pred - win) & (t_env <= pred + win)
            if m.any():
                cand_t, cand_v = t_env[m], env[m]
                w = cand_v * np.exp(-0.5 * ((cand_t - pred) / (0.5 * win)) ** 2)
                k = int(np.argmax(w))
                nb = cand_t[k] if cand_v[k] > thr else pred
            else:
                nb = pred
            obs = abs(nb - b)
            per = float(np.clip(0.75 * per + 0.25 * obs, period0 * 0.9, period0 * 1.1))
            b = nb
            beats.append(b)
        return beats

    fwd = run(+1)
    bwd = run(-1)
    return np.array(sorted(set(bwd[1:] + fwd)))


def _smooth_beats(beats: np.ndarray, win: int = 7) -> np.ndarray:
    """Players speed up and slow down gradually; beat-to-beat jitter comes from the tracker landing on
    whichever note is nearest. Smooth the beat periods, then re-anchor to the detected beats."""
    if len(beats) < win + 3:
        return beats
    from scipy.ndimage import median_filter, uniform_filter1d
    per = np.diff(beats)
    per_s = uniform_filter1d(median_filter(per, size=5, mode="nearest"), size=win, mode="nearest")
    rebuilt = np.r_[0.0, np.cumsum(per_s)]
    return rebuilt + float(np.median(beats - rebuilt))


FAMILY_MARGIN = 0.12


def _drum_tempo(env: np.ndarray, fps: float, t0: float, duration: float, drums: np.ndarray) -> float:
    """Tempo for songs with drums, robust to the 2:3 / 3:4 and half/double locks common in EDM.

    1. Family: among t0 x {1, 3/2, 2/3, 4/3, 3/4}, the tempo whose 8th-note grid explains the strong
       drum hits best (above chance). An 8th grid can't contain a 3:2-related one, so this separates
       families without the finer-grid bias a 16th grid has.
    2. Octave: the reading nearest 130 BPM, unless the slower reading has a real backbeat (transcribed
       snares on alternate beats), as in hip-hop or a ballad with drums. 127-151 keeps the fast reading
       (dubstep/trap are counted at 140 even with a half-time feel).
    On 36 GiantSteps tracks with corrected tempos: 29/36 exact vs 12/36 before; 20/20 on the band,
    EDM-sample and real-track checks (tests/), including a drifting-tempo song."""
    import librosa
    t_env = np.arange(len(env)) / fps
    pk = librosa.util.peak_pick(env, pre_max=3, post_max=3, pre_avg=10, post_avg=10, delta=0.05, wait=3)
    if len(pk) < 16:
        return t0
    strong = t_env[pk][env[pk] > np.percentile(env[pk], 50)]
    best = None
    win = 8.0  # seconds: score the grid fit in short windows so a drifting tempo still fits
    for m in (1, 1.5, 2 / 3, 4 / 3, 0.75):
        c = t0 * m
        while c > 180:
            c /= 2
        while c < 75:
            c *= 2
        b, _ = _comb_search(env, fps, c, duration)
        sp = 60 / b / 2
        scores = []
        for w0 in np.arange(0, max(duration - win / 2, 1e-6), win / 2):
            hs = strong[(strong >= w0) & (strong < w0 + win)]
            if len(hs) < 6:
                continue
            phases = np.arange(0, sp, 0.004)
            d = np.abs(((hs[None, :] - phases[:, None]) / sp) - np.round((hs[None, :] - phases[:, None]) / sp)) * sp
            scores.append(float(np.max(np.mean(d < 0.025, axis=1))))
        if not scores:
            continue
        score = float(np.mean(scores)) - min(1.0, 0.05 / sp)
        if m == 1:
            score += FAMILY_MARGIN  # only leave the direct reading for a clearly better fit
        if best is None or score > best[0]:
            best = (score, b)
    if best is None:
        return t0
    fam = best[1]
    levels = [fam * f for f in (0.5, 1, 2) if 55 <= fam * f <= 210]
    fast = min(levels, key=lambda x: abs(np.log2(x / 130)))
    slow = fast / 2
    if slow >= 60 and not (127 <= fast <= 151):
        from .transcribe import SNARE
        from .transcribe import drums as transcribe_drums
        d44 = librosa.resample(drums, orig_sr=ANALYSIS_SR, target_sr=44100)
        sec = Grid(bpm=60.0, beats=np.arange(0, duration + 2, 1.0), beats_per_bar=4, tempo_stable=True,
                   tempo_drift_ms=0)
        hits = np.array([n.start for n in transcribe_drums(d44[None], sec) if n.pitch == SNARE])
        if len(hits) >= 8:
            b, ph = _comb_search(env, fps, slow, duration)
            P = 60 / b
            k = (hits - ph) / P
            on = hits[np.abs(k - np.round(k)) * P < 0.04]
            if len(on) >= 4 and len(on) / len(hits) >= 0.7:
                par = np.round((on - ph) / P).astype(int) % 2
                if max(np.mean(par == 0), np.mean(par == 1)) >= 0.75:
                    return b
    return fast


def estimate(mix: np.ndarray, drums: Optional[np.ndarray], harmonic: np.ndarray,
             duration: float, tempo_hint: Optional[float] = None, drum_gate: float = 0.15) -> Grid:
    """All inputs mono at ANALYSIS_SR."""
    sr = ANALYSIS_SR
    # Only treat the song as having drums if the drum stem carries real energy (not separation bleed)
    has_drums = drums is not None and float(np.sqrt(np.mean(drums ** 2))) > drum_gate * float(np.sqrt(np.mean(mix ** 2)) + 1e-12)
    perc_src = drums if has_drums else mix
    fine_hop = 128
    fps = sr / fine_hop
    env = librosa.onset.onset_strength(y=perc_src, sr=sr, hop_length=fine_hop, aggregate=np.median)
    env = env / (env.max() + 1e-9)
    blended = env
    if perc_src is not mix:
        # Where the drums are silent (intros, breakdowns) the full mix's onsets can carry the pulse.
        # Only used to follow a drifting tempo; steady songs keep the clean drum envelope.
        menv = librosa.onset.onset_strength(y=mix, sr=sr, hop_length=fine_hop, aggregate=np.median)
        menv = menv / (menv.max() + 1e-9)
        n_ = min(len(env), len(menv))
        drum_level = np.convolve(env[:n_], np.ones(int(fps * 2)) / int(fps * 2), mode="same")
        quiet = drum_level < 0.1 * (drum_level.max() + 1e-9)
        blended = env[:n_] + np.where(quiet, menv[:n_], 0.0)

    # Tempo *level* (which octave) from the full mix with librosa's ~120 BPM prior: isolated drum stems
    # tend to lock onto half-time. The drum stem is then used for the exact tempo and phase.
    coarse_env = librosa.onset.onset_strength(y=mix, sr=sr, hop_length=HOP)
    tempo0 = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=coarse_env, sr=sr, hop_length=HOP))[0])
    if not tempo0 or not np.isfinite(tempo0):
        tempo0 = 120.0

    if has_drums and not tempo_hint:
        tempo0 = _drum_tempo(env, fps, tempo0, duration, drums)
    bpm, phase = _comb_search(env, fps, tempo0, duration)
    period = 60.0 / bpm

    # Tempo level (half / double). A user hint wins. Without drums, steady 8th-note accompaniment
    # (piano left hand, strummed guitar) reads as the beat and doubles ballads; listeners tap slower
    # to drumless music, so pick the level nearest ~90 BPM (i.e. 64-127).
    target = tempo_hint if tempo_hint else (None if perc_src is not mix else 90.0)
    if target:
        levels = [bpm * f for f in (0.5, 1.0, 2.0, 1 / 3, 3.0) if 40 <= bpm * f <= 230]
        best_level = min(levels, key=lambda x: abs(np.log2(x / target)))
        if tempo_hint and abs(np.log2(best_level / tempo_hint)) > 0.12:
            best_level = tempo_hint  # e.g. a 3:2 lock: trust the hint, the comb search refines it
        if abs(best_level - bpm) > 1:
            bpm, phase = _comb_search(env, fps, best_level, duration)
            period = 60.0 / bpm
    fixed = np.arange(phase, duration + 1e-6, period)

    # Start the PLL at the beat sitting in the busiest 16-beat stretch (most reliable lock)
    vals = np.interp(fixed, np.arange(len(env)) / fps, env)
    k = int(np.argmax(np.convolve(vals, np.ones(16), mode="same")))
    followed = _pll(env, fps, float(fixed[k]), period, duration)

    # Is the fixed grid good enough? Compare against the followed beats.
    near = np.array([np.min(np.abs(followed - t)) for t in fixed])
    drift_ms = float(np.sqrt(np.mean(near[near < period / 2] ** 2)) * 1000) if len(near) else 0.0
    # Steady if the follower agrees with the fixed grid, or if the fixed grid lands on the onsets at
    # least as well as the follower does (a noisy envelope can make the follower wander needlessly)
    t_env = np.arange(len(env)) / fps
    def capture(bts):
        return float(np.mean([env[(t_env > b - 0.03) & (t_env < b + 0.03)].max(initial=0) for b in bts]))
    stable = drift_ms < 18.0 or capture(fixed) >= 0.95 * capture(followed)
    if stable:
        if abs(bpm - round(bpm)) < 0.03:
            # snap to the integer and re-fit phase
            bpm = float(round(bpm))
            period = 60.0 / bpm
            ph = np.arange(0, period, 0.002)
            n = int(duration / period) + 1
            g = ph[:, None] + np.arange(n)[None, :] * period
            phase = float(ph[np.argmax(np.interp(g, np.arange(len(env)) / fps, env, right=0).sum(axis=1))])
        else:
            bpm = round(bpm, 2)
            period = 60.0 / bpm
        beats = np.arange(phase, duration + 1e-6, period)
    else:
        beats = _pll(blended, fps, float(fixed[k]), period, duration) if blended is not env else followed
        if not has_drums:  # with drums the follower sits on real hits; smoothing would blur them
            beats = _smooth_beats(beats)
        # median local tempo is the most useful single number for a drifting song
        bpm = round(float(60.0 / np.median(np.diff(beats))), 1)

    # ---- phase refinement: place beats on the steepest energy rise (true attack), ~3 ms envelope ----
    fh = 64
    renv = librosa.feature.rms(y=perc_src, frame_length=256, hop_length=fh, center=True)[0]
    rise = np.diff(np.log(renv + 1e-6), prepend=np.log(renv[0] + 1e-6))
    w = int(0.04 * sr / fh)
    diffs = []
    for bt in beats:
        c = int(round(bt * sr / fh))
        a0, a1 = max(0, c - w), min(len(rise), c + w + 1)
        if a1 - a0 < 3:
            continue
        j = a0 + int(np.argmax(rise[a0:a1]))
        if rise[j] > 0.5:  # a real attack (>~4 dB jump in one step)
            diffs.append(j * fh / sr - bt)
    if len(diffs) > len(beats) * 0.3:
        shift = float(np.median(diffs))
        if abs(shift) < period / 4:
            beats = beats + shift
    beats = beats[beats >= 0]

    # ---- meter + downbeat phase ----
    kick = _band_onset(perc_src, sr, 30, 150)
    bassy = _band_onset(perc_src, sr, 30, 300)
    low = _sample(kick, beats, sr) + 0.5 * _sample(bassy, beats, sr)
    chroma = librosa.feature.chroma_cqt(y=harmonic, sr=sr, hop_length=HOP)
    cs = librosa.util.normalize(beat_sync(chroma, beats, sr), axis=0)
    change = np.zeros(len(beats))
    if len(beats) > 1:
        change[1:] = 1 - np.sum(cs[:, 1:] * cs[:, :-1], axis=0)
    feat = _z(low) + 1.5 * _z(change)

    best = None
    scores = {}
    for meter in (4, 3):
        for phase in range(meter):
            sel = (np.arange(len(beats)) - phase) % meter == 0
            if sel.sum() < 2:
                continue
            s = feat[sel].mean() - feat[~sel].mean()
            scores[(meter, phase)] = s
            if best is None or s > best[0]:
                best = (s, meter, phase)
    s4 = max(v for (mt, _), v in scores.items() if mt == 4)
    s3 = max(v for (mt, _), v in scores.items() if mt == 3)
    # Strong prior toward 4/4: only switch when 3/4 is clearly better
    meter = 3 if s3 > s4 * 1.35 and s3 > 0.5 else 4
    phase = max((p for (mt, p) in scores if mt == meter), key=lambda p: scores[(meter, p)])
    phase_scores = sorted((scores[(meter, p)] for p in range(meter)), reverse=True)
    db_conf = float(np.clip((phase_scores[0] - phase_scores[1]) / (abs(phase_scores[0]) + 1e-6), 0, 1))
    meter_conf = float(np.clip(abs(s4 - s3) / (max(abs(s4), abs(s3)) + 1e-6), 0, 1))

    beats = beats[phase:]
    alts = sorted({round(bpm / 2, 2), round(bpm * 2, 2)})
    return Grid(bpm=float(bpm), beats=beats, beats_per_bar=meter, tempo_stable=stable,
                tempo_drift_ms=drift_ms, bpm_alternatives=alts,
                meter_confidence=meter_conf, downbeat_confidence=db_conf)
