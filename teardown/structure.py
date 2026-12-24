"""Song form: bar-level self-similarity -> section boundaries -> repeat labels -> names."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List

import librosa
import numpy as np

from .audio import ANALYSIS_SR
from .rhythm import HOP, Grid, beat_sync


@dataclass
class Section:
    name: str
    label: str        # A, B, C... (same letter = same material)
    start_bar: int    # 0-based relative to first downbeat
    bars: int
    energy: float     # 0..1 relative

    def to_dict(self):
        return asdict(self)


def _checkerboard(n: int) -> np.ndarray:
    k = np.ones((2 * n, 2 * n))
    k[:n, n:] = -1
    k[n:, :n] = -1
    g = np.outer(np.hanning(2 * n), np.hanning(2 * n))
    return k * g


def analyze(mix: np.ndarray, beat_chroma: np.ndarray, grid: Grid,
            stems_mono: dict | None = None) -> List[Section]:
    sr = ANALYSIS_SR
    bpb = grid.beats_per_bar
    nbeats = len(grid.beats)
    nbars = max(1, nbeats // bpb)

    mfcc = librosa.feature.mfcc(y=mix, sr=sr, hop_length=HOP, n_mfcc=14)[1:]
    rms = librosa.feature.rms(y=mix, hop_length=HOP)
    bm = beat_sync(mfcc, grid.beats, sr, agg=np.mean)
    br = beat_sync(rms, grid.beats, sr, agg=np.mean)[0]

    def per_bar(x):
        x = x[..., : nbars * bpb]
        return x.reshape(*x.shape[:-1], nbars, bpb).mean(axis=-1)

    chroma_b = librosa.util.normalize(per_bar(beat_chroma), axis=0)
    mfcc_b = per_bar(bm)
    mfcc_b = (mfcc_b - mfcc_b.mean(axis=1, keepdims=True)) / (mfcc_b.std(axis=1, keepdims=True) + 1e-6)
    mfcc_b = librosa.util.normalize(mfcc_b, axis=0)
    energy_b = per_bar(br[None])[0]
    energy_db = librosa.amplitude_to_db(energy_b + 1e-9, ref=np.max(energy_b) + 1e-9)

    # Instrument activity per beat: parts entering/leaving is a strong section cue in produced music
    act_rows = []
    for name, y in (stems_mono or {}).items():
        r = beat_sync(librosa.feature.rms(y=y, hop_length=HOP), grid.beats, sr, agg=np.mean)[0]
        act_rows.append(np.clip(librosa.amplitude_to_db(r + 1e-9, ref=np.max(br) + 1e-9), -50, 0) / 50 + 1)
    act = np.array(act_rows) if act_rows else np.zeros((0, nbeats))

    nb = nbars * bpb
    act_bar = act[:, :nb].reshape(len(act), nbars, bpb).mean(-1) if len(act) else np.zeros((0, nbars))
    bounds, phrase_groups = _phrase_segmentation(chroma_b, act_bar, mfcc_b, energy_db, nbars)
    F = librosa.util.normalize(np.vstack([chroma_b, 0.8 * mfcc_b, (energy_db[None] + 60) / 60,
                                          (act[:, :nb].reshape(len(act), nbars, bpb).mean(-1) if len(act) else np.zeros((0, nbars)))]), axis=0)

    segs = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    # Two segments are the same material if their spectral-cluster label matches OR their averaged
    # features are nearly identical. Union-find over both relations.
    desc = []
    for a, b in segs:
        d = F[:, a:b].mean(axis=1)
        desc.append(d / (np.linalg.norm(d) + 1e-9))
    desc = np.array(desc)
    parent = list(range(len(segs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    clus = [phrase_groups.get(a) for a, b in segs]
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            if (clus[i] is not None and clus[i] == clus[j]) or 1 - float(desc[i] @ desc[j]) < 0.04:
                union(i, j)
    groups = [find(i) for i in range(len(segs))]

    # Letters in order of first appearance
    letter_of = {}
    for g in groups:
        if g not in letter_of:
            letter_of[g] = chr(ord("A") + len(letter_of))
    labels = [letter_of[g] for g in groups]

    # Merge back-to-back segments with the same label (a repeated 4-bar loop is one 8-bar verse)
    m_segs, m_labels = [], []
    for seg, lb in zip(segs, labels):
        if m_labels and m_labels[-1] == lb:
            m_segs[-1] = (m_segs[-1][0], seg[1])
        else:
            m_segs.append(seg)
            m_labels.append(lb)
    segs, labels = m_segs, m_labels
    remap = {}
    for lb in labels:
        remap.setdefault(lb, chr(ord("A") + len(remap)))
    labels = [remap[lb] for lb in labels]

    seg_energy = np.array([energy_b[a:b].mean() for a, b in segs])
    seg_energy = seg_energy / (seg_energy.max() + 1e-9)
    names = _name_sections(labels, seg_energy, segs)
    return [Section(name=nm, label=lb, start_bar=a, bars=b - a, energy=float(e))
            for nm, lb, (a, b), e in zip(names, labels, segs, seg_energy)]


PHRASE = 4  # bars


def _phrase_segmentation(chroma_b, act_bar, mfcc_b, energy_db, nbars):
    """Sections as runs of matching 4-bar phrases.

    Each phrase is described by its bar-by-bar chord colour (order matters), which parts are playing,
    and overall timbre. Phrases are clustered; a change of cluster is a section boundary.
    Returns (bounds, {section_start_bar: group_id}).
    """
    from scipy.cluster.hierarchy import fcluster, linkage

    if nbars < PHRASE * 2:
        return [0, nbars], {0: 0}

    def unit(v):
        n = np.linalg.norm(v)
        return v / n if n > 1e-9 else v

    # Phrase grid offset: choose the bar offset whose phrase lines coincide with the biggest
    # changes in instrumentation/energy (0 unless another offset is clearly better)
    change = np.r_[0, np.abs(np.diff(act_bar, axis=1)).sum(axis=0)] if len(act_bar) else np.zeros(nbars)
    change = change + np.r_[0, np.abs(np.diff(energy_db)) / 10]
    scores = [change[o::PHRASE].sum() for o in range(PHRASE)]
    off = int(np.argmax(scores)) if max(scores) > 1.5 * scores[0] + 1e-9 else 0

    starts = ([0] if off else []) + list(range(off, nbars, PHRASE))
    spans = [(a, min(nbars, b)) for a, b in zip(starts, starts[1:] + [nbars]) if min(nbars, b) > a]

    vecs = []
    for a, b in spans:
        seq = np.zeros((12, PHRASE))
        for i in range(PHRASE):
            seq[:, i] = chroma_b[:, min(a + i, b - 1)]
        parts = [unit(seq.T.ravel()) * 1.0]
        if len(act_bar):
            parts.append(unit(act_bar[:, a:b].mean(axis=1) + 1e-3) * 1.0)
        parts.append(unit(mfcc_b[:, a:b].mean(axis=1)) * 0.5)
        vecs.append(np.concatenate(parts))
    V = np.array([unit(v) for v in vecs])
    if len(V) > 1:
        groups = fcluster(linkage(V, method="average", metric="cosine"), t=0.12, criterion="distance")
    else:
        groups = np.array([1])

    # A short trailing remainder (< 2 bars) belongs to the phrase before it
    if len(spans) > 1 and spans[-1][1] - spans[-1][0] < 2:
        spans[-2] = (spans[-2][0], spans[-1][1])
        spans.pop()
        groups = groups[:-1]

    # Runs of the same phrase type = one section
    seq = list(groups)
    # Pair merge: if X is always followed by Y (and that pair repeats), treat XY as one section type
    from collections import Counter
    pairs = Counter(zip(seq, seq[1:]))
    for (x, y), c in pairs.most_common():
        if x == y or c < 2:
            continue
        x_idx = [i for i, g in enumerate(seq) if g == x]
        if all(i + 1 < len(seq) and seq[i + 1] == y for i in x_idx) and \
           all(i > 0 and seq[i - 1] == x for i, g in enumerate(seq) if g == y):
            for i in x_idx:
                seq[i + 1] = x
    bounds, gid = [0], {0: seq[0]}
    for i in range(1, len(spans)):
        if seq[i] != seq[i - 1]:
            bounds.append(spans[i][0])
            gid[spans[i][0]] = seq[i]
    bounds.append(nbars)
    return bounds, gid


def _name_sections(labels, energy, segs) -> List[str]:
    from collections import Counter

    count = Counter(labels)
    names = [""] * len(labels)
    med = float(np.median(energy))
    repeating = [l for l in dict.fromkeys(labels) if count[l] >= 2]
    lab_energy = {l: float(np.mean([e for lb, e in zip(labels, energy) if lb == l])) for l in count}
    chorus = max(repeating, key=lambda l: lab_energy[l]) if repeating else None
    verse = None
    others = [l for l in repeating if l != chorus]
    if others:
        verse = max(others, key=lambda l: count[l])  # most frequent non-chorus repeating label
    base = {}
    if chorus:
        base[chorus] = "Chorus"
    if verse:
        base[verse] = "Verse"
    for l in others:
        if l != verse:
            # repeating label that sits right before a chorus -> pre-chorus
            before = sum(1 for i in range(len(labels) - 1) if labels[i] == l and labels[i + 1] == chorus)
            base[l] = "Pre-Chorus" if before >= max(1, count[l] - 1) else f"Section {l}"
    n = len(labels)
    for i, l in enumerate(labels):
        if l in base:
            names[i] = base[l]
        elif i == 0 and n > 1:
            names[i] = "Intro"
        elif i == n - 1 and n > 1:
            names[i] = "Outro"
        elif energy[i] < med * 0.75:
            names[i] = "Breakdown"
        else:
            names[i] = "Bridge"
    # First segment that is quiet and not a chorus reads as an intro even if it repeats later
    if n > 2 and names[0] not in ("Chorus", "Intro") and energy[0] < med * 0.6 and count[labels[0]] == 1:
        names[0] = "Intro"
    # Number repeats: Verse 1, Verse 2...
    seen = Counter()
    total = Counter(names)
    out = []
    for nm in names:
        seen[nm] += 1
        out.append(f"{nm} {seen[nm]}" if total[nm] > 1 else nm)
    return out


def naming_style(instruments: List[dict], drum_notes, grid: Grid) -> str:
    """'edm' for four-on-the-floor tracks or tracks without a prominent sung vocal, else 'song'."""
    four_floor = False
    if drum_notes:
        kicks = {int(round(n.start)) for n in drum_notes if n.pitch == 36 and abs(n.start - round(n.start)) < 0.1}
        beats_with_drums = {int(n.start) for n in drum_notes}
        if beats_with_drums:
            four_floor = len(kicks & beats_with_drums) / len(beats_with_drums) > 0.7
    vocal = next((d for d in instruments if d["stem"] == "vocals"), None)
    drums = next((d for d in instruments if d["stem"] == "drums"), None)
    if not (drums and drums["present"]):  # dance names only make sense for music with drums
        return "song"
    if vocal is None:  # no vocal stem to judge from (no-stems mode)
        return "edm" if four_floor else "song"
    sung = bool(vocal["present"] and vocal["mix_share"] >= 0.08)
    return "edm" if four_floor or not sung else "song"


def edm_names(sections: List[Section], instruments: List[dict]):
    """Dance-music names. Returns (new_sections, {old_name: new_name}); adjacent sections that end up
    with the same role are merged into one."""
    act = {d["stem"]: d["by_section"] for d in instruments}
    drums = act.get("drums", {})
    bass = act.get("bass", {})
    old = [s.name for s in sections]
    n = len(sections)
    has_bass = "bass" in act
    full = [drums.get(nm, 0) > 0.6 and (bass.get(nm, 0) > 0.4 if has_bass else True) for nm in old]
    energy = [s.energy for s in sections]
    names = [""] * n
    if any(full):
        top = max((i for i in range(n) if full[i]), key=lambda i: energy[i])
        drop_e = energy[top]
        # a drop needs something to drop *from*: a section without drums or clearly quieter
        contrast = any((not full[i]) or energy[i] < 0.75 * drop_e for i in range(n))
        for i, s in enumerate(sections):
            if full[i] and (s.label == sections[top].label or energy[i] >= 0.92 * drop_e):
                names[i] = "Drop" if contrast else "Main groove"
    for i in range(n):
        if not names[i] and drums.get(old[i], 0) < 0.4 and 0 < i < n - 1:
            names[i] = "Breakdown"
    for i in range(n):
        if names[i]:
            continue
        if i + 1 < n and names[i + 1] == "Drop":
            names[i] = "Build" if i > 0 else "Intro"
        elif i == 0:
            names[i] = "Intro"
        elif i == n - 1:
            names[i] = "Outro"
        else:
            names[i] = "Groove"
    # merge runs of the same role
    groups: List[List[int]] = []
    for i in range(n):
        prev = groups[-1][-1] if groups else None
        if prev is not None and names[prev] == names[i] and (
                sections[prev].label == sections[i].label or names[i] == "Main groove"):
            groups[-1].append(i)
        else:
            groups.append([i])
    from collections import Counter
    total = Counter(names[g[0]] for g in groups)
    seen: Counter = Counter()
    new, mapping = [], {}
    for g in groups:
        role = names[g[0]]
        seen[role] += 1
        nm = f"{role} {seen[role]}" if total[role] > 1 else role
        bars = sum(sections[i].bars for i in g)
        e = sum(sections[i].energy * sections[i].bars for i in g) / max(1, bars)
        new.append(Section(name=nm, label=sections[g[0]].label, start_bar=sections[g[0]].start_bar, bars=bars,
                           energy=float(e)))
        for i in g:
            mapping[old[i]] = nm
    return new, mapping
