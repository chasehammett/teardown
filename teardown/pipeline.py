"""End-to-end: audio file -> Ableton bundle."""
from __future__ import annotations

import logging
import re
import shutil
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import audio as A
from . import export, harmony, instruments, piano, rhythm, separate, structure, tagging, transcribe

log = logging.getLogger(__name__)
Progress = Callable[[float, str], None]


def safe_name(s: str) -> str:
    s = re.sub(r"[^\w\-\. ()\[\]&'#]+", " ", s).strip()
    return re.sub(r"\s+", " ", s)[:80] or "song"


def _stem_cache(root: Path, wav: Path, model: str) -> Path:
    import hashlib
    h = hashlib.sha1(model.encode())
    with open(wav, "rb") as f:
        h.update(f.read())
    return root / ".cache" / f"{h.hexdigest()[:16]}.npz"


def run(src: Path, out_root: Path, title: Optional[str] = None, *, stems: bool = True, tags: bool = True,
        naming: str = "auto", piano_mode: str = "auto", tempo_hint: Optional[float] = None,
        model: str = "htdemucs_6s", quantize_step: float = 0.25,
        progress: Optional[Progress] = None) -> dict:
    t0 = time.time()
    p = progress or (lambda f, m: log.info("%3d%% %s", int(f * 100), m))
    title = title or src.stem
    out_dir = out_root / f"{safe_name(title)} - Teardown"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    work = A.tmpdir()
    warnings = []
    try:
        p(0.02, "Decoding audio")
        wav = A.to_wav(src, work)
        mix = A.read(wav)
        duration = mix.shape[1] / A.SR

        cache = _stem_cache(out_root, wav, model)
        if stems and separate.demucs_available() and cache.exists():
            p(0.05, "Loading cached stems")
            with np.load(cache) as z:
                st = {k: z[k].astype(np.float32) for k in z.files}
        elif stems and separate.demucs_available():
            p(0.05, "Separating stems (Demucs, the slow part)")
            st = separate.separate(mix, model, progress=lambda f: p(0.05 + 0.48 * f,
                                   f"Separating stems (Demucs) {int(f * 100)}%"))
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, **{k: v.astype(np.float16) for k, v in st.items()})
        else:
            if stems:
                warnings.append("Demucs not installed: used a simple drums/harmonic split. Install the "
                                "'stems' extra for per-instrument stems and better transcription.")
            p(0.05, "Splitting harmonic / percussive")
            st = separate.hpss_fallback(mix)

        p(0.55, "Finding tempo, beats and downbeats")
        mono = {k: A.to_analysis(v) for k, v in st.items()}
        mix_m = A.to_analysis(mix)
        harm_keys = [k for k in ("guitar", "piano", "other") if k in mono]
        harmonic = np.sum([mono[k] for k in harm_keys], axis=0) if harm_keys else mix_m
        if "bass" in mono and np.abs(harmonic).mean() < 0.05 * np.abs(mono["bass"]).mean():
            harmonic = harmonic + mono["bass"]  # bass-only arrangement: let it carry the harmony
        # Demucs drum stems separate cleanly (drumless songs ~0.002 of the mix, drum songs ~0.5); the HPSS
        # fallback's percussive part always carries some attack energy, so it needs a lower bar.
        gate = 0.15 if len(st) > 2 else 0.12
        grid = rhythm.estimate(mix_m, mono.get("drums"), harmonic, duration, tempo_hint=tempo_hint, drum_gate=gate)
        if not grid.tempo_stable:
            warnings.append(f"Tempo moves (~{grid.tempo_drift_ms:.0f} ms). Use 'All Parts (as played).mid' and say yes "
                            "when Live asks to import tempo: the grid then follows the performance. Keep Warp off "
                            "on the audio.")
        if grid.meter_confidence < 0.15:
            warnings.append("Time signature was a close call; 4/4 was assumed.")

        p(0.62, "Detecting key and chords")
        key, chords, beat_chroma = harmony.analyze(harmonic, mono.get("bass"), grid)
        if key.confidence < 0.2:
            warnings.append(f"Key is ambiguous; also consider {', '.join(key.alternatives)}.")

        p(0.68, "Mapping song structure")
        sections = structure.analyze(mix_m, beat_chroma, grid, mono)

        p(0.72, "Profiling instruments")
        inst = instruments.analyze(mono, grid, sections)
        present = {d["stem"] for d in inst if d["present"]}

        parts, qparts, controls = {}, {}, {}
        drum_pat = {}
        nbars = max(1, len(grid.beats) // grid.beats_per_bar)
        if "drums" in st and "drums" in present:
            p(0.725, "Transcribing drums")
            raw = transcribe.drums(st["drums"], grid)
            parts["drums"] = raw
            qparts["drums"] = transcribe.fill_masked_hats(transcribe.quantize(raw, quantize_step),
                                                          grid.beats_per_bar)
            drum_pat = transcribe.drum_pattern(qparts["drums"], grid.beats_per_bar, nbars)

        # Dance-music section names (Intro / Build / Drop / Breakdown / Outro) for four-on-the-floor
        # tracks and tracks without a prominent sung vocal; verse/chorus names otherwise.
        style = naming if naming != "auto" else structure.naming_style(inst, qparts.get("drums"), grid)
        if style == "edm":
            bars_of = {x.name: x.bars for x in sections}
            sections, renamed = structure.edm_names(sections, inst)
            for d in inst:  # bar-weighted activity for merged sections
                acc: dict = {}
                for k, v in d["by_section"].items():
                    nk = renamed.get(k, k)
                    w = bars_of.get(k, 1)
                    acc.setdefault(nk, [0.0, 0])
                    acc[nk][0] += v * w
                    acc[nk][1] += w
                d["by_section"] = {k: round(t / max(1, c), 2) for k, (t, c) in acc.items()}
        result_style = style

        inst_names = {}
        if tags and len(st) > 2 and tagging.available():
            try:
                p(0.73, "Naming instruments")
                cents = {d["stem"]: d["brightness_hz"] for d in inst}
                tagged = tagging.tag(st, present, sections, grid, cents,
                                     progress=lambda f, s: p(0.73 + 0.04 * f, f"Naming instruments ({s})"))
                for d in inst:
                    t = tagged.get(d["stem"])
                    if t:
                        d["names"] = t["names"]
                        d["names_by_section"] = t["by_section"]
                        if t["primary"]:
                            inst_names[d["stem"]] = tagging.short_name(d["stem"], t["primary"])
            except Exception as e:  # naming is a bonus; never fail the run over it
                log.warning("instrument naming failed: %s", e)
                warnings.append(f"Instrument naming skipped ({type(e).__name__}).")

        if transcribe.basic_pitch_available():
            pitched = [k for k in ("bass", "vocals", "piano", "guitar", "other") if k in st and k in present]
            changes = [c.start_beat for c in chords]
            share = {k: float(np.sqrt(np.mean(A.mono(v) ** 2))) for k, v in st.items()}
            tot = sum(share.values()) + 1e-12
            share = {k: v / tot for k, v in share.items()}
            # Which audio is piano? Demucs' piano stem is its weakest, so also trust the instrument
            # tagger: on the whole mix (solo / piano-led songs) and on each stem (keys inside a band).
            piano_ok = piano.available() and piano_mode != "off"
            piano_led = False
            keys_stems = []
            if piano_ok:
                no_band = not ({"drums", "vocals"} & present)
                mix_piano = 0.0
                if piano_mode == "auto" and no_band and tags and tagging.available():
                    try:
                        mix_piano = tagging.piano_score(mix)
                    except Exception as e:
                        log.warning("piano check failed: %s", e)
                piano_led = piano_mode == "on" or share.get("piano", 0) >= 0.6 or (no_band and mix_piano >= 0.25)
                keys_stems = [d["stem"] for d in inst if d["stem"] in ("piano", "other", "guitar")
                              and d["present"] and d.get("names") and not d["names"][0].get("weak")
                              and d["names"][0]["label"] in tagging.PIANO_LABELS]
                if "piano" in pitched and "piano" not in keys_stems:
                    keys_stems.append("piano")
            use_piano_model = piano_led or bool(keys_stems)
            if piano_led:
                # Solo / piano-led recording: what's left in the other stems is piano spill, not parts
                pitched = ["piano"] + [k for k in pitched if k not in ("piano", "other", "bass", "guitar")
                                       or (k != "piano" and share.get(k, 0) >= 0.2 and k not in ("other", "bass"))]
            elif keys_stems:
                pitched = ["piano"] + [k for k in pitched if k not in keys_stems]
            for i, k in enumerate(pitched):
                p(0.80 + 0.14 * i / max(1, len(pitched)), f"Transcribing {k} to MIDI")
                if k == "piano" and use_piano_model:
                    src = mix if piano_led else np.sum([st[x] for x in keys_stems], axis=0)
                    got, cc = piano.parts(src, grid, progress=lambda f: p(0.80, f"Downloading piano model {int(f * 100)}%"))
                    controls["piano"] = cc
                else:
                    got = transcribe.pitched_parts(k, st[k], grid, work, changes)
                for name, raw in got.items():
                    parts[name] = raw
                    qparts[name] = transcribe.quantize(raw, quantize_step)
            if parts.get("piano"):
                # accurate piano notes give a better key than chroma (7/8 vs 4/8 on piano tests)
                key = harmony.key_from_notes(parts["piano"], chords)
                harmony.respell(chords, key)
            mel = transcribe.topline(parts)
            if mel:
                parts["melody"] = mel
                qparts["melody"] = transcribe.quantize(mel, quantize_step)
        else:
            warnings.append("Basic Pitch not installed: only drums, chords and bass guide MIDI were written.")

        p(0.95, "Writing Ableton bundle")
        result = export.build(out_dir, title, mix, st, grid, key, chords, sections, inst, parts, qparts,
                              drum_pat, duration, warnings, inst_names, controls)
        result["elapsed_s"] = round(time.time() - t0, 1)
        result["naming"] = result_style
        import json as _json
        saved = _json.loads((out_dir / "analysis.json").read_text())
        saved["elapsed_s"] = result["elapsed_s"]
        saved["naming"] = result_style
        (out_dir / "analysis.json").write_text(_json.dumps(saved, indent=2))
        result["out_dir"] = str(out_dir)
        p(1.0, "Done")
        return result
    finally:
        shutil.rmtree(work, ignore_errors=True)
