"""Audio loading and writing helpers."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100  # working sample rate for stems / exports
ANALYSIS_SR = 22050  # sample rate for feature analysis


def to_wav(src: Path, dst_dir: Path) -> Path:
    """Decode any input (mp3, m4a, flac, ogg, webm, wav...) to 44.1k stereo float WAV."""
    dst = dst_dir / "source.wav"
    if shutil.which("ffmpeg"):
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
            "-vn", "-ac", "2", "-ar", str(SR), "-c:a", "pcm_f32le", str(dst),
        ]
        subprocess.run(cmd, check=True)
        return dst
    # Fallback without ffmpeg: soundfile handles wav/flac/ogg/mp3 (libsndfile >= 1.1)
    data, sr = sf.read(str(src), always_2d=True, dtype="float32")
    if sr != SR:
        import librosa
        data = librosa.resample(data.T, orig_sr=sr, target_sr=SR).T
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    sf.write(str(dst), data[:, :2], SR, subtype="FLOAT")
    return dst


def read(path: Path) -> np.ndarray:
    """Return audio as (channels, samples) float32 at SR."""
    data, sr = sf.read(str(path), always_2d=True, dtype="float32")
    assert sr == SR, f"expected {SR} Hz, got {sr}"
    return data.T


def write(path: Path, audio: np.ndarray, sr: int = SR, subtype: str = "PCM_24") -> None:
    """Write (channels, samples) audio."""
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak * 0.999
    sf.write(str(path), audio.T, sr, subtype=subtype)


def mono(audio: np.ndarray) -> np.ndarray:
    return audio.mean(axis=0) if audio.ndim == 2 else audio


def to_analysis(audio: np.ndarray) -> np.ndarray:
    import librosa
    return librosa.resample(mono(audio), orig_sr=SR, target_sr=ANALYSIS_SR)


def tmpdir() -> Path:
    return Path(tempfile.mkdtemp(prefix="teardown_"))
