"""Audio I/O (WAV + PyAV MP3/Opus) and natural vs synthetic speech generators for forensics."""

from __future__ import annotations

import io
from math import gcd
from pathlib import Path

import av
import numpy as np
import soundfile as sf
from scipy import signal


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    if orig_sr == target_sr or len(audio) == 0:
        return audio.astype(np.float32, copy=False)
    g = gcd(int(orig_sr), int(target_sr))
    return signal.resample_poly(audio.astype(np.float64), target_sr // g, orig_sr // g).astype(np.float32)


MAX_DECODED_SECONDS = 120.0


def load_audio(
    source: str | Path | bytes | bytearray,
    target_sr: int | None = 16000,
    max_duration_s: float = MAX_DECODED_SECONDS,
) -> tuple[np.ndarray, int]:
    try:
        src_obj = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source)
        info = sf.info(src_obj)
        if (info.frames / max(info.samplerate, 1)) > max_duration_s:
            raise ValueError(f"Decoded audio exceeds maximum allowed duration ({max_duration_s}s)")
        if isinstance(source, (bytes, bytearray)):
            data, sr = sf.read(io.BytesIO(source), dtype="float32", always_2d=True)
        else:
            data, sr = sf.read(str(source), dtype="float32", always_2d=True)
        mono = data.mean(axis=1).astype(np.float32)
    except ValueError:
        raise
    except (sf.LibsndfileError, OSError, RuntimeError):
        buf = io.BytesIO(bytes(source)) if isinstance(source, (bytes, bytearray)) else str(source)
        chunks: list[np.ndarray] = []
        sr = target_sr or 16000
        total_samples = 0
        with av.open(buf) as container:
            stream = next((s for s in container.streams if s.type == "audio"), None)
            if stream is None:
                raise ValueError("No audio stream found")
            sr = int(stream.rate or 16000)
            max_samples = int(max_duration_s * sr)
            resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
            for frame in container.decode(stream):
                res = resampler.resample(frame)
                if not isinstance(res, list):
                    res = [res]
                for rf in res:
                    arr = rf.to_ndarray().reshape(-1).astype(np.float32)
                    total_samples += len(arr)
                    if total_samples > max_samples:
                        raise ValueError(f"Decoded audio exceeds maximum allowed duration ({max_duration_s}s)")
                    chunks.append(arr)
        mono = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

    if (len(mono) / max(sr, 1)) > max_duration_s:
        raise ValueError(f"Decoded audio exceeds maximum allowed duration ({max_duration_s}s)")
    if target_sr is not None and sr != target_sr:  # None keeps the native rate (wideband forensics)
        mono = resample_audio(mono, sr, target_sr)
        sr = target_sr
    return mono, sr


def save_wav(path: str | Path, audio: np.ndarray, sr: int = 16000) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), np.clip(audio, -1.0, 1.0).astype(np.float32), sr, subtype="PCM_16")
    return out


def _formant_filter(exc: np.ndarray, formants: tuple[float, float, float], sr: int) -> np.ndarray:
    out = np.zeros_like(exc, dtype=np.float64)
    for f_hz, bw, w in zip(formants, (85.0, 125.0, 190.0), (1.0, 0.72, 0.50)):
        r = np.exp(-np.pi * bw / sr)
        theta = 2.0 * np.pi * f_hz / sr
        a = np.array([1.0, -2.0 * r * np.cos(theta), r * r])
        b = np.array([1.0 - r, 0.0, -(1.0 - r)])
        out += w * signal.lfilter(b, a, exc)
    return out


def generate_natural_like_speech(duration_s: float = 3.0, sr: int = 16000, seed: int = 0) -> np.ndarray:
    """Generate speech with biological micro-jitter, shimmer, breath noise, and natural room tone."""
    rng = np.random.default_rng(seed)
    n = max(int(duration_s * sr), 1)
    t = np.arange(n, dtype=np.float64) / sr
    # Natural F0 jitter & slow prosodic arc
    f0 = 132.0 + 18.0 * np.sin(2.0 * np.pi * 0.45 * t) + 2.8 * rng.standard_normal(n)
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    glottal = sum((1.0 / (k**0.9)) * np.sin(k * phase) for k in range(1, 32))
    shimmer = 1.0 + 0.08 * rng.standard_normal(n)
    b_hp, a_hp = signal.butter(3, 3500.0 / (0.5 * sr), btype="highpass")
    aspiration = signal.lfilter(b_hp, a_hp, rng.standard_normal(n))
    exc = glottal * shimmer + 0.22 * aspiration

    voiced = _formant_filter(exc, (510.0, 1450.0, 2550.0), sr) + 0.16 * aspiration
    # Syllabic cadence with brief natural breath pauses (every 1.2s, 180ms pause)
    env = 0.3 + 0.7 * np.maximum(0.0, np.sin(2.0 * np.pi * 3.9 * t))
    pause = np.where((t % 1.2) > 1.02, 0.0, 1.0)
    room_tone = rng.standard_normal(n) * 0.0045
    y = voiced * env * pause
    y = y / max(float(np.max(np.abs(y))), 1e-6) * 0.65 + room_tone
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def generate_synthetic_like_speech(duration_s: float = 3.0, sr: int = 16000, seed: int = 0) -> np.ndarray:
    """Generate TTS/vocoder-like speech with hyper-regular F0, sterile silence floor, & vocoder comb."""
    rng = np.random.default_rng(seed)
    n = max(int(duration_s * sr), 1)
    t = np.arange(n, dtype=np.float64) / sr
    # Overly regular pitch contour (low micro-jitter) + harmonic vocoder comb artifact near 5.4 kHz
    f0 = 148.0 + 8.0 * np.sin(2.0 * np.pi * 0.5 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    glottal = sum((1.0 / (k**0.75)) * np.sin(k * phase) for k in range(1, 40))
    vocoder_buzz = 0.12 * np.sin(2.0 * np.pi * 5400.0 * t + 0.3 * np.sin(2.0 * np.pi * f0 * t))
    exc = glottal + 0.03 * rng.standard_normal(n)

    voiced = _formant_filter(exc, (530.0, 1520.0, 2620.0), sr) + vocoder_buzz
    env = 0.4 + 0.6 * np.maximum(0.0, np.sin(2.0 * np.pi * 4.3 * t))
    # Sterile digital silence floor during pauses (< -75 dB)
    pause = np.where((t % 1.2) > 1.02, 0.0, 1.0)
    y = voiced * env * pause
    y = y / max(float(np.max(np.abs(y))), 1e-6) * 0.65
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def splice_audio(
    base_audio: np.ndarray,
    insert_audio: np.ndarray,
    insert_at_s: float,
    sr: int = 16000,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Splice insert_audio into base_audio at insert_at_s, returning (spliced, (start_s, end_s))."""
    idx = int(np.clip(insert_at_s * sr, 0, len(base_audio)))
    out = np.concatenate([base_audio[:idx], insert_audio, base_audio[idx:]]).astype(np.float32)
    start_s = round(idx / sr, 3)
    end_s = round((idx + len(insert_audio)) / sr, 3)
    return out, (start_s, end_s)
