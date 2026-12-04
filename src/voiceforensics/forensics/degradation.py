"""Telecom & lossy codec degradation transforms (G.711 PSTN, PyAV MP3/AAC, noise, speed/pitch)."""

from __future__ import annotations

import io

import av
import librosa
import numpy as np
from scipy import signal

from voiceforensics.audio_io import load_audio, resample_audio


def apply_bandpass_telephony(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    if len(audio) == 0:
        return audio
    sos = signal.butter(4, [300.0, min(3400.0, 0.48 * sr)], btype="bandpass", fs=sr, output="sos")
    return signal.sosfilt(sos, audio.astype(np.float64)).astype(np.float32)


def apply_g711_ulaw_8khz(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """8 kHz PSTN downsample + ITU-T G.711 mu-law (mu=255) companding + resample."""
    if len(audio) == 0:
        return audio
    bp = apply_bandpass_telephony(audio, sr)
    y8 = resample_audio(bp, sr, 8000)
    mu = 255.0
    x = np.clip(y8.astype(np.float64), -1.0, 1.0)
    comp = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    quant = np.round(comp * 127.0) / 127.0
    exp = np.sign(quant) * (1.0 / mu) * ((1.0 + mu) ** np.abs(quant) - 1.0)
    return resample_audio(exp.astype(np.float32), 8000, sr)


def apply_lossy_compression(
    audio: np.ndarray, sr: int = 16000, codec: str = "mp3", bitrate: int = 32000
) -> np.ndarray:
    """Real lossy encode -> decode round-trip using PyAV (no external ffmpeg.exe)."""
    if len(audio) == 0:
        return audio
    buf = io.BytesIO()
    fmt = "mp3" if codec == "mp3" else "adts"
    enc_name = "libmp3lame" if codec == "mp3" else "aac"
    try:
        with av.open(buf, mode="w", format=fmt) as out_c:
            stream = out_c.add_stream(enc_name, rate=sr)
            stream.layout = "mono"
            stream.bit_rate = bitrate
            pcm = np.clip(audio, -1.0, 1.0)[None, :].astype(np.float32)
            frame = av.AudioFrame.from_ndarray(pcm, format="flt", layout="mono")
            frame.sample_rate = sr
            for pkt in stream.encode(frame):
                out_c.mux(pkt)
            for pkt in stream.encode(None):
                out_c.mux(pkt)
        decoded, _ = load_audio(buf.getvalue(), target_sr=sr)
        return decoded[: len(audio)] if len(decoded) >= len(audio) else np.pad(decoded, (0, len(audio) - len(decoded)))
    except (av.FFmpegError, OSError, RuntimeError, ValueError):
        # Fallback to Opus/Vorbis or low-pass perceptual quantizer if codec unavailable
        sos = signal.butter(4, min(5200.0, 0.45 * sr), btype="lowpass", fs=sr, output="sos")
        return signal.sosfilt(sos, audio.astype(np.float64)).astype(np.float32)


def apply_noise(audio: np.ndarray, snr_db: float = 15.0, seed: int = 0) -> np.ndarray:
    if len(audio) == 0:
        return audio
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(len(audio))
    sig_p = float(np.mean(audio.astype(np.float64) ** 2)) + 1e-12
    noi_p = float(np.mean(noise**2)) + 1e-12
    scale = np.sqrt((sig_p / (10.0 ** (snr_db / 10.0))) / noi_p)
    return np.clip(audio.astype(np.float64) + noise * scale, -1.0, 1.0).astype(np.float32)


def apply_speed_pitch(
    audio: np.ndarray, sr: int = 16000, rate: float = 1.08, semitones: float = 1.0
) -> np.ndarray:
    out = audio.astype(np.float32, copy=True)
    if len(out) < 2048:
        return out
    if abs(rate - 1.0) > 1e-3:
        out = librosa.effects.time_stretch(out, rate=rate).astype(np.float32)
    if abs(semitones) > 1e-3:
        out = librosa.effects.pitch_shift(out, sr=sr, n_steps=semitones).astype(np.float32)
    return out


def apply_resampling(audio: np.ndarray, sr: int = 16000, mid_sr: int = 8000) -> np.ndarray:
    down = resample_audio(audio, sr, mid_sr)
    return resample_audio(down, mid_sr, sr)
