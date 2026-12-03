"""Multi-signal forensic speech feature extractor (LFCC, silence-floor, jitter, shimmer, bandwidth)."""

from __future__ import annotations

import librosa
import numpy as np
from scipy import signal
from scipy.fft import dct


def extract_lfcc(
    audio: np.ndarray,
    sr: int = 16000,
    n_filters: int = 20,
    n_ceps: int = 16,
    n_fft: int = 512,
    hop_length: int = 160,
) -> np.ndarray:
    """Compute Linear Frequency Cepstral Coefficients (LFCC) via linear triangular filterbank."""
    y = audio.astype(np.float32, copy=False)
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    stft = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length)) ** 2
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)

    edges = np.linspace(80.0, min(7800.0, 0.49 * sr), n_filters + 2)
    fb = np.zeros((n_filters, len(freqs)), dtype=np.float64)
    for m in range(1, n_filters + 1):
        left, center, right = edges[m - 1], edges[m], edges[m + 1]
        up = (freqs - left) / max(center - left, 1e-6)
        down = (right - freqs) / max(right - center, 1e-6)
        fb[m - 1] = np.maximum(0.0, np.minimum(up, down))

    mel_spec = np.maximum(fb @ stft, 1e-12)
    log_spec = np.log(mel_spec)
    lfcc = dct(log_spec, type=2, axis=0, norm="ortho")[:n_ceps]
    return lfcc.astype(np.float32)


def compute_silence_floor_db(audio: np.ndarray, sr: int = 16000) -> float:
    """Estimate lowest 10th-percentile frame energy in dBFS (sterile TTS silence < -68 dB)."""
    if len(audio) < 320:
        return -80.0
    frame_len = 320
    hop = 160
    n_frames = max(1, 1 + (len(audio) - frame_len) // hop)
    rms = np.array(
        [
            np.sqrt(np.mean(audio[i * hop : i * hop + frame_len].astype(np.float64) ** 2) + 1e-14)
            for i in range(n_frames)
        ]
    )
    floor = float(np.percentile(rms, 10))
    return float(20.0 * np.log10(max(floor, 1e-8)))


def compute_micro_prosody(audio: np.ndarray, sr: int = 16000) -> tuple[float, float]:
    """Compute F0 jitter (frame-to-frame pitch diff) and amplitude shimmer proxies."""
    y = audio.astype(np.float32, copy=False)
    if len(y) < 1024:
        return 0.0, 0.0
    f0 = librosa.yin(y, fmin=65.0, fmax=400.0, sr=sr, frame_length=1024, hop_length=256)
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=256)[0]
    m = min(len(f0), len(rms))
    voiced = (rms[:m] > 0.015) & (f0[:m] > 70.0) & (f0[:m] < 380.0)
    vf0 = f0[:m][voiced]
    vrms = rms[:m][voiced]
    if len(vf0) < 4:
        return 0.0, 0.0
    jitter = float(np.mean(np.abs(np.diff(vf0))) / max(float(np.mean(vf0)), 1.0))
    shimmer = float(np.mean(np.abs(np.diff(vrms))) / max(float(np.mean(vrms)), 1e-4))
    return jitter, shimmer


def estimate_bandwidth_and_snr(audio: np.ndarray, sr: int = 16000) -> tuple[float, float]:
    """Estimate effective 98% spectral bandwidth (Hz) and SNR (dB)."""
    y = audio.astype(np.float64, copy=False)
    if len(y) < 512:
        return 4000.0, 20.0
    freqs, psd = signal.welch(y, fs=sr, nperseg=min(1024, len(y)))
    cum = np.cumsum(psd)
    total = max(float(cum[-1]), 1e-15)
    idx98 = int(np.searchsorted(cum, 0.98 * total))
    bw_hz = float(freqs[min(idx98, len(freqs) - 1)])

    frame_len = 320
    hop = 160
    n_frames = max(1, 1 + (len(y) - frame_len) // hop)
    rms = np.array(
        [np.sqrt(np.mean(y[i * hop : i * hop + frame_len] ** 2) + 1e-14) for i in range(n_frames)]
    )
    noise_rms = max(float(np.percentile(rms, 10)), 1e-7)
    sig_rms = max(float(np.percentile(rms, 90)), 1e-7)
    snr_db = float(np.clip(20.0 * np.log10(sig_rms / noise_rms), 0.0, 75.0))
    return bw_hz, snr_db


def extract_forensic_vector(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Extract combined 41-D forensic feature vector for classification & open-set novelty."""
    lfcc = extract_lfcc(audio, sr=sr)
    delta = librosa.feature.delta(lfcc, width=5) if lfcc.shape[1] >= 5 else np.zeros_like(lfcc)
    floor_db = compute_silence_floor_db(audio, sr=sr)
    jitter, shimmer = compute_micro_prosody(audio, sr=sr)
    bw_hz, snr_db = estimate_bandwidth_and_snr(audio, sr=sr)

    # Spectral flatness & high-band energy ratio (>4.5 kHz)
    freqs, psd = signal.welch(audio.astype(np.float64), fs=sr, nperseg=min(1024, max(len(audio), 256)))
    psd = np.maximum(psd, 1e-15)
    geom = float(np.exp(np.mean(np.log(psd))))
    arith = float(np.mean(psd))
    flatness = geom / max(arith, 1e-15)
    hf_ratio = float(np.sum(psd[freqs >= 4500.0]) / max(float(np.sum(psd)), 1e-15))

    return np.concatenate(
        [
            np.mean(lfcc[1:], axis=1),      # 15
            np.std(lfcc[1:], axis=1),       # 15
            np.std(delta[1:6], axis=1),     # 5
            np.array(
                [
                    floor_db / 80.0,
                    jitter * 10.0,
                    shimmer * 5.0,
                    bw_hz / 8000.0,
                    snr_db / 60.0,
                    flatness,
                    hf_ratio * 10.0,
                ],
                dtype=np.float32,
            ),
        ]
    ).astype(np.float32)
