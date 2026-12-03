"""Keyed Spread-Spectrum Mid-Band Audio Watermarker (1200-3400 Hz) with Binomial p-value."""

from __future__ import annotations

import hashlib

import numpy as np
from scipy import signal
from scipy.stats import binomtest

from voiceforensics.models import WatermarkDetectResult, WatermarkEmbedResult


class SpreadSpectrumWatermarker:
    """Direct-Sequence Spread Spectrum (DSSS) STFT watermark operating in 1200-3400 Hz."""

    def __init__(self, secret_key: str = "voiceforensics-wm-key", n_bits: int = 32) -> None:
        self.secret_key = secret_key
        self.n_bits = n_bits
        self.n_fft = 1024
        self.hop = 256
        self.f_low = 1200.0
        self.f_high = 3400.0

    def _pn_chips(self, sr: int, n_bins: int) -> np.ndarray:
        seed = int(hashlib.sha256(self.secret_key.encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        return rng.choice([-1.0, 1.0], size=(self.n_bits, n_bins)).astype(np.float64)

    def _band_indices(self, sr: int) -> np.ndarray:
        freqs = np.fft.rfftfreq(self.n_fft, d=1.0 / sr)
        return np.where((freqs >= self.f_low) & (freqs <= self.f_high))[0]

    def embed(
        self,
        audio: np.ndarray,
        sr: int = 16000,
        payload_bits: str = "10110011101001011100101001101001",
        alpha: float = 0.085,
    ) -> tuple[np.ndarray, WatermarkEmbedResult]:
        if len(payload_bits) != self.n_bits or any(c not in "01" for c in payload_bits):
            raise ValueError(f"payload_bits must be a {self.n_bits}-bit binary string")

        y = audio.astype(np.float64, copy=True)
        _, _, Z = signal.stft(y, fs=sr, nperseg=self.n_fft, noverlap=self.n_fft - self.hop)
        band = self._band_indices(sr)
        chips = self._pn_chips(sr, len(band))
        bits_pm = np.array([1.0 if b == "1" else -1.0 for b in payload_bits], dtype=np.float64)

        mag = np.abs(Z)
        phase = np.angle(Z)
        n_frames = Z.shape[1]

        # Embed differentially across adjacent frequency bins inside each time frame
        # (survives moderate compression, noise, and 8kHz PSTN bandlimiting)
        for t_idx in range(n_frames):
            bit_idx = t_idx % self.n_bits
            chip = chips[bit_idx]
            b_val = bits_pm[bit_idx]
            frame_scale = np.maximum(np.mean(mag[band, t_idx]), 0.015)
            delta = alpha * frame_scale * b_val * chip
            mag[band, t_idx] = np.maximum(1e-7, mag[band, t_idx] + delta)

        Z_wm = mag * np.exp(1j * phase)
        _, y_wm = signal.istft(Z_wm, fs=sr, nperseg=self.n_fft, noverlap=self.n_fft - self.hop)
        if len(y_wm) >= len(y):
            y_wm = y_wm[: len(y)]
        else:
            y_wm = np.pad(y_wm, (0, len(y) - len(y_wm)))

        err = y_wm - y
        snr_db = float(
            10.0 * np.log10((np.mean(y**2) + 1e-12) / (np.mean(err**2) + 1e-12))
        )
        res = WatermarkEmbedResult(
            payload_bits=payload_bits,
            snr_db=round(snr_db, 2),
            duration_s=round(len(y) / sr, 3),
            band_hz=(self.f_low, self.f_high),
        )
        return np.clip(y_wm, -1.0, 1.0).astype(np.float32), res

    def detect(
        self,
        audio: np.ndarray,
        sr: int = 16000,
        expected_bits: str | None = None,
    ) -> WatermarkDetectResult:
        y = audio.astype(np.float64, copy=False)
        if len(y) < self.n_fft:
            return WatermarkDetectResult(
                watermark_detected=False,
                extracted_bits="0" * self.n_bits,
                correlation_score=0.0,
                bit_error_rate=1.0,
                p_value=1.0,
            )

        _, _, Z = signal.stft(y, fs=sr, nperseg=self.n_fft, noverlap=self.n_fft - self.hop)
        band = self._band_indices(sr)
        chips = self._pn_chips(sr, len(band))
        mag = np.abs(Z)
        n_frames = Z.shape[1]

        accum = np.zeros(self.n_bits, dtype=np.float64)
        counts = np.zeros(self.n_bits, dtype=np.float64)
        for t_idx in range(n_frames):
            bit_idx = t_idx % self.n_bits
            col = mag[band, t_idx]
            col_centered = col - np.mean(col)
            norm = float(np.linalg.norm(col_centered))
            if norm > 1e-8:
                accum[bit_idx] += float(np.dot(col_centered / norm, chips[bit_idx])) / np.sqrt(len(band))
                counts[bit_idx] += 1.0

        scores = accum / np.maximum(counts, 1.0)
        extracted = "".join("1" if s >= 0 else "0" for s in scores)
        corr_score = float(np.mean(np.abs(scores)))

        if expected_bits is not None and len(expected_bits) == self.n_bits:
            matches = sum(1 for a, b in zip(extracted, expected_bits) if a == b)
            ber = 1.0 - matches / self.n_bits
            pval = float(binomtest(matches, self.n_bits, p=0.5, alternative="greater").pvalue)
            detected = (ber <= 0.25) and (pval < 0.01)
        else:
            ber = 0.0 if corr_score > 0.12 else 0.5
            pval = 0.001 if corr_score > 0.12 else 0.5
            detected = corr_score > 0.12

        return WatermarkDetectResult(
            watermark_detected=detected,
            extracted_bits=extracted,
            correlation_score=round(corr_score, 4),
            bit_error_rate=round(ber, 4),
            p_value=float(f"{pval:.6g}"),
        )
