"""Keyed Spread-Spectrum Mid-Band Audio Watermarker with KeyRing Rotation & Sync Offset Recovery."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets

import numpy as np
from scipy import signal
from scipy.stats import binomtest, norm

from voiceforensics.models import WatermarkDetectResult, WatermarkEmbedResult


class WatermarkKeyRing:
    """Manages versioned watermark key IDs and key rotation across services (VF-21)."""

    def __init__(self, initial_keys: dict[str, str] | None = None, active_key_id: str | None = None) -> None:
        self._keys: dict[str, bytes] = {}
        if initial_keys:
            for kid, sec in initial_keys.items():
                self.register_key(kid, sec)
            self.active_key_id = active_key_id or next(iter(initial_keys))
        else:
            default_id = active_key_id or "k1"
            self.register_key(default_id, secrets.token_hex(32))
            self.active_key_id = default_id

    def register_key(self, key_id: str, secret: str) -> None:
        self._keys[key_id] = secret.encode("utf-8")

    def rotate_key(self, new_key_id: str, new_secret: str | None = None) -> str:
        sec = new_secret or secrets.token_hex(32)
        self.register_key(new_key_id, sec)
        self.active_key_id = new_key_id
        return new_key_id

    def get_secret(self, key_id: str | None = None) -> tuple[str, bytes]:
        kid = key_id or self.active_key_id
        if kid not in self._keys:
            raise KeyError(f"Unknown watermark key_id: {kid}")
        return kid, self._keys[kid]

    def list_key_ids(self) -> list[str]:
        return list(self._keys.keys())


class SpreadSpectrumWatermarker:
    """Direct-Sequence Spread Spectrum (DSSS) dsss-v2 STFT watermark in 1200-3400 Hz."""

    def __init__(
        self,
        secret_key: str | None = None,
        n_bits: int = 32,
        key_ring: WatermarkKeyRing | None = None,
        key_id: str = "k1",
    ) -> None:
        env_key = os.environ.get("VOICEFORENSICS_WM_SECRET")
        if key_ring is not None:
            self.key_ring = key_ring
            self.key_source = "key_ring"
        elif secret_key is not None:
            self.key_ring = WatermarkKeyRing({key_id: secret_key}, active_key_id=key_id)
            self.key_source = "explicit"
        elif env_key:
            self.key_ring = WatermarkKeyRing({key_id: env_key}, active_key_id=key_id)
            self.key_source = "env"
        else:
            self.key_ring = WatermarkKeyRing({key_id: secrets.token_hex(32)}, active_key_id=key_id)
            self.key_source = "ephemeral_random"
        self.n_bits = n_bits
        self.n_fft = 1024
        self.hop = 256
        self.f_low = 1200.0
        self.f_high = 3400.0

    def _pn_chips(self, sr: int, n_bins: int, content_id: str = "default", key_id: str | None = None) -> tuple[str, np.ndarray]:
        resolved_kid, sec_bytes = self.key_ring.get_secret(key_id)
        msg = f"dsss-v2|{resolved_kid}|{content_id}".encode("utf-8")
        digest = hmac.new(sec_bytes, msg, hashlib.sha256).digest()
        seed_seq = np.random.SeedSequence(list(np.frombuffer(digest, dtype=np.uint32)))
        rng = np.random.default_rng(seed_seq)
        return resolved_kid, rng.choice([-1.0, 1.0], size=(self.n_bits, n_bins)).astype(np.float64)

    def _band_indices(self, sr: int) -> np.ndarray:
        freqs = np.fft.rfftfreq(self.n_fft, d=1.0 / sr)
        return np.where((freqs >= self.f_low) & (freqs <= self.f_high))[0]

    def embed(
        self,
        audio: np.ndarray,
        sr: int = 16000,
        payload_bits: str = "10110011101001011100101001101001",
        content_id: str = "default",
        alpha: float = 0.085,
        key_id: str | None = None,
    ) -> tuple[np.ndarray, WatermarkEmbedResult]:
        if len(payload_bits) != self.n_bits or any(c not in "01" for c in payload_bits):
            raise ValueError(f"payload_bits must be a {self.n_bits}-bit binary string")

        y = audio.astype(np.float64, copy=True)
        _, _, Z = signal.stft(y, fs=sr, nperseg=self.n_fft, noverlap=self.n_fft - self.hop)
        band = self._band_indices(sr)
        resolved_kid, chips = self._pn_chips(sr, len(band), content_id=content_id, key_id=key_id)
        bits_pm = np.array([1.0 if b == "1" else -1.0 for b in payload_bits], dtype=np.float64)

        mag = np.abs(Z)
        phase = np.angle(Z)
        n_frames = Z.shape[1]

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
            format_version="dsss-v2",
            key_id=resolved_kid,
            payload_bits=payload_bits,
            content_id=content_id,
            snr_db=round(snr_db, 2),
            duration_s=round(len(y) / sr, 3),
            band_hz=(self.f_low, self.f_high),
        )
        return np.clip(y_wm, -1.0, 1.0).astype(np.float32), res

    def _decode_at_offset(
        self, mag: np.ndarray, band: np.ndarray, chips: np.ndarray, offset: int
    ) -> tuple[np.ndarray, float]:
        n_frames = mag.shape[1]
        accum = np.zeros(self.n_bits, dtype=np.float64)
        counts = np.zeros(self.n_bits, dtype=np.float64)
        for t_idx in range(n_frames):
            bit_idx = (t_idx + offset) % self.n_bits
            col = mag[band, t_idx]
            col_centered = col - np.mean(col)
            norm_v = float(np.linalg.norm(col_centered))
            if norm_v > 1e-8:
                accum[bit_idx] += float(np.dot(col_centered / norm_v, chips[bit_idx])) / np.sqrt(len(band))
                counts[bit_idx] += 1.0
        scores = accum / np.maximum(counts, 1.0)
        return scores, float(np.mean(np.abs(scores)))

    def detect(
        self,
        audio: np.ndarray,
        sr: int = 16000,
        expected_bits: str | None = None,
        content_id: str = "default",
        key_id: str | None = None,
    ) -> WatermarkDetectResult:
        y = audio.astype(np.float64, copy=False)
        if len(y) < self.n_fft:
            return WatermarkDetectResult(
                format_version="dsss-v2",
                matched_key_id=None,
                watermark_detected=False,
                extracted_bits="0" * self.n_bits,
                correlation_score=0.0,
                bit_error_rate=1.0,
                p_value=1.0,
            )

        _, _, Z = signal.stft(y, fs=sr, nperseg=self.n_fft, noverlap=self.n_fft - self.hop)
        band = self._band_indices(sr)
        mag = np.abs(Z)

        candidate_kids = [key_id] if key_id is not None else self.key_ring.list_key_ids()
        n_tests = self.n_bits * max(len(candidate_kids), 1)

        best_kid = candidate_kids[0]
        best_offset = 0
        best_scores = np.zeros(self.n_bits, dtype=np.float64)
        best_corr = -1.0

        for kid in candidate_kids:
            resolved_kid, chips = self._pn_chips(sr, len(band), content_id=content_id, key_id=kid)
            for offset in range(self.n_bits):
                scores, corr = self._decode_at_offset(mag, band, chips, offset)
                if corr > best_corr:
                    best_corr = corr
                    best_scores = scores
                    best_offset = offset
                    best_kid = resolved_kid

        extracted = "".join("1" if s >= 0 else "0" for s in best_scores)

        if expected_bits is not None and len(expected_bits) == self.n_bits:
            matches = sum(1 for a, b in zip(extracted, expected_bits) if a == b)
            ber = 1.0 - matches / self.n_bits
            raw_p = float(binomtest(matches, self.n_bits, p=0.5, alternative="greater").pvalue)
            pval = min(1.0, raw_p * n_tests)
            detected = (ber <= 0.25) and (pval < 0.01)
        else:
            std_null = float(np.std(best_scores)) + 1e-6
            z_stat = best_corr / (std_null / np.sqrt(self.n_bits))
            pval = min(1.0, float(norm.sf(max(z_stat, 0.0))) * n_tests)
            ber = 0.0 if (best_corr > 0.06 and pval < 0.01) else 0.5
            detected = (best_corr > 0.06) and (pval < 0.01)

        return WatermarkDetectResult(
            format_version="dsss-v2",
            matched_key_id=best_kid if detected else None,
            watermark_detected=detected,
            extracted_bits=extracted,
            correlation_score=round(best_corr, 4),
            bit_error_rate=round(ber, 4),
            p_value=float(f"{pval:.6g}"),
            sync_offset_frames=best_offset,
        )
