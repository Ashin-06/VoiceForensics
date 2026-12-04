"""Adversarial Audio Cascade Survival Bench &DSP Degradation Stress Lab (v5.6.0).

Quantifies *where* watermarks, acoustic rhythm provenance, and anti-spoofing detectors
break under chained real-world transformations (codec -> bandpass -> compressor -> reverb
-> noise -> pitch/speed warp), including Stage 0 pre-transform baseline attribution and
strict schema/parameter validation.
"""

from __future__ import annotations

import hashlib
import math
from enum import Enum
from typing import Any

import numpy as np
from pydantic import BaseModel, Field, model_validator

from voiceforensics.forensics.analyzer import VoiceForensicAnalyzer
from voiceforensics.provenance.rhythm_provenance import RhythmProvenanceEngine
from voiceforensics.provenance.watermark import SpreadSpectrumWatermarker


class CascadeStageKind(str, Enum):
    """Supported deterministic DSP degradation transformations."""

    G711_8KHZ = "g711_8khz"
    BANDPASS = "bandpass"
    DYNAMIC_COMPRESS = "dynamic_compress"
    ROOM_REVERB = "room_reverb"
    NOISE_SNR = "noise_snr"
    PITCH_SHIFT = "pitch_shift"
    SPEED_WARP = "speed_warp"


class CascadeStageSpec(BaseModel):
    """Single cumulative transformation stage in an adversarial provenance cascade."""

    name: str = Field(min_length=1)
    kind: CascadeStageKind
    params: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_stage_params(self) -> CascadeStageSpec:
        allowed_keys: dict[CascadeStageKind, set[str]] = {
            CascadeStageKind.G711_8KHZ: set(),
            CascadeStageKind.BANDPASS: {"low_hz", "high_hz"},
            CascadeStageKind.DYNAMIC_COMPRESS: {"threshold", "ratio"},
            CascadeStageKind.ROOM_REVERB: {"decay", "delay_ms"},
            CascadeStageKind.NOISE_SNR: {"snr_db"},
            CascadeStageKind.PITCH_SHIFT: {"factor", "semitones"},
            CascadeStageKind.SPEED_WARP: {"rate"},
        }
        unknown = set(self.params) - allowed_keys[self.kind]
        if unknown:
            raise ValueError(
                f"Unsupported parameter(s) {sorted(unknown)} for cascade stage kind '{self.kind.value}'"
            )

        for key, value in self.params.items():
            if not math.isfinite(float(value)):
                raise ValueError(f"Non-finite parameter {key}={value!r} for stage '{self.name}'")

        if self.kind == CascadeStageKind.BANDPASS:
            low = float(self.params.get("low_hz", 300.0))
            high = float(self.params.get("high_hz", 3400.0))
            if low <= 0.0 or high <= low:
                raise ValueError(f"Invalid bandpass bounds: low_hz={low}, high_hz={high}")
        elif self.kind == CascadeStageKind.DYNAMIC_COMPRESS:
            threshold = float(self.params.get("threshold", 0.25))
            ratio = float(self.params.get("ratio", 4.0))
            if not (0.0 < threshold <= 1.0) or ratio < 1.0:
                raise ValueError(
                    f"Invalid compressor parameters: threshold={threshold}, ratio={ratio}"
                )
        elif self.kind == CascadeStageKind.ROOM_REVERB:
            decay = float(self.params.get("decay", 0.28))
            delay_ms = float(self.params.get("delay_ms", 28.0))
            if not (0.0 <= decay <= 0.95) or delay_ms <= 0.0:
                raise ValueError(
                    f"Invalid room_reverb parameters: decay={decay}, delay_ms={delay_ms}"
                )
        elif self.kind == CascadeStageKind.NOISE_SNR:
            snr_db = float(self.params.get("snr_db", 12.0))
            if not (-20.0 <= snr_db <= 80.0):
                raise ValueError(f"Invalid noise_snr snr_db={snr_db}")
        elif self.kind == CascadeStageKind.PITCH_SHIFT:
            if "factor" in self.params and "semitones" in self.params:
                raise ValueError("Specify either 'factor' or 'semitones' for pitch_shift, not both")
            factor = float(self.params.get("factor", 1.0))
            semitones = float(self.params.get("semitones", 0.0))
            if factor <= 0.0 or not (0.25 <= factor <= 4.0) or not (-24.0 <= semitones <= 24.0):
                raise ValueError(f"Invalid pitch_shift parameters: factor={factor}, semitones={semitones}")
        elif self.kind == CascadeStageKind.SPEED_WARP:
            rate = float(self.params.get("rate", 1.0))
            if not (0.5 <= rate <= 2.0):
                raise ValueError(f"Invalid speed_warp rate={rate}")
        return self


class CascadeStageOutcome(BaseModel):
    stage_index: int
    stage_name: str
    kind: str
    input_sha256: str
    output_sha256: str
    applied_params: dict[str, float] = Field(default_factory=dict)
    sample_rate: int
    duration_s: float
    clipped_ratio: float = Field(ge=0.0, le=1.0)
    snr_delta_db: float
    watermark_detected: bool
    watermark_ber: float = Field(ge=0.0, le=1.0)
    rhythm_similarity: float = Field(ge=0.0, le=1.0)
    synthetic_probability: float = Field(ge=0.0, le=1.0)
    origin_classification: str
    abstained: bool
    failure_reasons: list[str] = Field(default_factory=list)


class CascadeSurvivalReport(BaseModel):
    """Tracks exact breakdown stage of watermarks, rhythm provenance & anti-spoof detectors."""

    simulation_scope: str = "dsp_acoustic_cascade"
    content_id: str
    total_stages: int
    baseline_passed: bool
    baseline_failure_reasons: list[str] = Field(default_factory=list)
    watermark_break_stage: str | None = None
    forensic_evasion_stage: str | None = None
    abstention_triggered_stage: str | None = None
    watermark_survived: bool
    rhythm_signature_survived: bool
    forensic_classifier_survived: bool
    overall_provenance_survived: bool
    provenance_survived_all_stages: bool
    stages: list[CascadeStageOutcome] = Field(default_factory=list)


def _audio_sha256(audio: np.ndarray) -> str:
    arr = np.ascontiguousarray(audio, dtype=np.float32)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _estimate_snr_db(reference: np.ndarray, degraded: np.ndarray) -> float:
    n = min(len(reference), len(degraded))
    if n == 0:
        return 0.0
    ref = reference[:n].astype(np.float64)
    deg = degraded[:n].astype(np.float64)
    sig_power = float(np.mean(ref**2)) + 1e-12
    err_power = float(np.mean((ref - deg) ** 2)) + 1e-12
    return round(10.0 * float(np.log10(sig_power / err_power)), 3)


def _apply_stage(
    audio: np.ndarray,
    sr: int,
    spec: CascadeStageSpec,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, float]]:
    arr = np.asarray(audio, dtype=np.float64)
    if spec.kind == CascadeStageKind.G711_8KHZ:
        step = max(1, round(sr / 8000.0))
        down = arr[::step]
        up = np.interp(
            np.linspace(0, len(down) - 1, num=len(arr), dtype=np.float64),
            np.arange(len(down), dtype=np.float64),
            down,
        )
        mu = 255.0
        comp = np.sign(up) * np.log1p(mu * np.abs(up)) / np.log1p(mu)
        quant = np.round(comp * 127.0) / 127.0
        exp = np.sign(quant) * (1.0 / mu) * ((1.0 + mu) ** np.abs(quant) - 1.0)
        return np.clip(exp, -1.0, 1.0).astype(np.float32), {"target_hz": 8000.0, "mu": mu}

    if spec.kind == CascadeStageKind.BANDPASS:
        low = float(spec.params.get("low_hz", 300.0))
        high = min(float(spec.params.get("high_hz", 3400.0)), (sr / 2.0) - 1.0)
        if high <= low:
            raise ValueError(
                f"Bandpass high_hz ({high}) must exceed low_hz ({low}) below Nyquist ({sr / 2.0})"
            )
        freqs = np.fft.rfftfreq(len(arr), d=1.0 / sr)
        spec_fft = np.fft.rfft(arr)
        mask = (freqs >= low) & (freqs <= high)
        return (
            np.clip(np.fft.irfft(spec_fft * mask, n=len(arr)), -1.0, 1.0).astype(np.float32),
            {"low_hz": low, "high_hz": high},
        )

    if spec.kind == CascadeStageKind.DYNAMIC_COMPRESS:
        threshold = float(spec.params.get("threshold", 0.25))
        ratio = float(spec.params.get("ratio", 4.0))
        mag = np.abs(arr)
        gain = np.where(mag > threshold, (threshold + (mag - threshold) / ratio) / (mag + 1e-8), 1.0)
        return (
            np.clip(arr * gain * 1.15, -1.0, 1.0).astype(np.float32),
            {"threshold": threshold, "ratio": ratio},
        )

    if spec.kind == CascadeStageKind.ROOM_REVERB:
        decay = float(spec.params.get("decay", 0.28))
        delay_ms = float(spec.params.get("delay_ms", 28.0))
        delay_samples = max(1, int(sr * delay_ms / 1000.0))
        out = arr.copy()
        if delay_samples < len(arr):
            out[delay_samples:] += decay * arr[:-delay_samples]
        peak = float(np.max(np.abs(out))) + 1e-8
        return (
            (out / max(1.0, peak)).astype(np.float32),
            {"decay": decay, "delay_ms": delay_ms},
        )

    if spec.kind == CascadeStageKind.NOISE_SNR:
        snr_db = float(spec.params.get("snr_db", 12.0))
        sig_power = float(np.mean(arr**2)) + 1e-8
        noise_std = float(np.sqrt(sig_power / (10.0 ** (snr_db / 10.0))))
        noise = rng.normal(0.0, noise_std, size=len(arr))
        return (
            np.clip(arr + noise, -1.0, 1.0).astype(np.float32),
            {"snr_db": snr_db},
        )

    if spec.kind == CascadeStageKind.PITCH_SHIFT:
        if "semitones" in spec.params:
            factor = float(2.0 ** (float(spec.params["semitones"]) / 12.0))
        else:
            factor = float(spec.params.get("factor", 1.06))
        idx = np.arange(len(arr), dtype=np.float64) * factor
        shifted = np.interp(idx, np.arange(len(arr), dtype=np.float64), arr, left=0.0, right=0.0)
        return np.clip(shifted, -1.0, 1.0).astype(np.float32), {"factor": round(factor, 6)}

    if spec.kind == CascadeStageKind.SPEED_WARP:
        rate = float(spec.params.get("rate", 1.05))
        n_out = max(64, int(len(arr) / rate))
        warped = np.interp(
            np.linspace(0, len(arr) - 1, num=n_out, dtype=np.float64),
            np.arange(len(arr), dtype=np.float64),
            arr,
        )
        if len(warped) < len(arr):
            warped = np.pad(warped, (0, len(arr) - len(warped)))
        else:
            warped = warped[: len(arr)]
        return np.clip(warped, -1.0, 1.0).astype(np.float32), {"rate": rate}

    raise ValueError(f"Unknown cascade stage kind: {spec.kind!r}")


class ProvenanceCascadeBench:
    """Runs cumulative DSP degradation cascades against watermark + rhythm + forensic analyzers."""

    def __init__(
        self,
        *,
        seed: int = 1337,
        rhythm_threshold: float = 0.50,
        watermark_alpha: float = 0.14,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.rhythm_threshold = float(rhythm_threshold)
        self.watermark_alpha = float(watermark_alpha)
        self.watermarker = SpreadSpectrumWatermarker()
        self.rhythm = RhythmProvenanceEngine()
        self.analyzer = VoiceForensicAnalyzer()

    @staticmethod
    def default_adversarial_cascade() -> list[CascadeStageSpec]:
        return [
            CascadeStageSpec(name="pstn_g711_8khz", kind=CascadeStageKind.G711_8KHZ),
            CascadeStageSpec(
                name="telephony_bandpass_300_3400",
                kind=CascadeStageKind.BANDPASS,
                params={"low_hz": 300.0, "high_hz": 3400.0},
            ),
            CascadeStageSpec(
                name="agc_dynamic_compress",
                kind=CascadeStageKind.DYNAMIC_COMPRESS,
                params={"threshold": 0.22, "ratio": 4.5},
            ),
            CascadeStageSpec(
                name="room_reverb_28ms",
                kind=CascadeStageKind.ROOM_REVERB,
                params={"decay": 0.25, "delay_ms": 28.0},
            ),
            CascadeStageSpec(
                name="ambient_noise_12db",
                kind=CascadeStageKind.NOISE_SNR,
                params={"snr_db": 12.0},
            ),
            CascadeStageSpec(
                name="speed_warp_106",
                kind=CascadeStageKind.SPEED_WARP,
                params={"rate": 1.06},
            ),
        ]

    def _evaluate_stage(
        self,
        *,
        stage_index: int,
        stage_name: str,
        kind: str,
        prev_audio: np.ndarray,
        cur_audio: np.ndarray,
        sr: int,
        content_id: str,
        expected_bits: str,
        ref_rhythm: Any,
        transcript: str,
        expected_synthetic: bool,
    ) -> tuple[CascadeStageOutcome, list[str]]:
        in_hash = _audio_sha256(prev_audio)
        out_hash = _audio_sha256(cur_audio)
        wm = self.watermarker.detect(
            cur_audio, sr=sr, expected_bits=expected_bits, content_id=content_id
        )
        cur_rhythm = self.rhythm.extract_signature(cur_audio, sr=sr, transcript=transcript)
        rcmp = self.rhythm.compare(ref_rhythm, cur_rhythm, watermark_detected=wm.watermark_detected)
        rhythm_sim = float(rcmp.get("rhythm_similarity", 0.0))
        ev = self.analyzer.analyze_with_abstention(cur_audio, sr)
        abstained = ev.origin_classification == "ABSTAINED_INSUFFICIENT_EVIDENCE"
        syn_prob = float(ev.synthetic_probability)

        failures: list[str] = []
        if not wm.watermark_detected:
            failures.append(f"watermark_lost(ber={wm.bit_error_rate:.3f})")
        if rhythm_sim < self.rhythm_threshold:
            failures.append(f"rhythm_drift(sim={rhythm_sim:.3f}<{self.rhythm_threshold:.2f})")
        if abstained:
            failures.append("forensic_abstained")
        elif expected_synthetic and syn_prob < 0.50:
            failures.append(f"synthetic_evasion(p={syn_prob:.3f})")

        clipped = float(np.mean(np.abs(cur_audio) >= 0.995)) if len(cur_audio) else 0.0
        outcome = CascadeStageOutcome(
            stage_index=stage_index,
            stage_name=stage_name,
            kind=kind,
            input_sha256=in_hash,
            output_sha256=out_hash,
            sample_rate=sr,
            duration_s=round(len(cur_audio) / float(sr), 4),
            clipped_ratio=round(clipped, 6),
            snr_delta_db=_estimate_snr_db(prev_audio, cur_audio),
            watermark_detected=bool(wm.watermark_detected),
            watermark_ber=round(float(wm.bit_error_rate), 4),
            rhythm_similarity=round(rhythm_sim, 4),
            synthetic_probability=round(syn_prob, 4),
            origin_classification=ev.origin_classification,
            abstained=abstained,
            failure_reasons=failures,
        )
        return outcome, failures

    def run_cascade(
        self,
        audio: np.ndarray,
        *,
        sr: int = 16000,
        content_id: str = "cascade-sample",
        stages: list[CascadeStageSpec] | None = None,
        transcript: str = "",
        expected_synthetic: bool = True,
    ) -> CascadeSurvivalReport:
        stage_list = stages or self.default_adversarial_cascade()
        raw_audio = np.asarray(audio, dtype=np.float32)
        marked, embed_res = self.watermarker.embed(
            raw_audio, sr=sr, content_id=content_id, alpha=self.watermark_alpha
        )
        ref_rhythm = self.rhythm.extract_signature(marked, sr=sr, transcript=transcript)

        baseline_outcome, baseline_failures = self._evaluate_stage(
            stage_index=0,
            stage_name="baseline_embedded",
            kind="baseline_untransformed",
            prev_audio=raw_audio,
            cur_audio=marked,
            sr=sr,
            content_id=content_id,
            expected_bits=embed_res.payload_bits,
            ref_rhythm=ref_rhythm,
            transcript=transcript,
            expected_synthetic=expected_synthetic,
        )

        cur = marked.copy()
        outcomes: list[CascadeStageOutcome] = [baseline_outcome]
        wm_break: str | None = None
        evasion_stage: str | None = None
        abstain_stage: str | None = None
        watermark_survived = baseline_outcome.watermark_detected
        rhythm_survived = baseline_outcome.rhythm_similarity >= self.rhythm_threshold
        forensic_survived = not baseline_outcome.abstained and (
            not expected_synthetic or baseline_outcome.synthetic_probability >= 0.50
        )

        for idx, spec in enumerate(stage_list, start=1):
            prev = cur
            cur, applied_params = _apply_stage(prev, sr, spec, self.rng)
            outcome, _failures = self._evaluate_stage(
                stage_index=idx,
                stage_name=spec.name,
                kind=spec.kind.value,
                prev_audio=prev,
                cur_audio=cur,
                sr=sr,
                content_id=content_id,
                expected_bits=embed_res.payload_bits,
                ref_rhythm=ref_rhythm,
                transcript=transcript,
                expected_synthetic=expected_synthetic,
            )
            outcome.applied_params = applied_params

            if not outcome.watermark_detected:
                watermark_survived = False
                if wm_break is None:
                    wm_break = spec.name
            if outcome.rhythm_similarity < self.rhythm_threshold:
                rhythm_survived = False
            if outcome.abstained:
                forensic_survived = False
                if abstain_stage is None:
                    abstain_stage = spec.name
            elif expected_synthetic and outcome.synthetic_probability < 0.50:
                forensic_survived = False
                if evasion_stage is None:
                    evasion_stage = spec.name

            outcomes.append(outcome)

        overall_survived = bool(
            not baseline_failures and watermark_survived and rhythm_survived and forensic_survived
        )
        return CascadeSurvivalReport(
            content_id=content_id,
            total_stages=len(stage_list),
            baseline_passed=len(baseline_failures) == 0,
            baseline_failure_reasons=baseline_failures,
            watermark_break_stage=wm_break,
            forensic_evasion_stage=evasion_stage,
            abstention_triggered_stage=abstain_stage,
            watermark_survived=watermark_survived,
            rhythm_signature_survived=rhythm_survived,
            forensic_classifier_survived=forensic_survived,
            overall_provenance_survived=overall_survived,
            provenance_survived_all_stages=overall_survived,
            stages=outcomes,
        )
