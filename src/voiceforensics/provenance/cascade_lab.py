"""Multi-Stage Acoustic & DSP Laundering Cascade Survival Bench (v5.5)."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from voiceforensics.forensics.analyzer import VoiceForensicAnalyzer
from voiceforensics.forensics.degradation import (
    apply_bandpass_telephony,
    apply_g711_ulaw_8khz,
    apply_noise,
    apply_speed_pitch,
)
from voiceforensics.provenance.rhythm_provenance import RhythmProvenanceEngine
from voiceforensics.provenance.watermark import SpreadSpectrumWatermarker


class CascadeStageSpec(BaseModel):
    """Single cumulative transformation stage in an adversarial provenance cascade."""

    name: str
    kind: str  # g711_8khz | bandpass | dynamic_compress | room_reverb | noise_snr | pitch_shift | speed_warp
    params: dict[str, float] = Field(default_factory=dict)


class CascadeStageOutcome(BaseModel):
    stage_index: int
    stage_name: str
    kind: str
    watermark_detected: bool
    watermark_ber: float = Field(ge=0.0, le=1.0)
    rhythm_similarity: float = Field(ge=0.0, le=1.0)
    synthetic_probability: float = Field(ge=0.0, le=1.0)
    origin_classification: str
    abstained: bool


class CascadeSurvivalReport(BaseModel):
    """Tracks exact breakdown stage of watermarks, rhythm provenance & anti-spoof detectors."""

    simulation_scope: str = "dsp_acoustic_cascade"
    content_id: str
    total_stages: int
    watermark_break_stage: str | None = None
    forensic_evasion_stage: str | None = None
    abstention_triggered_stage: str | None = None
    provenance_survived_all_stages: bool
    stages: list[CascadeStageOutcome] = Field(default_factory=list)


def _apply_stage(audio: np.ndarray, sr: int, spec: CascadeStageSpec, seed: int) -> np.ndarray:
    kind = spec.kind
    p = spec.params
    if kind == "g711_8khz":
        return apply_g711_ulaw_8khz(audio, sr=sr)
    if kind == "bandpass":
        return apply_bandpass_telephony(audio, sr=sr)
    if kind == "dynamic_compress":
        gain = float(p.get("drive", 2.2))
        y = np.tanh(gain * audio.astype(np.float64)) / max(np.tanh(gain), 1e-6)
        return y.astype(np.float32)
    if kind == "room_reverb":
        delay = max(1, int(float(p.get("delay_s", 0.032)) * sr))
        wet = float(p.get("wet", 0.38))
        out = audio.astype(np.float64, copy=True)
        if len(out) > delay:
            out[delay:] += wet * audio[:-delay]
        peak = float(np.max(np.abs(out))) if len(out) else 1.0
        if peak > 0.98:
            out = out / peak * 0.95
        return out.astype(np.float32)
    if kind == "noise_snr":
        return apply_noise(audio, snr_db=float(p.get("snr_db", 14.0)), seed=seed)
    if kind == "pitch_shift":
        return apply_speed_pitch(audio, sr=sr, rate=1.0, semitones=float(p.get("semitones", 2.0)))
    if kind == "speed_warp":
        return apply_speed_pitch(audio, sr=sr, rate=float(p.get("rate", 1.08)), semitones=0.0)
    return audio.astype(np.float32, copy=False)


class ProvenanceCascadeBench:
    """Applies cumulative DSP/channel transforms and measures exact detector/watermark failure points."""

    def __init__(
        self,
        analyzer: VoiceForensicAnalyzer | None = None,
        watermarker: SpreadSpectrumWatermarker | None = None,
    ) -> None:
        self.analyzer = analyzer or VoiceForensicAnalyzer()
        self.wm = watermarker or SpreadSpectrumWatermarker()
        self.rhythm = RhythmProvenanceEngine()

    @staticmethod
    def default_adversarial_cascade() -> list[CascadeStageSpec]:
        return [
            CascadeStageSpec(name="pstn_g711_8khz", kind="g711_8khz"),
            CascadeStageSpec(name="agc_dynamic_compress", kind="dynamic_compress", params={"drive": 2.0}),
            CascadeStageSpec(name="room_reverb_32ms", kind="room_reverb", params={"delay_s": 0.032, "wet": 0.35}),
            CascadeStageSpec(name="ambient_noise_14db", kind="noise_snr", params={"snr_db": 14.0}),
            CascadeStageSpec(name="pitch_shift_2st", kind="pitch_shift", params={"semitones": 2.0}),
            CascadeStageSpec(name="speed_warp_1.08x", kind="speed_warp", params={"rate": 1.08}),
        ]

    def run_cascade(
        self,
        source_audio: np.ndarray,
        *,
        sr: int = 16000,
        stages: list[CascadeStageSpec] | None = None,
        content_id: str = "cascade-01",
        expected_synthetic: bool = True,
    ) -> CascadeSurvivalReport:
        specs = stages or self.default_adversarial_cascade()
        embed_res = self.wm.embed(source_audio, sr=sr, content_id=content_id)
        if isinstance(embed_res, tuple):
            marked = embed_res[0]
        else:
            marked = source_audio
        ref_sig = self.rhythm.extract_signature(marked, sr=sr, transcript="")

        cur = marked.astype(np.float32, copy=True)
        outcomes: list[CascadeStageOutcome] = []
        wm_break: str | None = None
        evasion_stage: str | None = None
        abs_stage: str | None = None

        for idx, spec in enumerate(specs, start=1):
            cur = _apply_stage(cur, sr, spec, seed=100 + idx)
            det = self.wm.detect(cur, sr=sr, content_id=content_id)
            cur_sig = self.rhythm.extract_signature(cur, sr=sr, transcript="")
            rhythm_sim = float(
                self.rhythm.compare(ref_sig, cur_sig, watermark_detected=det.watermark_detected)["rhythm_similarity"]
            )
            rep = self.analyzer.analyze_with_abstention(cur, sr=sr)
            is_abs = rep.origin_classification in {"inconclusive_abstain", "uncertain_open_set"}

            if not det.watermark_detected and wm_break is None:
                wm_break = spec.name
            if is_abs and abs_stage is None:
                abs_stage = spec.name
            if expected_synthetic and rep.origin_classification == "likely_human" and evasion_stage is None:
                evasion_stage = spec.name

            outcomes.append(
                CascadeStageOutcome(
                    stage_index=idx,
                    stage_name=spec.name,
                    kind=spec.kind,
                    watermark_detected=det.watermark_detected,
                    watermark_ber=round(float(det.bit_error_rate), 4),
                    rhythm_similarity=round(rhythm_sim, 4),
                    synthetic_probability=round(float(rep.synthetic_probability), 4),
                    origin_classification=rep.origin_classification,
                    abstained=is_abs,
                )
            )

        survived_all = wm_break is None and evasion_stage is None
        return CascadeSurvivalReport(
            content_id=content_id,
            total_stages=len(specs),
            watermark_break_stage=wm_break,
            forensic_evasion_stage=evasion_stage,
            abstention_triggered_stage=abs_stage,
            provenance_survived_all_stages=survived_all,
            stages=outcomes,
        )
