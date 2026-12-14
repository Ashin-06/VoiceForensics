"""Pydantic v2 models for VoiceForensics & ProvenanceLab v2.0."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class SegmentForensicScore(BaseModel):
    start_s: float
    end_s: float
    synthetic_probability: float = Field(ge=0.0, le=1.0)
    splice_boundary_anomaly: float = Field(ge=0.0, le=1.0)
    open_set_novelty: float = Field(ge=0.0, le=1.0)
    silence_floor_db: float
    is_suspicious: bool


class SpliceBoundaryEstimate(BaseModel):
    estimated_boundary_s: float
    uncertainty_s: float
    confidence: float = Field(ge=0.0, le=1.0)
    calibration_method: str = "calibrated_short_window_logistic"


class CalibrationMetrics(BaseModel):
    brier_score: float = Field(ge=0.0, le=1.0)
    expected_calibration_error: float = Field(ge=0.0, le=1.0)
    evaluation_domain: str
    split_strategy: str = "group_disjoint_train_cal_test"
    short_window_brier_score: float | None = None
    test_samples: int = 0


class UnknownGeneratorReport(BaseModel):
    train_generators: list[str]
    unseen_generator: str
    auroc: float = Field(ge=0.0, le=1.0)
    brier_score: float = Field(ge=0.0, le=1.0)
    expected_calibration_error: float = Field(ge=0.0, le=1.0)
    synthetic_detection_rate: float = Field(ge=0.0, le=1.0)
    human_false_positive_rate: float = Field(ge=0.0, le=1.0)
    n_human_test: int
    n_unseen_synthetic_test: int


class TrustedSigner(BaseModel):
    """Registered forensic signing identity inside durable TrustedSignerRegistry (VF-39/41/42)."""

    signer_id: str
    key_id: str = "k1"
    organization: str
    public_key_pem: str
    public_key_sha256: str = ""
    valid_from_utc: str
    valid_until_utc: str
    registered_by: str = "system"
    registered_at_utc: str = ""
    is_active: bool = True
    revoked: bool = False
    revoked_at: str | None = None
    revoke_reason: str | None = None
    revoked_by: str | None = None


class EvidenceVerificationResult(BaseModel):
    """Explicit separation of cryptographic chain integrity vs external signer trust (VF-36/39)."""

    cryptographically_intact: bool
    signer_trusted: bool
    valid: bool
    signer_id: str | None = None
    signer_revoked: bool = False
    key_valid_at_signing_time: bool = False
    verification_mode: str
    reasons: list[str] = Field(default_factory=list)


class CustodyEvent(BaseModel):
    """Hash-linked step inside a VoiceEvidenceChain custody log."""

    seq: int
    event_type: str
    timestamp_utc: str
    details: dict[str, Any] = Field(default_factory=dict)
    prev_event_hash: str
    event_hash: str


class VoiceEvidenceChain(BaseModel):
    """Ed25519-signed, hash-linked Chain-of-Custody envelope (vse-1.0, VF-35/36)."""

    schema_version: str = "vse-1.0"
    evidence_id: str
    signer_id: str = "voiceforensics-local-signer"
    original_file_sha256: str
    decoded_pcm_sha256: str
    recording_sha256: str
    sample_rate: int
    duration_s: float
    timestamp_utc: str
    tool_versions: dict[str, str]
    transformations_detected: list[str] = Field(default_factory=list)
    findings_summary: dict[str, Any]
    uncertainty_note: str
    events: list[CustodyEvent] = Field(default_factory=list)
    chain_tip_hash: str
    signature_algorithm: str = "Ed25519"
    public_key_pem: str
    signature: str


class TransformationSignals(BaseModel):
    estimated_bandwidth_hz: float
    telephony_8khz_detected: bool
    lossy_compression_detected: bool
    estimated_snr_proxy_db: float
    f0_delta_jitter_proxy: float = 0.0
    rms_delta_shimmer_proxy: float = 0.0
    indicators: list[str] = Field(default_factory=list)


class ForensicEvidenceReport(BaseModel):
    duration_s: float
    synthetic_probability: float = Field(ge=0.0, le=1.0)
    confidence_level: str
    origin_classification: str
    open_set_novelty_score: float = Field(ge=0.0, le=1.0)
    calibration: CalibrationMetrics
    transformation_signals: TransformationSignals
    splice_boundaries: list[SpliceBoundaryEstimate] = Field(default_factory=list)
    suspicious_segments: list[SegmentForensicScore] = Field(default_factory=list)
    segment_timeline: list[SegmentForensicScore] = Field(default_factory=list)
    evidence_findings: list[str] = Field(default_factory=list)
    chain_of_custody: VoiceEvidenceChain | None = None


class WatermarkEmbedResult(BaseModel):
    format_version: str = "dsss-v2"
    key_id: str = "default"
    payload_bits: str
    content_id: str
    snr_db: float
    duration_s: float
    band_hz: tuple[float, float] = (1200.0, 3400.0)


class WatermarkDetectResult(BaseModel):
    format_version: str = "dsss-v2"
    matched_key_id: str | None = None
    watermark_detected: bool
    extracted_bits: str
    correlation_score: float
    bit_error_rate: float = Field(ge=0.0, le=1.0)
    p_value: float = Field(ge=0.0, le=1.0)
    sync_offset_frames: int = 0


class ProvenanceSignature(BaseModel):
    ioi_histogram: list[float]
    pitch_contour_bins: list[int]
    lexical_tokens: list[str]
    lexical_simhash: str
    speech_rate_hz: float


class LaunderingTrialResult(BaseModel):
    attack_name: str
    watermark_detected: bool
    watermark_ber: float
    watermark_p_value: float
    rhythm_similarity: float
    prosody_similarity: float
    lexical_similarity: float
    content_similarity_score: float
    combined_provenance_score: float
    origin_laundering_evidence: str
    laundering_detected: bool
    asr_transcript: str = ""


class LaunderingBenchmarkReport(BaseModel):
    source_transcript: str
    watermark_embed_snr_db: float
    trials: list[LaunderingTrialResult]


class TTSFinding(BaseModel):
    category: str
    severity: str
    detail: str
    matched_snippet: str


class TTSSanitizationResult(BaseModel):
    original_text: str
    sanitized_text: str
    is_safe: bool
    provider_dialect: str = "generic"
    parser_failed_closed: bool = False
    findings: list[TTSFinding] = Field(default_factory=list)


class PronunciationAuditResult(BaseModel):
    total_entries: int
    flagged_count: int
    findings: list[TTSFinding] = Field(default_factory=list)


class SilenceGuardResult(BaseModel):
    allow_transcript: bool
    action: str = "allow"  # allow | review_uncertain | drop_phantom
    hallucination_risk: float = Field(ge=0.0, le=1.0)
    segment_rms_db: float
    estimated_snr_db: float
    voiced_ratio: float
    transcript: str
    sanitized_text: str
    reasons: list[str] = Field(default_factory=list)


class TrafficClassMetrics(BaseModel):
    response_class: str
    sample_count: int
    mean_packet_bytes: float
    mean_duration_ms: float


class SideChannelDefenseResult(BaseModel):
    defense_name: str
    attacker_accuracy: float = Field(ge=0.0, le=1.0)
    random_baseline_accuracy: float = Field(ge=0.0, le=1.0)
    leakage_advantage: float
    bandwidth_overhead_pct: float
    added_latency_ms: float


class SideChannelReport(BaseModel):
    simulation_mode: str = "synthetic_vbr_archetypes_session_disjoint_cv"
    classes: list[TrafficClassMetrics]
    total_traces: int
    baseline_vbr: SideChannelDefenseResult
    padded_constant_rate: SideChannelDefenseResult


class ConsentScope(BaseModel):
    allowed_purposes: list[str]
    allowed_platforms: list[str] = Field(default_factory=lambda: ["voiceforensics_sdk"])
    commercial_allowed: bool = False
    max_duration_s: float = Field(default=30.0, gt=0.0, le=120.0)
    max_generations: int = Field(default=100, ge=1, le=1000)
    expires_at: float


class ConsentChallenge(BaseModel):
    """One-time spoken phrase challenge proving live voice owner authorization."""

    challenge_id: str
    voice_id: str
    owner_id: str
    spoken_phrase: str
    expires_at: float


class SignedConsentRecord(BaseModel):
    """Signed consent credential binding biometric commitment, challenge hash & assurance level."""

    consent_id: str
    voice_id: str
    owner_id: str = "owner"
    speaker_name: str
    voiceprint_sha256: str
    challenge_audio_sha256: str | None = None
    biometric_storage_mode: str = "aes_256_gcm_encrypted"
    anti_spoof_checked: bool = False
    anti_spoof_synthetic_probability: float | None = None
    identity_assurance_level: str = "L0_enrollment_only"
    independent_identity_ref: str | None = None
    scope: ConsentScope
    issued_at: float
    signature: str


class CloneRequest(BaseModel):
    consent_id: str
    voice_id: str
    purpose: str
    platform: str = "voiceforensics_sdk"
    is_commercial: bool = False
    requested_duration_s: float = Field(..., gt=0.0, le=120.0)
    text_to_speak: str = Field(..., min_length=1, max_length=2000)


class ConsentDecision(BaseModel):
    allowed: bool
    reason: str
    violated_checks: list[str] = Field(default_factory=list)
    voiceprint_similarity: float | None = None
    generations_used: int = 0
    revoked: bool = False
    identity_assurance_level: str | None = None


class ConsentLifecycleDemoReport(BaseModel):
    consent_id: str
    voice_id: str
    checks: list[dict[str, object]]
