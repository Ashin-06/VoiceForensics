"""VoiceForensics & ProvenanceLab: Deepfake, Laundering, Consent & TTS Security Suite."""

from voiceforensics.api import create_app, create_sim_app
from voiceforensics.consent.consent_guard import (
    ConsentGuard,
    sign_revocation_ack_receipt,
)
from voiceforensics.consent.race_tester import (
    RevocationRaceReport,
    RevocationRaceTester,
)
from voiceforensics.evidence import (
    TrustedSignerRegistry,
    VoiceEvidencePackager,
    verify_chain_with_public_key,
    verify_self_signed_integrity_only,
)
from voiceforensics.forensics.analyzer import VoiceForensicAnalyzer
from voiceforensics.forensics.external_eval import (
    ExternalDatasetEvaluator,
    ExternalEvalSample,
    ExternalEvaluationReport,
    ManifestValidationReport,
    validate_external_manifest,
)
from voiceforensics.forensics.inaudible import (
    InaudibleInjectionReport,
    detect_inaudible_injection,
)
from voiceforensics.models import (
    CloneRequest,
    ConsentDecision,
    EvidenceVerificationResult,
    ForensicEvidenceReport,
    SignedConsentRecord,
    VoiceEvidenceChain,
)
from voiceforensics.output_security.tts_sanitizer import (
    TTSOutputSanitizer,
    TTSSecurityGateway,
)
from voiceforensics.provenance.cascade_lab import (
    CascadeStageKind,
    CascadeStageOutcome,
    CascadeStageSpec,
    CascadeSurvivalReport,
    ProvenanceCascadeBench,
)
from voiceforensics.provenance.laundering import ProvenanceLaunderingLab
from voiceforensics.provenance.timeline import (
    EvidenceTrustStatus,
    ManipulationTimelineEvent,
    ProvenanceStageNode,
    VoiceInvestigationReport,
    VoiceInvestigator,
    export_case_report_html,
)
from voiceforensics.provenance.watermark import (
    SpreadSpectrumWatermarker,
    WatermarkKeyRing,
)
from voiceforensics.provenance.workbench import export_interactive_workbench_html
from voiceforensics.sidechannel.traffic_lab import TrafficSideChannelLab
from voiceforensics.silence_exploit.silence_guard import SilenceHallucinationGuard

__version__ = "5.7.0"

__all__ = [
    "CascadeStageKind",
    "CascadeStageOutcome",
    "CascadeStageSpec",
    "CascadeSurvivalReport",
    "CloneRequest",
    "ConsentDecision",
    "ConsentGuard",
    "EvidenceTrustStatus",
    "EvidenceVerificationResult",
    "ExternalDatasetEvaluator",
    "ExternalEvalSample",
    "ExternalEvaluationReport",
    "ForensicEvidenceReport",
    "InaudibleInjectionReport",
    "ManifestValidationReport",
    "ManipulationTimelineEvent",
    "ProvenanceCascadeBench",
    "ProvenanceLaunderingLab",
    "ProvenanceStageNode",
    "RevocationRaceReport",
    "RevocationRaceTester",
    "SignedConsentRecord",
    "SilenceHallucinationGuard",
    "SpreadSpectrumWatermarker",
    "TTSOutputSanitizer",
    "TTSSecurityGateway",
    "TrafficSideChannelLab",
    "TrustedSignerRegistry",
    "VoiceEvidenceChain",
    "VoiceEvidencePackager",
    "VoiceForensicAnalyzer",
    "VoiceInvestigationReport",
    "VoiceInvestigator",
    "WatermarkKeyRing",
    "__version__",
    "create_app",
    "create_sim_app",
    "detect_inaudible_injection",
    "export_case_report_html",
    "export_interactive_workbench_html",
    "sign_revocation_ack_receipt",
    "validate_external_manifest",
    "verify_chain_with_public_key",
    "verify_self_signed_integrity_only",
]
