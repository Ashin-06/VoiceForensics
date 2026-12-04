"""Tamper-evident Voice Evidence Chain-of-Custody Packager (vse-1.0, VF-35)."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import uuid
from datetime import datetime, timezone

import numpy as np

from voiceforensics.models import ForensicEvidenceReport, VoiceEvidenceChain


class VoiceEvidencePackager:
    """Signs SHA-256 recording digests, detector versions, transforms, and uncertainty into vse-1.0 chains."""

    def __init__(self, signing_secret: str | None = None) -> None:
        env_sec = os.environ.get("VOICEFORENSICS_EVIDENCE_SECRET")
        if signing_secret is not None:
            resolved = signing_secret
            self.secret_source = "explicit"
        elif env_sec:
            resolved = env_sec
            self.secret_source = "env"
        else:
            resolved = secrets.token_hex(32)
            self.secret_source = "ephemeral_random"
        self._secret = resolved.encode("utf-8")

    def _sign_body(self, body: dict[str, object]) -> str:
        canonical = json.dumps(body, sort_keys=True, default=str).encode("utf-8")
        return hmac.new(self._secret, canonical, hashlib.sha256).hexdigest()

    def package_forensic_report(
        self,
        audio: np.ndarray,
        sr: int,
        report: ForensicEvidenceReport,
    ) -> VoiceEvidenceChain:
        rec_hash = hashlib.sha256(audio.astype(np.float32, copy=False).tobytes()).hexdigest()
        eid = f"ev-{uuid.uuid4().hex[:10]}"
        ts = datetime.now(timezone.utc).isoformat()
        tool_versions = {"voiceforensics": "3.0.0", "evidence_schema": "vse-1.0"}
        findings_summary = {
            "origin_classification": report.origin_classification,
            "synthetic_probability": report.synthetic_probability,
            "confidence_level": report.confidence_level,
            "open_set_novelty_score": report.open_set_novelty_score,
            "calibration_domain": report.calibration.evaluation_domain,
            "calibration_brier": report.calibration.brier_score,
        }
        uncertainty_note = (
            f"Calibrated on domain='{report.calibration.evaluation_domain}' "
            f"(split='{report.calibration.split_strategy}', Brier={report.calibration.brier_score}, "
            f"ECE={report.calibration.expected_calibration_error}); confidence='{report.confidence_level}'."
        )
        body: dict[str, object] = {
            "schema_version": "vse-1.0",
            "evidence_id": eid,
            "recording_sha256": f"sha256:{rec_hash}",
            "sample_rate": int(sr),
            "duration_s": float(report.duration_s),
            "timestamp_utc": ts,
            "tool_versions": tool_versions,
            "transformations_detected": list(report.transformation_signals.indicators),
            "findings_summary": findings_summary,
            "uncertainty_note": uncertainty_note,
        }
        sig = self._sign_body(body)
        return VoiceEvidenceChain(
            schema_version="vse-1.0",
            evidence_id=eid,
            recording_sha256=f"sha256:{rec_hash}",
            sample_rate=int(sr),
            duration_s=float(report.duration_s),
            timestamp_utc=ts,
            tool_versions=tool_versions,
            transformations_detected=list(report.transformation_signals.indicators),
            findings_summary=findings_summary,
            uncertainty_note=uncertainty_note,
            signature=sig,
        )

    def verify_chain(self, chain: VoiceEvidenceChain) -> bool:
        body: dict[str, object] = {
            "schema_version": chain.schema_version,
            "evidence_id": chain.evidence_id,
            "recording_sha256": chain.recording_sha256,
            "sample_rate": chain.sample_rate,
            "duration_s": chain.duration_s,
            "timestamp_utc": chain.timestamp_utc,
            "tool_versions": chain.tool_versions,
            "transformations_detected": chain.transformations_detected,
            "findings_summary": chain.findings_summary,
            "uncertainty_note": chain.uncertainty_note,
        }
        expected = self._sign_body(body)
        return hmac.compare_digest(expected, chain.signature)
