"""Asymmetric Ed25519, Hash-Linked Voice Evidence Chain-of-Custody Packager (vse-1.0)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import uuid
from datetime import UTC, datetime

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from voiceforensics.models import (
    CustodyEvent,
    ForensicEvidenceReport,
    VoiceEvidenceChain,
)

CUSTODY_GENESIS_HASH = "0" * 64


def _resolve_tool_version() -> str:
    try:
        return importlib.metadata.version("voiceforensics")
    except importlib.metadata.PackageNotFoundError:
        return "4.0.0"


def _compute_event_hash(
    seq: int, event_type: str, timestamp_utc: str, details: dict[str, object], prev_hash: str
) -> str:
    canonical = json.dumps(
        {
            "seq": seq,
            "event_type": event_type,
            "timestamp_utc": timestamp_utc,
            "details": details,
            "prev_event_hash": prev_hash,
        },
        sort_keys=True,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _canonical_chain_body(chain: VoiceEvidenceChain | dict[str, object]) -> bytes:
    if isinstance(chain, VoiceEvidenceChain):
        data = chain.model_dump(mode="json")
    else:
        data = dict(chain)
    body = {
        "schema_version": data["schema_version"],
        "evidence_id": data["evidence_id"],
        "original_file_sha256": data["original_file_sha256"],
        "decoded_pcm_sha256": data["decoded_pcm_sha256"],
        "recording_sha256": data["recording_sha256"],
        "sample_rate": data["sample_rate"],
        "duration_s": data["duration_s"],
        "timestamp_utc": data["timestamp_utc"],
        "tool_versions": data["tool_versions"],
        "transformations_detected": data["transformations_detected"],
        "findings_summary": data["findings_summary"],
        "uncertainty_note": data["uncertainty_note"],
        "events": data["events"],
        "chain_tip_hash": data["chain_tip_hash"],
        "signature_algorithm": data["signature_algorithm"],
        "public_key_pem": data["public_key_pem"],
    }
    return json.dumps(body, sort_keys=True, default=str).encode("utf-8")


def verify_chain_with_public_key(
    chain: VoiceEvidenceChain,
    expected_public_key_pem: str | None = None,
) -> bool:
    """Verify hash-linked custody events AND Ed25519 signature using ONLY a public key."""
    if not chain.events:
        return False
    prev = CUSTODY_GENESIS_HASH
    for idx, ev in enumerate(chain.events, start=1):
        if ev.seq != idx or ev.prev_event_hash != prev:
            return False
        recomputed = _compute_event_hash(ev.seq, ev.event_type, ev.timestamp_utc, ev.details, ev.prev_event_hash)
        if recomputed != ev.event_hash:
            return False
        prev = ev.event_hash
    if prev != chain.chain_tip_hash:
        return False

    pem = expected_public_key_pem or chain.public_key_pem
    try:
        pub = serialization.load_pem_public_key(pem.encode("utf-8"))
        if not isinstance(pub, Ed25519PublicKey):
            return False
        sig_bytes = bytes.fromhex(chain.signature)
        pub.verify(sig_bytes, _canonical_chain_body(chain))
        return True
    except (ValueError, TypeError, InvalidSignature):
        return False


class VoiceEvidencePackager:
    """Packages original file bytes, decoded PCM digest, custody events & Ed25519 signature."""

    def __init__(self, private_key_pem: str | None = None) -> None:
        env_pem = os.environ.get("VOICEFORENSICS_EVIDENCE_PRIVATE_KEY_PEM")
        if private_key_pem is not None:
            loaded = serialization.load_pem_private_key(private_key_pem.encode("utf-8"), password=None)
            if not isinstance(loaded, Ed25519PrivateKey):
                raise ValueError("VOICEFORENSICS evidence key must be Ed25519 private key PEM.")
            self._priv = loaded
            self.key_source = "explicit"
        elif env_pem:
            loaded = serialization.load_pem_private_key(env_pem.replace("\\n", "\n").encode("utf-8"), password=None)
            if not isinstance(loaded, Ed25519PrivateKey):
                raise ValueError("VOICEFORENSICS_EVIDENCE_PRIVATE_KEY_PEM must be an Ed25519 private key.")
            self._priv = loaded
            self.key_source = "env"
        else:
            self._priv = Ed25519PrivateKey.generate()
            self.key_source = "ephemeral_random"

        self.public_key_pem = (
            self._priv.public_key()
            .public_bytes(encoding=serialization.Encoding.PEM, format=serialization.PublicFormat.SubjectPublicKeyInfo)
            .decode("utf-8")
        )

    def package_forensic_report(
        self,
        audio: np.ndarray,
        sr: int,
        report: ForensicEvidenceReport,
        *,
        original_bytes: bytes | None = None,
    ) -> VoiceEvidenceChain:
        pcm_bytes = audio.astype(np.float32, copy=False).tobytes()
        decoded_hash = f"sha256:{hashlib.sha256(pcm_bytes).hexdigest()}"
        orig_hash = (
            f"sha256:{hashlib.sha256(original_bytes).hexdigest()}"
            if original_bytes is not None
            else decoded_hash
        )
        eid = f"ev-{uuid.uuid4().hex[:10]}"
        ts = datetime.now(UTC).isoformat()
        tool_versions = {"voiceforensics": _resolve_tool_version(), "evidence_schema": "vse-1.0"}
        findings_summary = {
            "origin_classification": report.origin_classification,
            "synthetic_probability": report.synthetic_probability,
            "confidence_level": report.confidence_level,
            "open_set_novelty_score": report.open_set_novelty_score,
            "calibration_domain": report.calibration.evaluation_domain,
            "calibration_brier": report.calibration.brier_score,
        }
        exp_note = (
            " WARNING: Calibrated only on synthetic acoustic priors; not validated on external ASVspoof/in-the-wild corpora — do not treat as standalone forensic proof."
            if report.calibration.evaluation_domain == "synthetic_acoustic_priors"
            else ""
        )
        uncertainty_note = (
            f"Domain='{report.calibration.evaluation_domain}' "
            f"(split='{report.calibration.split_strategy}', Brier={report.calibration.brier_score}, "
            f"ECE={report.calibration.expected_calibration_error}); confidence='{report.confidence_level}'.{exp_note}"
        )

        # Build 3-step hash-linked custody chain
        event_specs: list[tuple[str, dict[str, object]]] = [
            ("audio_ingested", {"original_file_sha256": orig_hash, "decoded_pcm_sha256": decoded_hash, "sample_rate": int(sr)}),
            ("forensic_analyzed", {"origin_classification": report.origin_classification, "transformations": list(report.transformation_signals.indicators)}),
            ("report_sealed", {"schema_version": "vse-1.0", "signature_algorithm": "Ed25519"}),
        ]
        events: list[CustodyEvent] = []
        prev = CUSTODY_GENESIS_HASH
        for seq, (etype, details) in enumerate(event_specs, start=1):
            ev_ts = datetime.now(UTC).isoformat()
            ehash = _compute_event_hash(seq, etype, ev_ts, details, prev)
            events.append(
                CustodyEvent(
                    seq=seq,
                    event_type=etype,
                    timestamp_utc=ev_ts,
                    details=details,
                    prev_event_hash=prev,
                    event_hash=ehash,
                )
            )
            prev = ehash

        draft: dict[str, object] = {
            "schema_version": "vse-1.0",
            "evidence_id": eid,
            "original_file_sha256": orig_hash,
            "decoded_pcm_sha256": decoded_hash,
            "recording_sha256": orig_hash,
            "sample_rate": int(sr),
            "duration_s": float(report.duration_s),
            "timestamp_utc": ts,
            "tool_versions": tool_versions,
            "transformations_detected": list(report.transformation_signals.indicators),
            "findings_summary": findings_summary,
            "uncertainty_note": uncertainty_note,
            "events": [e.model_dump(mode="json") for e in events],
            "chain_tip_hash": prev,
            "signature_algorithm": "Ed25519",
            "public_key_pem": self.public_key_pem,
        }
        sig = self._priv.sign(_canonical_chain_body(draft)).hex()
        return VoiceEvidenceChain(**draft, signature=sig)  # type: ignore[arg-type]

    def verify_chain(self, chain: VoiceEvidenceChain) -> bool:
        return verify_chain_with_public_key(chain, expected_public_key_pem=self.public_key_pem)
