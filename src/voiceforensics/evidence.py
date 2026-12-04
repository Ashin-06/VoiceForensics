"""Trusted Forensic Signer Registry & Ed25519 Hash-Linked Evidence Packaging (VF-35/36/39)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import threading
import uuid
from datetime import UTC, datetime, timedelta

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from voiceforensics.models import (
    CustodyEvent,
    EvidenceVerificationResult,
    ForensicEvidenceReport,
    TrustedSigner,
    VoiceEvidenceChain,
)

CUSTODY_GENESIS_HASH = "0" * 64


def _resolve_tool_version() -> str:
    try:
        return importlib.metadata.version("voiceforensics")
    except importlib.metadata.PackageNotFoundError:
        return "5.0.0"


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
    data = chain.model_dump(mode="json") if isinstance(chain, VoiceEvidenceChain) else dict(chain)
    body = {
        "schema_version": data["schema_version"],
        "evidence_id": data["evidence_id"],
        "signer_id": data.get("signer_id", "voiceforensics-local-signer"),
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


def _verify_events_and_sig(chain: VoiceEvidenceChain, public_key_pem: str) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not chain.events:
        return False, ["EMPTY_CUSTODY_EVENTS"]
    prev = CUSTODY_GENESIS_HASH
    for idx, ev in enumerate(chain.events, start=1):
        if ev.seq != idx or ev.prev_event_hash != prev:
            return False, [f"BROKEN_EVENT_LINK_AT_SEQ_{idx}"]
        if _compute_event_hash(ev.seq, ev.event_type, ev.timestamp_utc, ev.details, ev.prev_event_hash) != ev.event_hash:
            return False, [f"EVENT_HASH_MISMATCH_AT_SEQ_{idx}"]
        prev = ev.event_hash
    if prev != chain.chain_tip_hash:
        return False, ["CHAIN_TIP_HASH_MISMATCH"]

    try:
        pub = serialization.load_pem_public_key(public_key_pem.encode("utf-8"))
        if not isinstance(pub, Ed25519PublicKey):
            return False, ["UNSUPPORTED_PUBLIC_KEY_TYPE"]
        pub.verify(bytes.fromhex(chain.signature), _canonical_chain_body(chain))
        return True, reasons
    except (ValueError, TypeError, InvalidSignature):
        return False, ["ED25519_SIGNATURE_INVALID"]


def verify_chain_with_public_key(chain: VoiceEvidenceChain, expected_public_key_pem: str) -> bool:
    """Verify custody chain strictly against a caller-supplied external public key (VF-36: never trusts embedded key)."""
    if not expected_public_key_pem or not expected_public_key_pem.strip():
        raise ValueError("expected_public_key_pem is mandatory; use verify_self_signed_integrity_only for untrusted inspection.")
    ok, _ = _verify_events_and_sig(chain, expected_public_key_pem)
    return ok


def verify_self_signed_integrity_only(chain: VoiceEvidenceChain) -> EvidenceVerificationResult:
    """Explicitly untrusted integrity check against embedded key — ALWAYS returns signer_trusted=False, valid=False."""
    intact, reasons = _verify_events_and_sig(chain, chain.public_key_pem)
    reasons.append("UNTRUSTED_SELF_SIGNED: no external trust anchor or signer registry verified.")
    return EvidenceVerificationResult(
        cryptographically_intact=intact,
        signer_trusted=False,
        valid=False,
        signer_id=chain.signer_id,
        signer_revoked=False,
        key_valid_at_signing_time=False,
        verification_mode="untrusted_self_signed_integrity_only",
        reasons=reasons,
    )


class TrustedSignerRegistry:
    """Authoritative registry of trusted Ed25519 forensic signers, key validity windows & revocations (VF-39)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._signers: dict[str, TrustedSigner] = {}

    def register_signer(
        self,
        signer_id: str,
        organization: str,
        public_key_pem: str,
        valid_from_utc: str | None = None,
        valid_until_utc: str | None = None,
    ) -> TrustedSigner:
        now = datetime.now(UTC)
        vf = valid_from_utc or (now - timedelta(minutes=5)).isoformat()
        vu = valid_until_utc or (now + timedelta(days=365)).isoformat()
        signer = TrustedSigner(
            signer_id=signer_id,
            organization=organization,
            public_key_pem=public_key_pem,
            valid_from_utc=vf,
            valid_until_utc=vu,
        )
        with self._lock:
            self._signers[signer_id] = signer
        return signer

    def revoke_signer(self, signer_id: str, reason: str = "key_compromised") -> bool:
        ts = datetime.now(UTC).isoformat()
        with self._lock:
            s = self._signers.get(signer_id)
            if s is None:
                return False
            self._signers[signer_id] = s.model_copy(
                update={"revoked": True, "revoked_at": ts, "revoke_reason": reason}
            )
            return True

    def get_signer(self, signer_id: str) -> TrustedSigner | None:
        with self._lock:
            return self._signers.get(signer_id)

    def verify_chain(self, chain: VoiceEvidenceChain) -> EvidenceVerificationResult:
        """Verify hash-linked chain strictly against a registered, non-revoked, in-window signer."""
        signer = self.get_signer(chain.signer_id)
        if signer is None:
            intact, _ = _verify_events_and_sig(chain, chain.public_key_pem)
            return EvidenceVerificationResult(
                cryptographically_intact=intact,
                signer_trusted=False,
                valid=False,
                signer_id=chain.signer_id,
                verification_mode="trusted_signer_registry",
                reasons=[f"UNREGISTERED_SIGNER:{chain.signer_id}"],
            )

        intact, reasons = _verify_events_and_sig(chain, signer.public_key_pem)
        try:
            signed_dt = datetime.fromisoformat(chain.timestamp_utc)
            vf_dt = datetime.fromisoformat(signer.valid_from_utc)
            vu_dt = datetime.fromisoformat(signer.valid_until_utc)
            in_window = vf_dt <= signed_dt <= vu_dt
        except ValueError:
            in_window = False
        if not in_window:
            reasons.append("SIGNING_TIMESTAMP_OUTSIDE_KEY_VALIDITY_WINDOW")
        if signer.revoked:
            reasons.append(f"SIGNER_REVOKED:{signer.revoke_reason or 'revoked'}")

        trusted = (not signer.revoked) and in_window
        valid = intact and trusted
        return EvidenceVerificationResult(
            cryptographically_intact=intact,
            signer_trusted=trusted,
            valid=valid,
            signer_id=signer.signer_id,
            signer_revoked=signer.revoked,
            key_valid_at_signing_time=in_window,
            verification_mode="trusted_signer_registry",
            reasons=reasons,
        )


class VoiceEvidencePackager:
    """Packages original file bytes, decoded PCM digest, custody events & Ed25519 signature."""

    def __init__(
        self,
        private_key_pem: str | None = None,
        signer_id: str = "voiceforensics-local-signer",
    ) -> None:
        self.signer_id = signer_id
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
        orig_hash = f"sha256:{hashlib.sha256(original_bytes).hexdigest()}" if original_bytes is not None else decoded_hash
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

        event_specs: list[tuple[str, dict[str, object]]] = [
            ("audio_ingested", {"original_file_sha256": orig_hash, "decoded_pcm_sha256": decoded_hash, "sample_rate": int(sr)}),
            ("forensic_analyzed", {"origin_classification": report.origin_classification, "transformations": list(report.transformation_signals.indicators)}),
            ("report_sealed", {"schema_version": "vse-1.0", "signature_algorithm": "Ed25519", "signer_id": self.signer_id}),
        ]
        events: list[CustodyEvent] = []
        prev = CUSTODY_GENESIS_HASH
        for seq, (etype, details) in enumerate(event_specs, start=1):
            ev_ts = datetime.now(UTC).isoformat()
            ehash = _compute_event_hash(seq, etype, ev_ts, details, prev)
            events.append(
                CustodyEvent(
                    seq=seq, event_type=etype, timestamp_utc=ev_ts,
                    details=details, prev_event_hash=prev, event_hash=ehash,
                )
            )
            prev = ehash

        draft: dict[str, object] = {
            "schema_version": "vse-1.0",
            "evidence_id": eid,
            "signer_id": self.signer_id,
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
