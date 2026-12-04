"""Trusted Forensic Signer Registry & Ed25519 Hash-Linked Evidence Packaging (VF-35/36/39)."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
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
        return "5.5.0"


def _pub_fingerprint(public_key_pem: str) -> str:
    return f"sha256:{hashlib.sha256(public_key_pem.strip().encode('utf-8')).hexdigest()}"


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
    """Durable DuckDB registry of trusted Ed25519 signers, immutable IDs & auditable key rotation (VF-39/41/42)."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._is_memory = self.db_path == ":memory:"
        self._lock = threading.Lock()
        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._mem_conn = duckdb.connect(":memory:") if self._is_memory else None
        self._init_schema()

    @contextmanager
    def _conn(self) -> Iterator[duckdb.DuckDBPyConnection]:
        if self._mem_conn is not None:
            yield self._mem_conn
        else:
            con = duckdb.connect(self.db_path)
            try:
                yield con
            finally:
                con.close()

    def _init_schema(self) -> None:
        with self._lock, self._conn() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS trusted_signers (
                    signer_id VARCHAR NOT NULL,
                    key_id VARCHAR NOT NULL,
                    organization VARCHAR NOT NULL,
                    public_key_pem VARCHAR NOT NULL,
                    public_key_sha256 VARCHAR NOT NULL,
                    valid_from_utc VARCHAR NOT NULL,
                    valid_until_utc VARCHAR NOT NULL,
                    registered_by VARCHAR NOT NULL,
                    registered_at_utc VARCHAR NOT NULL,
                    is_active BOOLEAN NOT NULL DEFAULT TRUE,
                    revoked BOOLEAN NOT NULL DEFAULT FALSE,
                    revoked_at VARCHAR,
                    revoke_reason VARCHAR,
                    revoked_by VARCHAR,
                    PRIMARY KEY (signer_id, key_id)
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS signer_audit_events (
                    event_id VARCHAR PRIMARY KEY,
                    signer_id VARCHAR NOT NULL,
                    key_id VARCHAR NOT NULL,
                    action VARCHAR NOT NULL,
                    actor VARCHAR NOT NULL,
                    reason VARCHAR NOT NULL,
                    public_key_sha256 VARCHAR NOT NULL,
                    timestamp_utc VARCHAR NOT NULL
                )
                """
            )

    def _row_to_signer(self, r: tuple[Any, ...]) -> TrustedSigner:
        return TrustedSigner(
            signer_id=str(r[0]),
            key_id=str(r[1]),
            organization=str(r[2]),
            public_key_pem=str(r[3]),
            public_key_sha256=str(r[4]),
            valid_from_utc=str(r[5]),
            valid_until_utc=str(r[6]),
            registered_by=str(r[7]),
            registered_at_utc=str(r[8]),
            is_active=bool(r[9]),
            revoked=bool(r[10]),
            revoked_at=str(r[11]) if r[11] is not None else None,
            revoke_reason=str(r[12]) if r[12] is not None else None,
            revoked_by=str(r[13]) if r[13] is not None else None,
        )

    def register_signer(
        self,
        signer_id: str,
        organization: str,
        public_key_pem: str,
        valid_from_utc: str | None = None,
        valid_until_utc: str | None = None,
        *,
        registered_by: str = "system",
        key_id: str = "k1",
        exist_ok_same_key: bool = False,
    ) -> TrustedSigner:
        """Register a new immutable signer_id; rejects silent overwrites (use rotate_signer_key instead)."""
        now = datetime.now(UTC)
        now_iso = now.isoformat()
        vf = valid_from_utc or (now - timedelta(minutes=5)).isoformat()
        vu = valid_until_utc or (now + timedelta(days=365)).isoformat()
        fp = _pub_fingerprint(public_key_pem)

        with self._lock, self._conn() as con:
            existing = con.execute(
                """
                SELECT signer_id, key_id, organization, public_key_pem, public_key_sha256,
                       valid_from_utc, valid_until_utc, registered_by, registered_at_utc,
                       is_active, revoked, revoked_at, revoke_reason, revoked_by
                FROM trusted_signers WHERE signer_id = ?
                ORDER BY registered_at_utc DESC LIMIT 1
                """,
                [signer_id],
            ).fetchone()
            if existing is not None:
                ex_signer = self._row_to_signer(existing)
                if exist_ok_same_key and ex_signer.public_key_sha256 == fp and not ex_signer.revoked:
                    return ex_signer
                raise ValueError(
                    f"Signer '{signer_id}' already registered (immutable identity); use rotate_signer_key() to rotate keys."
                )

            con.execute(
                """
                INSERT INTO trusted_signers VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, TRUE, FALSE, NULL, NULL, NULL)
                """,
                [signer_id, key_id, organization, public_key_pem, fp, vf, vu, registered_by, now_iso],
            )
            con.execute(
                "INSERT INTO signer_audit_events VALUES (?, ?, ?, 'register', ?, 'initial_registration', ?, ?)",
                [f"sae-{uuid.uuid4().hex[:10]}", signer_id, key_id, registered_by, fp, now_iso],
            )
        return TrustedSigner(
            signer_id=signer_id,
            key_id=key_id,
            organization=organization,
            public_key_pem=public_key_pem,
            public_key_sha256=fp,
            valid_from_utc=vf,
            valid_until_utc=vu,
            registered_by=registered_by,
            registered_at_utc=now_iso,
        )

    def rotate_signer_key(
        self,
        signer_id: str,
        new_public_key_pem: str,
        *,
        rotated_by: str = "admin",
        reason: str = "scheduled_rotation",
        new_key_id: str | None = None,
        valid_from_utc: str | None = None,
        valid_until_utc: str | None = None,
    ) -> TrustedSigner:
        """Explicit auditable key rotation preserving old non-revoked keys for historical verification (VF-42)."""
        now = datetime.now(UTC)
        now_iso = now.isoformat()
        vf = valid_from_utc or (now - timedelta(minutes=5)).isoformat()
        vu = valid_until_utc or (now + timedelta(days=365)).isoformat()
        fp = _pub_fingerprint(new_public_key_pem)

        with self._lock, self._conn() as con:
            cur = con.execute(
                "SELECT organization, COUNT(*) OVER () AS cnt FROM trusted_signers WHERE signer_id = ? LIMIT 1",
                [signer_id],
            ).fetchone()
            if cur is None:
                raise KeyError(f"Unknown signer_id '{signer_id}'; register signer before rotating key.")
            org = str(cur[0])
            cnt = int(cur[1])
            kid = new_key_id or f"k{cnt + 1}"
            con.execute(
                "UPDATE trusted_signers SET is_active = FALSE WHERE signer_id = ? AND is_active = TRUE",
                [signer_id],
            )
            con.execute(
                "INSERT INTO trusted_signers VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, TRUE, FALSE, NULL, NULL, NULL)",
                [signer_id, kid, org, new_public_key_pem, fp, vf, vu, rotated_by, now_iso],
            )
            con.execute(
                "INSERT INTO signer_audit_events VALUES (?, ?, ?, 'rotate', ?, ?, ?, ?)",
                [f"sae-{uuid.uuid4().hex[:10]}", signer_id, kid, rotated_by, reason, fp, now_iso],
            )
        return TrustedSigner(
            signer_id=signer_id,
            key_id=kid,
            organization=org,
            public_key_pem=new_public_key_pem,
            public_key_sha256=fp,
            valid_from_utc=vf,
            valid_until_utc=vu,
            registered_by=rotated_by,
            registered_at_utc=now_iso,
        )

    def revoke_signer(
        self,
        signer_id: str,
        reason: str = "key_compromised",
        *,
        revoked_by: str = "admin",
        key_id: str | None = None,
    ) -> bool:
        ts = datetime.now(UTC).isoformat()
        with self._lock, self._conn() as con:
            if key_id is not None:
                rows = con.execute(
                    "SELECT key_id, public_key_sha256 FROM trusted_signers WHERE signer_id = ? AND key_id = ?",
                    [signer_id, key_id],
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT key_id, public_key_sha256 FROM trusted_signers WHERE signer_id = ? AND revoked = FALSE",
                    [signer_id],
                ).fetchall()
                if not rows:
                    rows = con.execute(
                        "SELECT key_id, public_key_sha256 FROM trusted_signers WHERE signer_id = ?",
                        [signer_id],
                    ).fetchall()
            if not rows:
                return False
            if key_id is not None:
                con.execute(
                    "UPDATE trusted_signers SET is_active = FALSE, revoked = TRUE, revoked_at = ?, revoke_reason = ?, revoked_by = ? WHERE signer_id = ? AND key_id = ?",
                    [ts, reason, revoked_by, signer_id, key_id],
                )
            else:
                con.execute(
                    "UPDATE trusted_signers SET is_active = FALSE, revoked = TRUE, revoked_at = ?, revoke_reason = ?, revoked_by = ? WHERE signer_id = ?",
                    [ts, reason, revoked_by, signer_id],
                )
            for r_kid, r_fp in rows:
                con.execute(
                    "INSERT INTO signer_audit_events VALUES (?, ?, ?, 'revoke', ?, ?, ?, ?)",
                    [f"sae-{uuid.uuid4().hex[:10]}", signer_id, str(r_kid), revoked_by, reason, str(r_fp), ts],
                )
            return True

    def get_signer(self, signer_id: str) -> TrustedSigner | None:
        with self._lock, self._conn() as con:
            row = con.execute(
                """
                SELECT signer_id, key_id, organization, public_key_pem, public_key_sha256,
                       valid_from_utc, valid_until_utc, registered_by, registered_at_utc,
                       is_active, revoked, revoked_at, revoke_reason, revoked_by
                FROM trusted_signers WHERE signer_id = ?
                ORDER BY is_active DESC, registered_at_utc DESC LIMIT 1
                """,
                [signer_id],
            ).fetchone()
        return self._row_to_signer(row) if row is not None else None

    def get_signer_keys(self, signer_id: str) -> list[TrustedSigner]:
        with self._lock, self._conn() as con:
            rows = con.execute(
                """
                SELECT signer_id, key_id, organization, public_key_pem, public_key_sha256,
                       valid_from_utc, valid_until_utc, registered_by, registered_at_utc,
                       is_active, revoked, revoked_at, revoke_reason, revoked_by
                FROM trusted_signers WHERE signer_id = ?
                ORDER BY registered_at_utc ASC
                """,
                [signer_id],
            ).fetchall()
        return [self._row_to_signer(r) for r in rows]

    def list_audit_events(self, signer_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock, self._conn() as con:
            if signer_id is not None:
                rows = con.execute(
                    "SELECT event_id, signer_id, key_id, action, actor, reason, public_key_sha256, timestamp_utc FROM signer_audit_events WHERE signer_id = ? ORDER BY timestamp_utc ASC",
                    [signer_id],
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT event_id, signer_id, key_id, action, actor, reason, public_key_sha256, timestamp_utc FROM signer_audit_events ORDER BY timestamp_utc ASC"
                ).fetchall()
        return [
            {
                "event_id": str(r[0]),
                "signer_id": str(r[1]),
                "key_id": str(r[2]),
                "action": str(r[3]),
                "actor": str(r[4]),
                "reason": str(r[5]),
                "public_key_sha256": str(r[6]),
                "timestamp_utc": str(r[7]),
            }
            for r in rows
        ]

    def verify_chain(self, chain: VoiceEvidenceChain) -> EvidenceVerificationResult:
        """Verify hash-linked chain strictly against registered key(s), validity window & revocation."""
        keys = self.get_signer_keys(chain.signer_id)
        if not keys:
            intact, _ = _verify_events_and_sig(chain, chain.public_key_pem)
            return EvidenceVerificationResult(
                cryptographically_intact=intact,
                signer_trusted=False,
                valid=False,
                signer_id=chain.signer_id,
                verification_mode="trusted_signer_registry",
                reasons=[f"UNREGISTERED_SIGNER:{chain.signer_id}"],
            )

        chain_fp = _pub_fingerprint(chain.public_key_pem)
        matched = next((k for k in keys if k.public_key_sha256 == chain_fp), keys[-1])
        intact, reasons = _verify_events_and_sig(chain, matched.public_key_pem)
        try:
            signed_dt = datetime.fromisoformat(chain.timestamp_utc)
            vf_dt = datetime.fromisoformat(matched.valid_from_utc)
            vu_dt = datetime.fromisoformat(matched.valid_until_utc)
            in_window = vf_dt <= signed_dt <= vu_dt
        except ValueError:
            in_window = False
        if not in_window:
            reasons.append("SIGNING_TIMESTAMP_OUTSIDE_KEY_VALIDITY_WINDOW")
        if matched.revoked:
            reasons.append(f"SIGNER_REVOKED:{matched.revoke_reason or 'revoked'}")

        trusted = (not matched.revoked) and in_window
        valid = intact and trusted
        return EvidenceVerificationResult(
            cryptographically_intact=intact,
            signer_trusted=trusted,
            valid=valid,
            signer_id=matched.signer_id,
            signer_revoked=matched.revoked,
            key_valid_at_signing_time=in_window,
            verification_mode="trusted_signer_registry",
            reasons=reasons,
        )

    def close(self) -> None:
        with self._lock:
            if self._mem_conn is not None:
                self._mem_conn.close()
                self._mem_conn = None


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
