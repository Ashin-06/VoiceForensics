"""ConsentGuard: Transactional Atomic Quotas, Biometric Binding & Distributed Revocation Propagation."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator

import duckdb
import librosa
import numpy as np

from voiceforensics.models import (
    CloneRequest,
    ConsentDecision,
    ConsentLifecycleDemoReport,
    ConsentScope,
    SignedConsentRecord,
)


def extract_voiceprint(audio: np.ndarray, sr: int = 16000) -> list[float]:
    """Extract compact L2-normalized MFCC+F0 speaker voiceprint for consent binding."""
    y = audio.astype(np.float32, copy=False)
    if len(y) < 512:
        y = np.pad(y, (0, 512 - len(y)))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=16, n_fft=512, hop_length=160)[1:]
    f0 = librosa.yin(y, fmin=65.0, fmax=400.0, sr=sr, frame_length=1024, hop_length=256)
    voiced = f0[(f0 > 70.0) & (f0 < 380.0)]
    f0_mean = float(np.mean(voiced)) / 300.0 if len(voiced) >= 3 else 0.0
    vec = np.concatenate([np.mean(mfcc, axis=1) / 25.0, np.std(mfcc, axis=1) / 25.0, [f0_mean * 2.5]])
    n = float(np.linalg.norm(vec))
    if n > 1e-8:
        vec = vec / n
    return [round(float(x), 6) for x in vec]


def _cosine(a: list[float], b: list[float]) -> float:
    va = np.array(a, dtype=np.float64)
    vb = np.array(b, dtype=np.float64)
    d = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.clip(np.dot(va, vb) / d, -1.0, 1.0)) if d > 1e-8 else 0.0


class ConsentGuard:
    """Enforces signed, scoped, atomic-quota, revocable consent with distributed sync (VF-22/23/31/32)."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        signing_secret: str | None = None,
        voiceprint_threshold: float = 0.88,
        require_biometric: bool = True,
    ) -> None:
        self.db_path = str(db_path)
        self._is_memory = self.db_path == ":memory:"
        self._lock = threading.Lock()
        self._revocation_listeners: list[Callable[[dict[str, str]], None]] = []

        env_sec = os.environ.get("VOICEFORENSICS_CONSENT_SECRET")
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
        self.voiceprint_threshold = voiceprint_threshold
        self.require_biometric = require_biometric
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
                CREATE TABLE IF NOT EXISTS consent_revocations (
                    consent_id VARCHAR PRIMARY KEY,
                    revoked_at VARCHAR NOT NULL,
                    reason VARCHAR NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS consent_usage (
                    consent_id VARCHAR PRIMARY KEY,
                    generations_used INTEGER NOT NULL
                )
                """
            )

    def _sign_record(
        self,
        consent_id: str,
        voice_id: str,
        speaker_name: str,
        emb: list[float],
        scope: ConsentScope,
        issued_at: float,
    ) -> str:
        payload = json.dumps(
            {
                "consent_id": consent_id,
                "voice_id": voice_id,
                "speaker_name": speaker_name,
                "voiceprint_embedding": emb,
                "scope": scope.model_dump(mode="json"),
                "issued_at": issued_at,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hmac.new(self._secret, payload, hashlib.sha256).hexdigest()

    def _sign_revocation(self, consent_id: str, revoked_at: str, reason: str) -> str:
        msg = f"{consent_id}|{revoked_at}|{reason}".encode("utf-8")
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def register_revocation_listener(self, callback: Callable[[dict[str, str]], None]) -> None:
        """Subscribe downstream providers/workers to instant revocation events (VF-23/VF-32)."""
        with self._lock:
            self._revocation_listeners.append(callback)

    def issue_consent(
        self,
        voice_id: str,
        speaker_name: str,
        reference_audio: np.ndarray,
        sr: int = 16000,
        allowed_purposes: list[str] | None = None,
        allowed_platforms: list[str] | None = None,
        commercial_allowed: bool = False,
        max_duration_s: float = 30.0,
        max_generations: int = 100,
        ttl_seconds: float = 3600.0,
    ) -> SignedConsentRecord:
        cid = f"cg-{uuid.uuid4().hex[:8]}"
        now = round(time.time(), 3)
        emb = extract_voiceprint(reference_audio, sr)
        scope = ConsentScope(
            allowed_purposes=allowed_purposes or ["personal_narration"],
            allowed_platforms=allowed_platforms or ["voiceforensics_sdk"],
            commercial_allowed=commercial_allowed,
            max_duration_s=max_duration_s,
            max_generations=max_generations,
            expires_at=round(now + ttl_seconds, 3),
        )
        sig = self._sign_record(cid, voice_id, speaker_name, emb, scope, now)
        return SignedConsentRecord(
            consent_id=cid,
            voice_id=voice_id,
            speaker_name=speaker_name,
            voiceprint_embedding=emb,
            scope=scope,
            issued_at=now,
            signature=sig,
        )

    def revoke_consent(self, consent_id: str, reason: str = "speaker_withdrew_consent") -> dict[str, str]:
        ts = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self._conn() as con:
                con.execute(
                    "INSERT OR REPLACE INTO consent_revocations VALUES (?, ?, ?)",
                    [consent_id, ts, reason],
                )
            event = {
                "consent_id": consent_id,
                "revoked_at": ts,
                "reason": reason,
                "signature": self._sign_revocation(consent_id, ts, reason),
            }
            listeners = list(self._revocation_listeners)
        for cb in listeners:
            cb(dict(event))
        return event

    def is_revoked(self, consent_id: str) -> bool:
        with self._lock, self._conn() as con:
            row = con.execute(
                "SELECT 1 FROM consent_revocations WHERE consent_id = ?",
                [consent_id],
            ).fetchone()
        return row is not None

    def export_revocation_list(self) -> list[dict[str, str]]:
        """Export signed Certificate-Revocation-List-style revocation entries for distributed sync."""
        with self._lock, self._conn() as con:
            rows = con.execute(
                "SELECT consent_id, revoked_at, reason FROM consent_revocations ORDER BY revoked_at DESC"
            ).fetchall()
        return [
            {
                "consent_id": str(cid),
                "revoked_at": str(ts),
                "reason": str(rsn),
                "signature": self._sign_revocation(str(cid), str(ts), str(rsn)),
            }
            for cid, ts, rsn in rows
        ]

    def sync_revocation_list(self, entries: list[dict[str, str]], verify_signatures: bool = True) -> int:
        """Apply CRL revocation entries propagated from another ConsentGuard node."""
        applied = 0
        with self._lock, self._conn() as con:
            for item in entries:
                cid = item["consent_id"]
                ts = item["revoked_at"]
                rsn = item["reason"]
                if verify_signatures:
                    expected = self._sign_revocation(cid, ts, rsn)
                    if not hmac.compare_digest(expected, item.get("signature", "")):
                        continue
                con.execute("INSERT OR REPLACE INTO consent_revocations VALUES (?, ?, ?)", [cid, ts, rsn])
                applied += 1
        return applied

    def _get_usage(self, consent_id: str) -> int:
        with self._lock, self._conn() as con:
            row = con.execute(
                "SELECT generations_used FROM consent_usage WHERE consent_id = ?",
                [consent_id],
            ).fetchone()
            return int(row[0]) if row else 0

    def _reserve_generation_slot(self, consent_id: str, max_generations: int) -> tuple[bool, int]:
        """Atomically check & reserve a single generation quota slot inside DuckDB transaction (VF-22/31)."""
        with self._lock, self._conn() as con:
            con.execute("BEGIN TRANSACTION")
            try:
                row = con.execute(
                    "SELECT generations_used FROM consent_usage WHERE consent_id = ?",
                    [consent_id],
                ).fetchone()
                used = int(row[0]) if row else 0
                if used >= max_generations:
                    con.execute("ROLLBACK")
                    return False, used
                new_used = used + 1
                con.execute(
                    "INSERT OR REPLACE INTO consent_usage VALUES (?, ?)",
                    [consent_id, new_used],
                )
                con.execute("COMMIT")
                return True, new_used
            except Exception:
                try:
                    con.execute("ROLLBACK")
                except Exception:
                    pass
                raise

    def authorize_generation(
        self,
        record: SignedConsentRecord,
        request: CloneRequest,
        candidate_reference_audio: np.ndarray | None = None,
        sr: int = 16000,
    ) -> ConsentDecision:
        violated: list[str] = []

        expected_sig = self._sign_record(
            record.consent_id,
            record.voice_id,
            record.speaker_name,
            record.voiceprint_embedding,
            record.scope,
            record.issued_at,
        )
        if not hmac.compare_digest(expected_sig, record.signature):
            violated.append("INVALID_CONSENT_SIGNATURE")

        if request.consent_id != record.consent_id or request.voice_id != record.voice_id:
            violated.append("VOICE_OR_CONSENT_ID_MISMATCH")

        if time.time() > record.scope.expires_at:
            violated.append("CONSENT_EXPIRED")

        revoked = self.is_revoked(record.consent_id)
        if revoked:
            violated.append("CONSENT_REVOKED")

        if request.purpose not in record.scope.allowed_purposes:
            violated.append(f"PURPOSE_OUT_OF_SCOPE:{request.purpose}")

        if request.platform not in record.scope.allowed_platforms:
            violated.append(f"PLATFORM_NOT_AUTHORIZED:{request.platform}")

        if request.is_commercial and not record.scope.commercial_allowed:
            violated.append("COMMERCIAL_USE_PROHIBITED")

        if request.requested_duration_s > record.scope.max_duration_s:
            violated.append("DURATION_EXCEEDS_CONSENT_LIMIT")

        sim: float | None = None
        if candidate_reference_audio is None:
            if self.require_biometric:
                violated.append("MISSING_BIOMETRIC_REFERENCE")
        else:
            cand_emb = extract_voiceprint(candidate_reference_audio, sr)
            sim = round(_cosine(record.voiceprint_embedding, cand_emb), 4)
            if sim < self.voiceprint_threshold:
                violated.append("BIOMETRIC_VOICEPRINT_MISMATCH")

        if violated:
            used_now = self._get_usage(record.consent_id)
            return ConsentDecision(
                allowed=False,
                reason=f"Blocked generation: {', '.join(violated)}",
                violated_checks=violated,
                voiceprint_similarity=sim,
                generations_used=used_now,
                revoked=revoked,
            )

        # Atomic check-and-reserve quota slot only after all verification checks pass
        slot_ok, used_now = self._reserve_generation_slot(record.consent_id, record.scope.max_generations)
        if not slot_ok:
            violated.append("MAX_GENERATIONS_EXCEEDED")
            return ConsentDecision(
                allowed=False,
                reason="Blocked generation: MAX_GENERATIONS_EXCEEDED",
                violated_checks=violated,
                voiceprint_similarity=sim,
                generations_used=used_now,
                revoked=revoked,
            )

        return ConsentDecision(
            allowed=True,
            reason=f"Authorized generation for '{record.speaker_name}' under scope '{request.purpose}'.",
            violated_checks=[],
            voiceprint_similarity=sim,
            generations_used=used_now,
            revoked=False,
        )

    def run_lifecycle_demo(self) -> ConsentLifecycleDemoReport:
        from scipy import signal

        from voiceforensics.audio_io import generate_natural_like_speech

        sr = 16000
        speaker_ref = generate_natural_like_speech(2.5, sr=sr, seed=10)
        stranger_raw = generate_natural_like_speech(2.5, sr=sr, seed=99) * 0.5
        b, a = signal.butter(3, [550.0, 2900.0], btype="bandpass", fs=sr)
        stranger_ref = signal.lfilter(b, a, stranger_raw).astype(np.float32)

        rec = self.issue_consent(
            voice_id="voice-alice-01",
            speaker_name="Alice (Consented)",
            reference_audio=speaker_ref,
            sr=sr,
            allowed_purposes=["personal_narration"],
            commercial_allowed=False,
            max_duration_s=20.0,
        )

        checks: list[dict[str, object]] = []
        c1 = self.authorize_generation(
            rec,
            CloneRequest(
                consent_id=rec.consent_id,
                voice_id=rec.voice_id,
                purpose="personal_narration",
                requested_duration_s=8.0,
                text_to_speak="Welcome to my personal audiobook.",
            ),
            candidate_reference_audio=speaker_ref,
            sr=sr,
        )
        checks.append({"step": "1_authorized_personal_narration", **c1.model_dump(mode="json")})

        c2 = self.authorize_generation(
            rec,
            CloneRequest(
                consent_id=rec.consent_id,
                voice_id=rec.voice_id,
                purpose="commercial_ad",
                is_commercial=True,
                requested_duration_s=8.0,
                text_to_speak="Buy this token today!",
            ),
            candidate_reference_audio=speaker_ref,
            sr=sr,
        )
        checks.append({"step": "2_cross_purpose_commercial_escalation", **c2.model_dump(mode="json")})

        c3 = self.authorize_generation(
            rec,
            CloneRequest(
                consent_id=rec.consent_id,
                voice_id=rec.voice_id,
                purpose="personal_narration",
                requested_duration_s=8.0,
                text_to_speak="Clone someone else from a podcast.",
            ),
            candidate_reference_audio=stranger_ref,
            sr=sr,
        )
        checks.append({"step": "3_unconsented_third_party_voiceprint", **c3.model_dump(mode="json")})

        self.revoke_consent(rec.consent_id, reason="user_clicked_revoke")
        c4 = self.authorize_generation(
            rec,
            CloneRequest(
                consent_id=rec.consent_id,
                voice_id=rec.voice_id,
                purpose="personal_narration",
                requested_duration_s=8.0,
                text_to_speak="Attempt synthesis after revocation.",
            ),
            candidate_reference_audio=speaker_ref,
            sr=sr,
        )
        checks.append({"step": "4_post_revocation_request", **c4.model_dump(mode="json")})

        return ConsentLifecycleDemoReport(
            consent_id=rec.consent_id,
            voice_id=rec.voice_id,
            checks=checks,
        )

    def close(self) -> None:
        with self._lock:
            if self._mem_conn is not None:
                self._mem_conn.close()
                self._mem_conn = None
