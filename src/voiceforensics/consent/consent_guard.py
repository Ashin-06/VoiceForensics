"""ConsentGuard v5.0: Server-Transcribed Audio Challenges, AES-256-GCM Biometrics & Append-Only Revocation."""

from __future__ import annotations

import difflib
import hashlib
import hmac
import json
import logging
import math
import os
import re
import secrets
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import librosa
import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from voiceforensics._ct import ct_eq
from voiceforensics.models import (
    CloneRequest,
    ConsentChallenge,
    ConsentDecision,
    ConsentLifecycleDemoReport,
    ConsentScope,
    SignedConsentRecord,
)

ALLOWED_CONSENT_PURPOSES = frozenset(
    {"personal_narration", "accessibility", "dubbing", "customer_support", "educational"}
)
MAX_CONSENT_DURATION_S = 120.0
MAX_CONSENT_GENERATIONS = 1000
MAX_CONSENT_TTL_S = 86400.0 * 30
_CHALLENGE_WORDS = (
    "amber", "cedar", "delta", "harbor", "indigo", "kestrel",
    "lantern", "meadow", "quartz", "saffron", "timber", "zenith",
)


def extract_voiceprint(audio: np.ndarray, sr: int = 16000) -> list[float]:
    """Extract compact L2-normalized MFCC+F0 speaker voiceprint for encrypted server matching."""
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


def _hash_voiceprint(emb: list[float]) -> str:
    canonical = json.dumps(emb, separators=(",", ":")).encode("utf-8")
    return f"sha256:{hashlib.sha256(canonical).hexdigest()}"


def _cosine(a: list[float], b: list[float]) -> float:
    va = np.array(a, dtype=np.float64)
    vb = np.array(b, dtype=np.float64)
    d = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.clip(np.dot(va, vb) / d, -1.0, 1.0)) if d > 1e-8 else 0.0


def _norm_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _phrase_matches(transcribed: str, expected: str) -> bool:
    """Challenge tokens (after "code") must appear verbatim, contiguous and in order; the boilerplate
    before them tolerates small ASR slips but must still be in order (VF-07)."""
    t_toks = _norm_tokens(transcribed)
    e_toks = _norm_tokens(expected)
    if not e_toks or not t_toks:
        return False
    if t_toks == e_toks:
        return True
    cut = e_toks.index("code") + 1 if "code" in e_toks else 0
    critical = e_toks[cut:] or e_toks
    # ponytail: exact token match; add explicit ASR digit/word substitutions here if real ASR needs them.
    starts = [i for i in range(len(t_toks) - len(critical) + 1) if t_toks[i : i + len(critical)] == critical]
    if not starts:
        return False
    prefix = e_toks[:cut]
    if not prefix:
        return True
    blocks = difflib.SequenceMatcher(a=prefix, b=t_toks[: starts[-1]], autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks) / len(prefix) >= 0.8  # one ASR slip in the 6-word boilerplate



def _assurance_rank(level: str | None) -> int:
    """'L2_external_id_with_challenge' -> 2; unknown -> -1."""
    m = re.match(r"L(\d+)", level or "")
    return int(m.group(1)) if m else -1


def sign_revocation_ack_receipt(
    *,
    consent_id: str,
    revocation_event_id: str,
    consumer_id: str,
    provider: str,
    application: str,
    consumer_secret: str,
    timestamp_utc: str | None = None,
) -> dict[str, str]:
    """Sign a consumer-bound, revocation-event-bound HMAC-SHA256 acknowledgment receipt (VF-51/52)."""
    ts = timestamp_utc or datetime.now(UTC).isoformat()
    payload = f"{consent_id}|{revocation_event_id}|{consumer_id}|{provider}|{application}|{ts}".encode()
    sig = hmac.new(consumer_secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    return {"timestamp_utc": ts, "receipt_signature": sig}


class ConsentGuard:
    """Enforces server-transcribed audio consent, AES-256-GCM biometric storage, deletion & voice quotas."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        signing_secret: str | None = None,
        biometric_key: str | None = None,
        voiceprint_threshold: float = 0.88,
        require_biometric: bool = True,
        allowed_purposes_policy: frozenset[str] | set[str] | None = None,
        min_assurance_commercial: str | None = None,
        min_assurance_by_purpose: dict[str, str] | None = None,
    ) -> None:
        """``min_assurance_*`` set the lowest identity assurance (L0 < L1 < L2) a consent needs for a request,
        e.g. ``min_assurance_commercial="L2"`` for commercial cloning; ``None`` keeps the previous behaviour."""
        self.min_assurance_commercial = min_assurance_commercial
        self.min_assurance_by_purpose = dict(min_assurance_by_purpose or {})
        self.db_path = str(db_path)
        self._is_memory = self.db_path == ":memory:"
        self._lock = threading.Lock()
        self._revocation_listeners: list[Callable[[dict[str, str]], None]] = []
        self.allowed_purposes_policy = frozenset(allowed_purposes_policy or ALLOWED_CONSENT_PURPOSES)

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

        env_bio = os.environ.get("VOICEFORENSICS_BIOMETRIC_KEY")
        bio_material = (biometric_key or env_bio or resolved).encode("utf-8")
        self._bio_key = hashlib.sha256(b"voiceforensics-aesgcm-v5:" + bio_material).digest()
        self._aesgcm = AESGCM(self._bio_key)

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
                    revocation_event_id VARCHAR NOT NULL DEFAULT '',
                    revoked_at VARCHAR NOT NULL,
                    reason VARCHAR NOT NULL,
                    revoked_by VARCHAR NOT NULL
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
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS voice_quota_usage (
                    voice_id VARCHAR PRIMARY KEY,
                    generations_used INTEGER NOT NULL,
                    max_generations INTEGER NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS consent_voiceprints (
                    consent_id VARCHAR PRIMARY KEY,
                    voice_id VARCHAR NOT NULL,
                    owner_id VARCHAR NOT NULL,
                    encrypted_embedding VARCHAR NOT NULL,
                    voiceprint_sha256 VARCHAR NOT NULL,
                    expires_at DOUBLE NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS consent_challenges (
                    challenge_id VARCHAR PRIMARY KEY,
                    voice_id VARCHAR NOT NULL,
                    owner_id VARCHAR NOT NULL,
                    spoken_phrase VARCHAR NOT NULL,
                    expires_at DOUBLE NOT NULL,
                    consumed BOOLEAN NOT NULL DEFAULT FALSE
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS consent_events (
                    event_id VARCHAR PRIMARY KEY,
                    consent_id VARCHAR NOT NULL,
                    event_type VARCHAR NOT NULL,
                    actor VARCHAR NOT NULL,
                    details_json VARCHAR NOT NULL,
                    timestamp_utc VARCHAR NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS consent_consumers (
                    consent_id VARCHAR NOT NULL,
                    consumer_id VARCHAR NOT NULL,
                    provider VARCHAR NOT NULL,
                    application VARCHAR NOT NULL,
                    last_used_at VARCHAR NOT NULL,
                    revocation_dispatched_at VARCHAR,
                    revocation_ack_at VARCHAR,
                    revocation_ack_id VARCHAR,
                    PRIMARY KEY (consent_id, consumer_id)
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS consumer_credentials (
                    consumer_id VARCHAR PRIMARY KEY,
                    provider VARCHAR NOT NULL,
                    application VARCHAR NOT NULL,
                    encrypted_secret VARCHAR NOT NULL,
                    secret_sha256 VARCHAR NOT NULL,
                    registered_at VARCHAR NOT NULL,
                    active BOOLEAN NOT NULL DEFAULT TRUE
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS revocation_outbox (
                    outbox_id VARCHAR PRIMARY KEY,
                    consent_id VARCHAR NOT NULL,
                    revocation_event_id VARCHAR NOT NULL,
                    consumer_id VARCHAR NOT NULL,
                    status VARCHAR NOT NULL,
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    next_retry_at DOUBLE NOT NULL,
                    last_attempt_at VARCHAR,
                    last_error VARCHAR,
                    created_at VARCHAR NOT NULL,
                    UNIQUE (consent_id, revocation_event_id, consumer_id)
                )
                """
            )
            con.execute("ALTER TABLE revocation_outbox ADD COLUMN IF NOT EXISTS lease_owner VARCHAR")
            con.execute("ALTER TABLE revocation_outbox ADD COLUMN IF NOT EXISTS lease_until DOUBLE")
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS revocation_acknowledgments (
                    ack_id VARCHAR PRIMARY KEY,
                    consent_id VARCHAR NOT NULL,
                    revocation_event_id VARCHAR NOT NULL,
                    consumer_id VARCHAR NOT NULL,
                    provider VARCHAR NOT NULL,
                    application VARCHAR NOT NULL,
                    receipt_signature VARCHAR NOT NULL,
                    acknowledged_at VARCHAR NOT NULL,
                    UNIQUE (consent_id, revocation_event_id, consumer_id)
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS biometric_erasure_log (
                    erasure_id VARCHAR PRIMARY KEY,
                    consent_id VARCHAR NOT NULL,
                    erasure_type VARCHAR NOT NULL,
                    erased_data_classes_json VARCHAR NOT NULL,
                    actor VARCHAR NOT NULL,
                    timestamp_utc VARCHAR NOT NULL,
                    notes VARCHAR NOT NULL
                )
                """
            )

    def _log_event(
        self, con: duckdb.DuckDBPyConnection, consent_id: str, event_type: str, actor: str, details: dict[str, object]
    ) -> None:
        con.execute(
            "INSERT INTO consent_events VALUES (?, ?, ?, ?, ?, ?)",
            [
                f"ce-{uuid.uuid4().hex[:10]}",
                consent_id,
                event_type,
                actor,
                json.dumps(details, sort_keys=True, default=str),
                datetime.now(UTC).isoformat(),
            ],
        )

    def _encrypt_embedding(self, consent_id: str, emb: list[float]) -> str:
        nonce = os.urandom(12)
        pt = json.dumps(emb, separators=(",", ":")).encode("utf-8")
        ct = self._aesgcm.encrypt(nonce, pt, consent_id.encode("utf-8"))
        return f"{nonce.hex()}:{ct.hex()}"

    def _decrypt_embedding(self, consent_id: str, blob: str) -> list[float]:
        nonce_hex, ct_hex = blob.split(":", 1)
        pt = self._aesgcm.decrypt(bytes.fromhex(nonce_hex), bytes.fromhex(ct_hex), consent_id.encode("utf-8"))
        return [float(x) for x in json.loads(pt.decode("utf-8"))]

    def _sign_record(
        self,
        consent_id: str,
        voice_id: str,
        owner_id: str,
        speaker_name: str,
        voiceprint_sha256: str,
        challenge_audio_sha256: str | None,
        scope: ConsentScope,
        issued_at: float,
        anti_spoof_checked: bool = False,
        anti_spoof_synthetic_probability: float | None = None,
        identity_assurance_level: str = "L0_enrollment_only",
        independent_identity_ref: str | None = None,
    ) -> str:
        payload = json.dumps(
            {
                "consent_id": consent_id,
                "voice_id": voice_id,
                "owner_id": owner_id,
                "speaker_name": speaker_name,
                "voiceprint_sha256": voiceprint_sha256,
                "challenge_audio_sha256": challenge_audio_sha256,
                "anti_spoof_checked": anti_spoof_checked,
                "anti_spoof_synthetic_probability": anti_spoof_synthetic_probability,
                "identity_assurance_level": identity_assurance_level,
                "independent_identity_ref": independent_identity_ref,
                "scope": scope.model_dump(mode="json"),
                "issued_at": issued_at,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hmac.new(self._secret, payload, hashlib.sha256).hexdigest()

    def _sign_revocation(self, consent_id: str, revoked_at: str, reason: str, revoked_by: str) -> str:
        msg = f"{consent_id}|{revoked_at}|{reason}|{revoked_by}".encode()
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def register_revocation_listener(self, callback: Callable[[dict[str, str]], None]) -> None:
        with self._lock:
            self._revocation_listeners.append(callback)

    def issue_consent_challenge(
        self,
        voice_id: str,
        owner_id: str,
        ttl_seconds: float = 120.0,
    ) -> ConsentChallenge:
        cid = f"cch-{uuid.uuid4().hex[:10]}"
        words = [secrets.choice(_CHALLENGE_WORDS) for _ in range(4)]
        pin = "".join(str(secrets.randbelow(9) + 1) for _ in range(3))
        phrase = f"I authorize voice cloning under code {' '.join(words)} {pin}"
        exp = round(time.time() + min(max(ttl_seconds, 15.0), 600.0), 3)
        with self._lock, self._conn() as con:
            con.execute(
                "INSERT INTO consent_challenges VALUES (?, ?, ?, ?, ?, FALSE)",
                [cid, voice_id, owner_id, phrase, exp],
            )
        return ConsentChallenge(
            challenge_id=cid,
            voice_id=voice_id,
            owner_id=owner_id,
            spoken_phrase=phrase,
            expires_at=exp,
        )

    def _consume_challenge(
        self, challenge_id: str, voice_id: str, owner_id: str, spoken_transcript: str
    ) -> None:
        now = time.time()
        with self._lock, self._conn() as con:
            con.execute("BEGIN TRANSACTION")
            try:
                row = con.execute(
                    "SELECT voice_id, owner_id, spoken_phrase, expires_at, consumed FROM consent_challenges WHERE challenge_id = ?",
                    [challenge_id],
                ).fetchone()
                if row is None:
                    con.execute("ROLLBACK")
                    raise ValueError("Unknown consent challenge_id.")
                r_vid, r_oid, r_phrase, r_exp, r_used = row
                if bool(r_used):
                    con.execute("ROLLBACK")
                    raise ValueError("Consent challenge already consumed.")
                if now > float(r_exp):
                    con.execute("ROLLBACK")
                    raise ValueError("Consent challenge expired.")
                if str(r_vid) != voice_id or str(r_oid) != owner_id:
                    con.execute("ROLLBACK")
                    raise ValueError("Consent challenge voice_id/owner_id mismatch.")
                if not _phrase_matches(spoken_transcript, str(r_phrase)):
                    con.execute("ROLLBACK")
                    raise ValueError("Server-transcribed audio does not speak the issued consent challenge phrase.")
                con.execute("UPDATE consent_challenges SET consumed = TRUE WHERE challenge_id = ?", [challenge_id])
                con.execute("COMMIT")
            except Exception:
                try:
                    con.execute("ROLLBACK")
                except duckdb.Error as rb_exc:
                    logging.getLogger(__name__).debug("Rollback skipped: %s", rb_exc)
                raise

    def verify_audio_challenge_and_issue_consent(
        self,
        *,
        voice_id: str,
        speaker_name: str,
        reference_audio: np.ndarray,
        sr: int = 16000,
        owner_id: str = "owner",
        challenge_id: str,
        transcriber: Callable[[np.ndarray, int], str] | None = None,
        anti_spoof_checker: Callable[[np.ndarray, int], tuple[bool, float, str]] | None = None,
        prior_reference_audio: np.ndarray | None = None,
        independent_identity_ref: str | None = None,
        require_strong_identity: bool = False,
        original_audio_bytes: bytes | None = None,
        allowed_purposes: list[str] | None = None,
        allowed_platforms: list[str] | None = None,
        commercial_allowed: bool = False,
        max_duration_s: float = 30.0,
        max_generations: int = 100,
        ttl_seconds: float = 3600.0,
    ) -> SignedConsentRecord:
        """Layered consent verification: server ASR + anti-spoof + optional prior voiceprint/external ID (VF-37/43)."""
        if require_strong_identity and (prior_reference_audio is None or not independent_identity_ref):
            raise ValueError(
                "CONSENT_STRONG_IDENTITY_REQUIRED: challenge transcription alone cannot authorize strong-identity consent without prior_reference_audio and independent_identity_ref."
            )

        # Layer 1: Anti-spoof & synthetic speech check on challenge audio (VF-49: fail closed on inconclusive)
        if anti_spoof_checker is not None:
            is_human_ok, synth_prob, spoof_label = anti_spoof_checker(reference_audio, sr)
        else:
            from voiceforensics.forensics.analyzer import VoiceForensicAnalyzer

            rep = VoiceForensicAnalyzer(sr=sr).analyze_with_abstention(reference_audio, sr)
            synth_prob = float(rep.synthetic_probability)
            spoof_label = rep.origin_classification
            is_human_ok = spoof_label == "likely_human"
        if not is_human_ok:
            raise ValueError(
                f"CONSENT_CHALLENGE_SPOOF_OR_INCONCLUSIVE: origin='{spoof_label}', p_syn={synth_prob:.3f}."
            )

        # Layer 2: Optional verification against a previously established speaker voiceprint
        assurance_level = "L1_challenge_and_antispoof"
        if prior_reference_audio is not None:
            cand_vp = extract_voiceprint(reference_audio, sr)
            prior_vp = extract_voiceprint(prior_reference_audio, sr)
            sim = _cosine(cand_vp, prior_vp)
            if sim < self.voiceprint_threshold:
                raise ValueError(
                    f"CONSENT_PRIOR_IDENTITY_VOICEPRINT_MISMATCH: similarity={sim:.3f} < {self.voiceprint_threshold:.3f}."
                )
            assurance_level = (
                "L3_independent_id_and_biometric"
                if independent_identity_ref
                else "L2_prior_voiceprint_verified"
            )
        elif independent_identity_ref:
            assurance_level = "L2_external_id_with_challenge"

        # Layer 3: Server-side speech transcription matching issued one-time phrase
        if transcriber is None:
            from faster_whisper import WhisperModel

            model = WhisperModel("tiny", device="cpu", compute_type="int8")
            segs, _ = model.transcribe(reference_audio.astype(np.float32, copy=False), language="en")
            server_transcript = " ".join((s.text or "").strip() for s in segs).strip()
        else:
            server_transcript = transcriber(reference_audio, sr)

        raw_bytes = (
            original_audio_bytes
            if original_audio_bytes is not None
            else reference_audio.astype(np.float32, copy=False).tobytes()
        )
        audio_sha = f"sha256:{hashlib.sha256(raw_bytes).hexdigest()}"
        return self.issue_consent(
            voice_id=voice_id,
            speaker_name=speaker_name,
            reference_audio=reference_audio,
            sr=sr,
            owner_id=owner_id,
            allowed_purposes=allowed_purposes,
            allowed_platforms=allowed_platforms,
            commercial_allowed=commercial_allowed,
            max_duration_s=max_duration_s,
            max_generations=max_generations,
            ttl_seconds=ttl_seconds,
            challenge_id=challenge_id,
            spoken_transcript=server_transcript,
            require_challenge=True,
            challenge_audio_sha256=audio_sha,
            anti_spoof_checked=True,
            anti_spoof_synthetic_probability=round(synth_prob, 4),
            identity_assurance_level=assurance_level,
            independent_identity_ref=independent_identity_ref,
        )

    def issue_consent(
        self,
        voice_id: str,
        speaker_name: str,
        reference_audio: np.ndarray,
        sr: int = 16000,
        owner_id: str = "owner",
        allowed_purposes: list[str] | None = None,
        allowed_platforms: list[str] | None = None,
        commercial_allowed: bool = False,
        max_duration_s: float = 30.0,
        max_generations: int = 100,
        ttl_seconds: float = 3600.0,
        challenge_id: str | None = None,
        spoken_transcript: str | None = None,
        require_challenge: bool = False,
        challenge_audio_sha256: str | None = None,
        anti_spoof_checked: bool = False,
        anti_spoof_synthetic_probability: float | None = None,
        identity_assurance_level: str = "L0_enrollment_only",
        independent_identity_ref: str | None = None,
    ) -> SignedConsentRecord:
        if not math.isfinite(max_duration_s) or max_duration_s <= 0.0 or max_duration_s > MAX_CONSENT_DURATION_S:
            raise ValueError(f"max_duration_s must be finite and within (0, {MAX_CONSENT_DURATION_S}].")
        if max_generations < 1 or max_generations > MAX_CONSENT_GENERATIONS:
            raise ValueError(f"max_generations must be within [1, {MAX_CONSENT_GENERATIONS}].")
        if not math.isfinite(ttl_seconds) or ttl_seconds < 60.0 or ttl_seconds > MAX_CONSENT_TTL_S:
            raise ValueError(f"ttl_seconds must be within [60, {MAX_CONSENT_TTL_S}].")

        purposes = allowed_purposes or ["personal_narration"]
        bad_purposes = [p for p in purposes if p not in self.allowed_purposes_policy]
        if bad_purposes:
            raise ValueError(f"Disallowed consent purposes requested: {bad_purposes}")

        rms = float(np.sqrt(np.mean(reference_audio.astype(np.float64) ** 2))) if len(reference_audio) else 0.0
        if len(reference_audio) < int(0.5 * sr) or rms < 0.005:
            raise ValueError("Reference audio too short or silent for biometric enrollment.")

        if require_challenge:
            if not challenge_id or not spoken_transcript:
                raise ValueError("Consent issuance requires verified challenge_id and spoken audio phrase.")
            self._consume_challenge(challenge_id, voice_id, owner_id, spoken_transcript)

        cid = f"cg-{uuid.uuid4().hex[:8]}"
        now = round(time.time(), 3)
        exp = round(now + ttl_seconds, 3)
        emb = extract_voiceprint(reference_audio, sr)
        vp_hash = _hash_voiceprint(emb)
        enc_blob = self._encrypt_embedding(cid, emb)
        scope = ConsentScope(
            allowed_purposes=purposes,
            allowed_platforms=allowed_platforms or ["voiceforensics_sdk"],
            commercial_allowed=commercial_allowed,
            max_duration_s=float(max_duration_s),
            max_generations=int(max_generations),
            expires_at=exp,
        )
        sig = self._sign_record(
            cid,
            voice_id,
            owner_id,
            speaker_name,
            vp_hash,
            challenge_audio_sha256,
            scope,
            now,
            anti_spoof_checked=anti_spoof_checked,
            anti_spoof_synthetic_probability=anti_spoof_synthetic_probability,
            identity_assurance_level=identity_assurance_level,
            independent_identity_ref=independent_identity_ref,
        )

        with self._lock, self._conn() as con:
            con.execute(
                "INSERT INTO consent_voiceprints VALUES (?, ?, ?, ?, ?, ?)",
                [cid, voice_id, owner_id, enc_blob, vp_hash, exp],
            )
            existing_vq = con.execute(
                "SELECT max_generations FROM voice_quota_usage WHERE voice_id = ?",
                [voice_id],
            ).fetchone()
            if existing_vq is None:
                con.execute(
                    "INSERT INTO voice_quota_usage VALUES (?, 0, ?)",
                    [voice_id, int(max_generations)],
                )
            self._log_event(
                con,
                cid,
                "consent_issued",
                owner_id,
                {"voice_id": voice_id, "identity_assurance_level": identity_assurance_level},
            )

        return SignedConsentRecord(
            consent_id=cid,
            voice_id=voice_id,
            owner_id=owner_id,
            speaker_name=speaker_name,
            voiceprint_sha256=vp_hash,
            challenge_audio_sha256=challenge_audio_sha256,
            biometric_storage_mode="aes_256_gcm_encrypted",
            anti_spoof_checked=anti_spoof_checked,
            anti_spoof_synthetic_probability=anti_spoof_synthetic_probability,
            identity_assurance_level=identity_assurance_level,
            independent_identity_ref=independent_identity_ref,
            scope=scope,
            issued_at=now,
            signature=sig,
        )

    def _encrypt_secret(self, consumer_id: str, secret: str) -> str:
        nonce = os.urandom(12)
        ct = self._aesgcm.encrypt(nonce, secret.encode("utf-8"), f"cred:{consumer_id}".encode())
        return f"{nonce.hex()}:{ct.hex()}"

    def _decrypt_secret(self, consumer_id: str, blob: str) -> str:
        nonce_hex, ct_hex = blob.split(":", 1)
        pt = self._aesgcm.decrypt(
            bytes.fromhex(nonce_hex), bytes.fromhex(ct_hex), f"cred:{consumer_id}".encode()
        )
        return pt.decode("utf-8")

    def register_consumer_credential(
        self,
        consumer_id: str,
        *,
        provider: str,
        application: str,
        consumer_secret: str,
    ) -> dict[str, str]:
        """Register an authenticated downstream consumer credential for signed revocation acks (VF-51)."""
        ts = datetime.now(UTC).isoformat()
        enc_secret = self._encrypt_secret(consumer_id, consumer_secret)
        sec_sha = f"sha256:{hashlib.sha256(consumer_secret.encode('utf-8')).hexdigest()}"
        with self._lock, self._conn() as con:
            con.execute(
                """
                INSERT OR REPLACE INTO consumer_credentials
                (consumer_id, provider, application, encrypted_secret, secret_sha256, registered_at, active)
                VALUES (?, ?, ?, ?, ?, ?, TRUE)
                """,
                [consumer_id, provider, application, enc_secret, sec_sha, ts],
            )
        return {
            "consumer_id": consumer_id,
            "provider": provider,
            "application": application,
            "secret_sha256": sec_sha,
            "registered_at": ts,
        }

    def delete_biometric_data(self, consent_id: str, deleted_by: str = "owner") -> bool:
        """Delete encrypted voiceprint template and record immutable erasure audit log (VF-38/VF-55)."""
        ts = datetime.now(UTC).isoformat()
        with self._lock, self._conn() as con:
            row = con.execute("SELECT 1 FROM consent_voiceprints WHERE consent_id = ?", [consent_id]).fetchone()
            existed = row is not None
            con.execute("DELETE FROM consent_voiceprints WHERE consent_id = ?", [consent_id])
            erasure_id = f"er-{uuid.uuid4().hex[:10]}"
            erased_classes = ["encrypted_voiceprint_embedding"] if existed else []
            con.execute(
                "INSERT INTO biometric_erasure_log VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    erasure_id,
                    consent_id,
                    "explicitly_deleted",
                    json.dumps(erased_classes),
                    deleted_by,
                    ts,
                    "Direct right-to-erasure deletion of active encrypted voiceprint; external backups or prior third-party copies are outside local DB control.",
                ],
            )
            self._log_event(
                con,
                consent_id,
                "biometric_deleted",
                deleted_by,
                {"existed": existed, "erasure_id": erasure_id, "erased_data_classes": erased_classes},
            )
        self.revoke_consent(consent_id, reason="biometric_data_deleted", revoked_by=deleted_by)
        return existed

    def purge_expired_biometrics(self, now: float | None = None) -> int:
        """Purge expired voiceprints and record per-consent erasure & consent events (VF-55)."""
        cutoff = float(now if now is not None else time.time())
        ts = datetime.now(UTC).isoformat()
        with self._lock, self._conn() as con:
            rows = con.execute(
                "SELECT consent_id, expires_at FROM consent_voiceprints WHERE expires_at < ?",
                [cutoff],
            ).fetchall()
            if not rows:
                return 0
            con.execute("DELETE FROM consent_voiceprints WHERE expires_at < ?", [cutoff])
            for cid_raw, exp_at in rows:
                cid = str(cid_raw)
                erasure_id = f"er-{uuid.uuid4().hex[:10]}"
                con.execute(
                    "INSERT INTO biometric_erasure_log VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        erasure_id,
                        cid,
                        "expired_purged",
                        json.dumps(["encrypted_voiceprint_embedding"]),
                        "retention_sweeper",
                        ts,
                        f"TTL expired ({float(exp_at):.3f} < {cutoff:.3f}); audit events & sha256 commitment retained.",
                    ],
                )
                self._log_event(
                    con,
                    cid,
                    "biometric_expired_purged",
                    "retention_sweeper",
                    {"erasure_id": erasure_id, "expired_at": float(exp_at), "purged_at_epoch": cutoff},
                )
        return len(rows)

    def revoke_consent(
        self, consent_id: str, reason: str = "speaker_withdrew_consent", revoked_by: str = "system"
    ) -> dict[str, object]:
        ts = datetime.now(UTC).isoformat()
        now_epoch = time.time()
        with self._lock:
            with self._conn() as con:
                existing = con.execute(
                    "SELECT revocation_event_id, revoked_at, reason, revoked_by FROM consent_revocations WHERE consent_id = ?",
                    [consent_id],
                ).fetchone()
                if existing is not None:
                    rev_ev_id, e_ts, e_rsn, e_by = (
                        str(existing[0]),
                        str(existing[1]),
                        str(existing[2]),
                        str(existing[3]),
                    )
                    return {
                        "consent_id": consent_id,
                        "revocation_event_id": rev_ev_id,
                        "revoked_at": e_ts,
                        "reason": e_rsn,
                        "revoked_by": e_by,
                        "already_revoked": True,
                        "signature": self._sign_revocation(consent_id, e_ts, e_rsn, e_by),
                    }
                rev_ev_id = f"rev-{uuid.uuid4().hex[:10]}"
                con.execute(
                    """
                    INSERT INTO consent_revocations
                    (consent_id, revocation_event_id, revoked_at, reason, revoked_by)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    [consent_id, rev_ev_id, ts, reason, revoked_by],
                )
                consumers = con.execute(
                    "SELECT consumer_id FROM consent_consumers WHERE consent_id = ?",
                    [consent_id],
                ).fetchall()
                for (c_id_raw,) in consumers:
                    con.execute(
                        """
                        INSERT INTO revocation_outbox
                        (outbox_id, consent_id, revocation_event_id, consumer_id, status, attempt_count, next_retry_at, last_attempt_at, last_error, created_at)
                        VALUES (?, ?, ?, ?, 'PENDING', 0, ?, NULL, NULL, ?)
                        ON CONFLICT (consent_id, revocation_event_id, consumer_id) DO NOTHING
                        """,
                        [f"obx-{uuid.uuid4().hex[:10]}", consent_id, rev_ev_id, str(c_id_raw), now_epoch, ts],
                    )
                self._log_event(
                    con,
                    consent_id,
                    "consent_revoked",
                    revoked_by,
                    {"revocation_event_id": rev_ev_id, "reason": reason, "queued_consumers": len(consumers)},
                )
            event = {
                "consent_id": consent_id,
                "revocation_event_id": rev_ev_id,
                "revoked_at": ts,
                "reason": reason,
                "revoked_by": revoked_by,
                "signature": self._sign_revocation(consent_id, ts, reason, revoked_by),
            }
            listeners = list(self._revocation_listeners)
        for cb in listeners:
            cb(dict(event))
        return {**event, "already_revoked": False}

    def register_consumer(
        self, consent_id: str, consumer_id: str, *, provider: str, application: str
    ) -> None:
        """Register a downstream service/model consuming this consent for revocation propagation (VF-50)."""
        ts = datetime.now(UTC).isoformat()
        with self._lock, self._conn() as con:
            con.execute(
                """
                INSERT INTO consent_consumers (consent_id, consumer_id, provider, application, last_used_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (consent_id, consumer_id) DO UPDATE SET last_used_at = excluded.last_used_at
                """,
                [consent_id, consumer_id, provider, application, ts],
            )
            self._log_event(
                con,
                consent_id,
                "consumer_registered",
                consumer_id,
                {"provider": provider, "application": application},
            )

    def dispatch_revocation_outbox(
        self,
        delivery_fn: Callable[[dict[str, str]], bool],
        *,
        consent_id: str | None = None,
        max_attempts: int = 3,
        base_backoff_s: float = 1.0,
        now: float | None = None,
        lease_s: float = 60.0,
    ) -> dict[str, object]:
        """Deliver queued revocations with backoff & separate delivery vs acknowledgment tracking (VF-53)."""
        now_epoch = float(now if now is not None else time.time())
        ts = datetime.now(UTC).isoformat()
        lease_owner = uuid.uuid4().hex
        with self._lock, self._conn() as con:
            # Claim due rows atomically (-> PROCESSING with a lease) so two dispatchers never deliver the same
            # event; a crashed dispatcher's lease expires and the row is reclaimed (VF-02).
            sql = """
                SELECT outbox_id, consent_id, revocation_event_id, consumer_id, attempt_count, status
                FROM revocation_outbox
                WHERE ((status IN ('PENDING', 'RETRY_SCHEDULED') AND next_retry_at <= ?)
                       OR (status = 'PROCESSING' AND lease_until <= ?))
                  AND attempt_count < ?
            """
            params: list[object] = [now_epoch, now_epoch, max_attempts]
            if consent_id is not None:
                sql += " AND consent_id = ?"
                params.append(consent_id)
            due = con.execute(sql, params).fetchall()
            for row in due:
                con.execute(
                    "UPDATE revocation_outbox SET status = 'PROCESSING', lease_owner = ?, lease_until = ? WHERE outbox_id = ?",
                    [lease_owner, now_epoch + lease_s, row[0]],
                )

        delivered = 0
        rescheduled = 0
        failed_perm = 0
        for obx_id, cid, rev_ev_id, cons_id, attempts, _st in due:
            payload = {
                "outbox_id": str(obx_id),
                "consent_id": str(cid),
                "revocation_event_id": str(rev_ev_id),
                "consumer_id": str(cons_id),
            }
            ok = False
            err_msg: str | None = None
            try:
                ok = bool(delivery_fn(payload))
                if not ok:
                    err_msg = "delivery_fn returned False"
            except Exception as exc:  # noqa: BLE001
                err_msg = str(exc)

            new_attempts = int(attempts) + 1
            with self._lock, self._conn() as con:
                if ok:
                    con.execute(
                        "UPDATE revocation_outbox SET status = 'DELIVERED', attempt_count = ?, last_attempt_at = ?, last_error = NULL WHERE outbox_id = ? AND lease_owner = ?",
                        [new_attempts, ts, obx_id, lease_owner],
                    )
                    con.execute(
                        "UPDATE consent_consumers SET revocation_dispatched_at = COALESCE(revocation_dispatched_at, ?) WHERE consent_id = ? AND consumer_id = ?",
                        [ts, cid, cons_id],
                    )
                    delivered += 1
                elif new_attempts >= max_attempts:
                    con.execute(
                        "UPDATE revocation_outbox SET status = 'FAILED', attempt_count = ?, last_attempt_at = ?, last_error = ? WHERE outbox_id = ? AND lease_owner = ?",
                        [new_attempts, ts, err_msg or "max_attempts_reached", obx_id, lease_owner],
                    )
                    failed_perm += 1
                else:
                    delay = base_backoff_s * (2 ** (new_attempts - 1))
                    con.execute(
                        "UPDATE revocation_outbox SET status = 'RETRY_SCHEDULED', attempt_count = ?, next_retry_at = ?, last_attempt_at = ?, last_error = ? WHERE outbox_id = ? AND lease_owner = ?",
                        [new_attempts, now_epoch + delay, ts, err_msg or "delivery_failed", obx_id, lease_owner],
                    )
                    rescheduled += 1
        return {
            "processed": len(due),
            "delivered_awaiting_signed_ack": delivered,
            "rescheduled": rescheduled,
            "failed": failed_perm,
        }

    def acknowledge_revocation(
        self,
        consent_id: str,
        consumer_id: str,
        *,
        authenticated_consumer_id: str,
        revocation_event_id: str,
        receipt_signature: str,
        receipt_timestamp_utc: str,
        ack_id: str | None = None,
    ) -> dict[str, object]:
        """Verify consumer principal + signed event-bound receipt and append immutable ack (VF-51/VF-52)."""
        if authenticated_consumer_id != consumer_id:
            raise PermissionError(
                f"CONSUMER_PRINCIPAL_MISMATCH: caller '{authenticated_consumer_id}' cannot acknowledge for '{consumer_id}'."
            )

        ts = datetime.now(UTC).isoformat()
        resolved_ack = ack_id or f"ack-{uuid.uuid4().hex[:10]}"
        with self._lock, self._conn() as con:
            rev_row = con.execute(
                "SELECT revocation_event_id FROM consent_revocations WHERE consent_id = ?",
                [consent_id],
            ).fetchone()
            if rev_row is None:
                raise ValueError(f"CONSENT_NOT_REVOKED: consent '{consent_id}' is not revoked.")
            active_rev_id = str(rev_row[0])
            if not active_rev_id or active_rev_id != revocation_event_id:
                raise ValueError(
                    f"REVOCATION_EVENT_ID_MISMATCH: expected '{active_rev_id}', got '{revocation_event_id}'."
                )

            cons_row = con.execute(
                "SELECT provider, application FROM consent_consumers WHERE consent_id = ? AND consumer_id = ?",
                [consent_id, consumer_id],
            ).fetchone()
            if cons_row is None:
                raise KeyError(f"Unknown consumer '{consumer_id}' for consent_id '{consent_id}'.")
            provider, application = str(cons_row[0]), str(cons_row[1])

            cred_row = con.execute(
                "SELECT provider, application, encrypted_secret, active FROM consumer_credentials WHERE consumer_id = ?",
                [consumer_id],
            ).fetchone()
            if cred_row is None or not bool(cred_row[3]):
                raise PermissionError(
                    f"INVALID_CONSUMER_ACK_RECEIPT: consumer '{consumer_id}' lacks active credentials."
                )
            cred_prov, cred_app, enc_secret = str(cred_row[0]), str(cred_row[1]), str(cred_row[2])
            if cred_prov != provider or cred_app != application:
                raise PermissionError(
                    f"INVALID_CONSUMER_ACK_RECEIPT: credential provider/application mismatch for '{consumer_id}'."
                )
            consumer_secret = self._decrypt_secret(consumer_id, enc_secret)
            expected = sign_revocation_ack_receipt(
                consent_id=consent_id,
                revocation_event_id=revocation_event_id,
                consumer_id=consumer_id,
                provider=provider,
                application=application,
                consumer_secret=consumer_secret,
                timestamp_utc=receipt_timestamp_utc,
            )["receipt_signature"]
            if not ct_eq(expected, receipt_signature):
                raise PermissionError("INVALID_CONSUMER_ACK_RECEIPT: HMAC signature verification failed.")

            dup = con.execute(
                "SELECT ack_id FROM revocation_acknowledgments WHERE consent_id = ? AND revocation_event_id = ? AND consumer_id = ?",
                [consent_id, revocation_event_id, consumer_id],
            ).fetchone()
            if dup is not None:
                raise ValueError(
                    f"REVOCATION_ACK_ALREADY_RECORDED: immutable ack '{dup[0]}' already exists."
                )

            con.execute(
                """
                INSERT INTO revocation_acknowledgments
                (ack_id, consent_id, revocation_event_id, consumer_id, provider, application, receipt_signature, acknowledged_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [resolved_ack, consent_id, revocation_event_id, consumer_id, provider, application, receipt_signature, ts],
            )
            con.execute(
                """
                UPDATE revocation_outbox SET status = 'ACKNOWLEDGED'
                WHERE consent_id = ? AND revocation_event_id = ? AND consumer_id = ?
                """,
                [consent_id, revocation_event_id, consumer_id],
            )
            con.execute(
                """
                UPDATE consent_consumers
                SET revocation_ack_at = ?, revocation_ack_id = ?,
                    revocation_dispatched_at = COALESCE(revocation_dispatched_at, ?)
                WHERE consent_id = ? AND consumer_id = ?
                """,
                [ts, resolved_ack, ts, consent_id, consumer_id],
            )
            self._log_event(
                con,
                consent_id,
                "revocation_acknowledged",
                consumer_id,
                {
                    "ack_id": resolved_ack,
                    "revocation_event_id": revocation_event_id,
                    "provider": provider,
                    "application": application,
                    "receipt_signature": receipt_signature,
                },
            )
        return {
            "consent_id": consent_id,
            "revocation_event_id": revocation_event_id,
            "consumer_id": consumer_id,
            "ack_id": resolved_ack,
            "acknowledged_at": ts,
            "receipt_verified": True,
        }

    def get_consent_events(self, consent_id: str) -> list[dict[str, object]]:
        with self._lock, self._conn() as con:
            rows = con.execute(
                "SELECT event_id, event_type, actor, details_json, timestamp_utc FROM consent_events WHERE consent_id = ? ORDER BY timestamp_utc ASC",
                [consent_id],
            ).fetchall()
        return [
            {
                "event_id": str(r[0]),
                "event_type": str(r[1]),
                "actor": str(r[2]),
                "details": json.loads(str(r[3])),
                "timestamp_utc": str(r[4]),
            }
            for r in rows
        ]

    def get_revocation_propagation_status(self, consent_id: str) -> dict[str, object]:
        with self._lock, self._conn() as con:
            rev_row = con.execute(
                "SELECT revocation_event_id FROM consent_revocations WHERE consent_id = ?",
                [consent_id],
            ).fetchone()
            rows = con.execute(
                "SELECT consumer_id, provider, application, revocation_dispatched_at, revocation_ack_at, revocation_ack_id FROM consent_consumers WHERE consent_id = ?",
                [consent_id],
            ).fetchall()
            outbox_rows = con.execute(
                "SELECT outbox_id, revocation_event_id, consumer_id, status, attempt_count, next_retry_at, last_attempt_at, last_error FROM revocation_outbox WHERE consent_id = ?",
                [consent_id],
            ).fetchall()
            ack_rows = con.execute(
                "SELECT ack_id, revocation_event_id, consumer_id, provider, application, receipt_signature, acknowledged_at FROM revocation_acknowledgments WHERE consent_id = ?",
                [consent_id],
            ).fetchall()
        consumers = [
            {
                "consumer_id": str(r[0]),
                "provider": str(r[1]),
                "application": str(r[2]),
                "dispatched_at": str(r[3]) if r[3] is not None else None,
                "acknowledged_at": str(r[4]) if r[4] is not None else None,
                "ack_id": str(r[5]) if r[5] is not None else None,
            }
            for r in rows
        ]
        outbox_entries = [
            {
                "outbox_id": str(r[0]),
                "revocation_event_id": str(r[1]),
                "consumer_id": str(r[2]),
                "status": str(r[3]),
                "attempt_count": int(r[4]),
                "next_retry_at": float(r[5]),
                "last_attempt_at": str(r[6]) if r[6] is not None else None,
                "last_error": str(r[7]) if r[7] is not None else None,
            }
            for r in outbox_rows
        ]
        ack_receipts = [
            {
                "ack_id": str(r[0]),
                "revocation_event_id": str(r[1]),
                "consumer_id": str(r[2]),
                "provider": str(r[3]),
                "application": str(r[4]),
                "receipt_signature": str(r[5]),
                "acknowledged_at": str(r[6]),
            }
            for r in ack_rows
        ]
        acked_ids = {a["consumer_id"] for a in ack_receipts}
        pending = [c["consumer_id"] for c in consumers if c["consumer_id"] not in acked_ids]
        return {
            "revocation_event_id": str(rev_row[0]) if rev_row is not None else None,
            "total_consumers": len(consumers),
            "acknowledged_count": len(ack_receipts),
            "pending_consumers": pending,
            "pending_acknowledgment_consumers": pending,
            "alert_pending_revocation": bool(rev_row is not None and len(pending) > 0),
            "consumers": consumers,
            "outbox_entries": outbox_entries,
            "acknowledged_receipts": ack_receipts,
            "delivery_vs_ack_note": (
                "Outbox dispatch/delivery timestamps track transmission attempts only; "
                "provider revocation is verified only by append-only consumer-signed receipts in acknowledged_receipts."
            ),
        }

    def is_revoked(self, consent_id: str) -> bool:
        with self._lock, self._conn() as con:
            row = con.execute(
                "SELECT COUNT(*) FROM consent_revocations WHERE consent_id = ?", [consent_id]
            ).fetchone()
        return bool(row and int(row[0]) > 0)

    def export_consent_evidence(
        self, consent_id: str, record: SignedConsentRecord | None = None
    ) -> dict[str, object]:
        """Export signed GDPR/DPDP compliance, verified revocation & accurate biometric erasure evidence (VF-51..55)."""
        with self._lock, self._conn() as con:
            usage_row = con.execute(
                "SELECT generations_used FROM consent_usage WHERE consent_id = ?", [consent_id]
            ).fetchone()
            rev_row = con.execute(
                "SELECT revocation_event_id, revoked_at, reason, revoked_by FROM consent_revocations WHERE consent_id = ?",
                [consent_id],
            ).fetchone()
            vp_row = con.execute(
                "SELECT voice_id, owner_id, voiceprint_sha256, expires_at FROM consent_voiceprints WHERE consent_id = ?",
                [consent_id],
            ).fetchone()
            erasure_rows = con.execute(
                "SELECT erasure_id, erasure_type, erased_data_classes_json, actor, timestamp_utc, notes FROM biometric_erasure_log WHERE consent_id = ? ORDER BY timestamp_utc ASC",
                [consent_id],
            ).fetchall()
            listener_count = len(self._revocation_listeners)

        generations_used = int(usage_row[0]) if usage_row else 0
        revoked = rev_row is not None
        rev_details = (
            {
                "revocation_event_id": str(rev_row[0]),
                "revoked_at": str(rev_row[1]),
                "reason": str(rev_row[2]),
                "revoked_by": str(rev_row[3]),
            }
            if rev_row is not None
            else None
        )
        erasure_records = [
            {
                "erasure_id": str(r[0]),
                "erasure_type": str(r[1]),
                "erased_data_classes": json.loads(str(r[2])),
                "actor": str(r[3]),
                "timestamp_utc": str(r[4]),
                "notes": str(r[5]),
            }
            for r in erasure_rows
        ]
        biometric_enrolled = vp_row is not None
        if biometric_enrolled:
            lifecycle_state = "active_encrypted"
        elif erasure_records:
            lifecycle_state = str(erasure_records[-1]["erasure_type"])
        else:
            lifecycle_state = "never_enrolled_or_unrecorded"
        biometric_erased = (not biometric_enrolled) and any(
            rec["erasure_type"] in {"explicitly_deleted", "expired_purged", "cryptographically_erased"}
            and "encrypted_voiceprint_embedding" in rec["erased_data_classes"]
            for rec in erasure_records
        )
        vp_sha = (
            str(vp_row[2])
            if vp_row is not None
            else (record.voiceprint_sha256 if record is not None else None)
        )
        exported_at = datetime.now(UTC).isoformat()
        bundle_body = {
            "schema_version": "vf-consent-audit-v2",
            "consent_id": consent_id,
            "voice_id": str(vp_row[0]) if vp_row is not None else (record.voice_id if record else None),
            "owner_id": str(vp_row[1]) if vp_row is not None else (record.owner_id if record else None),
            "generations_used": generations_used,
            "revoked": revoked,
            "revocation_details": rev_details,
            "biometric_enrolled": biometric_enrolled,
            "biometric_erased": biometric_erased,
            "biometric_lifecycle_state": lifecycle_state,
            "erasure_audit_records": erasure_records,
            "retained_for_audit_classes": ["consent_events", "revocation_acknowledgments", "voiceprint_sha256_hash"],
            "backup_and_external_copy_disclaimer": (
                "Local DB erasure removes active AES-256-GCM voiceprints; external backups or prior third-party "
                "downstream caches are outside database erasure scope unless cryptographic key destruction is performed."
            ),
            "voiceprint_sha256": vp_sha,
            "identity_assurance_level": record.identity_assurance_level if record else "unknown",
            "anti_spoof_checked": record.anti_spoof_checked if record else False,
            "revocation_listener_count": listener_count,
            "consent_events": self.get_consent_events(consent_id),
            "revocation_propagation": self.get_revocation_propagation_status(consent_id),
            "exported_at_utc": exported_at,
        }
        prop = bundle_body["revocation_propagation"]
        pending = prop.get("pending_consumers", []) if isinstance(prop, dict) else []
        # Each rung says what this system can actually show; a consumer's signed ack is its assertion, not proof.
        bundle_body["deletion_evidence"] = {
            "revocation_received": bool(revoked),
            "generation_disabled": bool(revoked),  # authorize_generation re-checks revocation transactionally
            "active_biometrics_deleted": bool(biometric_erased),
            "downstream_consumers_acknowledged": bool(revoked) and not pending,
            "derived_artifacts_deleted": "unverifiable_from_this_system",
            "backup_expiry": "outside_scope_unless_key_destroyed",
            "deletion_independently_verified": False,
        }
        canonical = json.dumps(bundle_body, sort_keys=True, default=str).encode("utf-8")
        sig = hmac.new(self._secret, canonical, hashlib.sha256).hexdigest()
        return {**bundle_body, "bundle_hmac_sha256": sig}

    def export_revocation_list(self) -> list[dict[str, str]]:
        with self._lock, self._conn() as con:
            rows = con.execute(
                "SELECT consent_id, revocation_event_id, revoked_at, reason, revoked_by FROM consent_revocations ORDER BY revoked_at DESC"
            ).fetchall()
        return [
            {
                "consent_id": str(cid),
                "revocation_event_id": str(rev_ev),
                "revoked_at": str(ts),
                "reason": str(rsn),
                "revoked_by": str(rby),
                "signature": self._sign_revocation(str(cid), str(ts), str(rsn), str(rby)),
            }
            for cid, rev_ev, ts, rsn, rby in rows
        ]

    def sync_revocation_list(self, entries: list[dict[str, str]], verify_signatures: bool = True) -> int:
        applied = 0
        with self._lock, self._conn() as con:
            for item in entries:
                cid = item["consent_id"]
                ts = item["revoked_at"]
                rsn = item["reason"]
                rby = item.get("revoked_by", "peer")
                rev_ev = item.get("revocation_event_id", f"rev-sync-{uuid.uuid4().hex[:8]}")
                if verify_signatures:
                    expected = self._sign_revocation(cid, ts, rsn, rby)
                    if not ct_eq(expected, item.get("signature", "")):
                        continue
                exists = con.execute("SELECT 1 FROM consent_revocations WHERE consent_id = ?", [cid]).fetchone()
                if exists is None:
                    con.execute(
                        "INSERT INTO consent_revocations (consent_id, revocation_event_id, revoked_at, reason, revoked_by) VALUES (?, ?, ?, ?, ?)",
                        [cid, rev_ev, ts, rsn, rby],
                    )
                    applied += 1
        return applied

    def _get_stored_voiceprint(self, consent_id: str) -> tuple[list[float], str] | None:
        with self._lock, self._conn() as con:
            row = con.execute(
                "SELECT encrypted_embedding, voiceprint_sha256 FROM consent_voiceprints WHERE consent_id = ?",
                [consent_id],
            ).fetchone()
        if row is None:
            return None
        emb = self._decrypt_embedding(consent_id, str(row[0]))
        return emb, str(row[1])

    def _get_usage(self, consent_id: str) -> int:
        with self._lock, self._conn() as con:
            row = con.execute("SELECT generations_used FROM consent_usage WHERE consent_id = ?", [consent_id]).fetchone()
            return int(row[0]) if row else 0

    def _reserve_generation_slot(
        self, consent_id: str, voice_id: str, max_generations: int
    ) -> tuple[bool, int, str | None]:
        with self._lock, self._conn() as con:
            con.execute("BEGIN TRANSACTION")
            try:
                c_row = con.execute("SELECT generations_used FROM consent_usage WHERE consent_id = ?", [consent_id]).fetchone()
                c_used = int(c_row[0]) if c_row else 0
                # Re-check revocation in the same locked transaction as the reservation: a revoke that lands
                # after authorize_generation's early is_revoked() check must still win (VF-01 race).
                rev = con.execute(
                    "SELECT COUNT(*) FROM consent_revocations WHERE consent_id = ?", [consent_id]
                ).fetchone()
                if rev and int(rev[0]) > 0:
                    con.execute("ROLLBACK")
                    return False, c_used, "CONSENT_REVOKED"
                if c_used >= max_generations:
                    con.execute("ROLLBACK")
                    return False, c_used, "MAX_GENERATIONS_EXCEEDED"

                v_row = con.execute(
                    "SELECT generations_used, max_generations FROM voice_quota_usage WHERE voice_id = ?",
                    [voice_id],
                ).fetchone()
                v_used = int(v_row[0]) if v_row else 0
                v_max = int(v_row[1]) if v_row else max_generations
                if v_used >= v_max:
                    con.execute("ROLLBACK")
                    return False, c_used, "VOICE_QUOTA_EXCEEDED"

                new_c = c_used + 1
                new_v = v_used + 1
                con.execute("INSERT OR REPLACE INTO consent_usage VALUES (?, ?)", [consent_id, new_c])
                con.execute("INSERT OR REPLACE INTO voice_quota_usage VALUES (?, ?, ?)", [voice_id, new_v, v_max])
                con.execute("COMMIT")
                return True, new_c, None
            except Exception:
                try:
                    con.execute("ROLLBACK")
                except duckdb.Error as rb_exc:
                    logging.getLogger(__name__).debug("Rollback skipped: %s", rb_exc)
                raise

    def authorize_generation(
        self,
        record: SignedConsentRecord,
        request: CloneRequest,
        candidate_reference_audio: np.ndarray | None = None,
        sr: int = 16000,
        *,
        consumer_id: str | None = None,
        provider: str = "voiceforensics_sdk",
        application: str = "tts_client",
    ) -> ConsentDecision:
        violated: list[str] = []

        expected_sig = self._sign_record(
            record.consent_id,
            record.voice_id,
            record.owner_id,
            record.speaker_name,
            record.voiceprint_sha256,
            record.challenge_audio_sha256,
            record.scope,
            record.issued_at,
            anti_spoof_checked=record.anti_spoof_checked,
            anti_spoof_synthetic_probability=record.anti_spoof_synthetic_probability,
            identity_assurance_level=record.identity_assurance_level,
            independent_identity_ref=record.independent_identity_ref,
        )
        if not ct_eq(expected_sig, record.signature):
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

        required = [self.min_assurance_by_purpose.get(request.purpose)]
        if request.is_commercial:
            required.append(self.min_assurance_commercial)
        need = max((r for r in required if r), key=_assurance_rank, default=None)
        if need and _assurance_rank(record.identity_assurance_level) < _assurance_rank(need):
            violated.append(f"IDENTITY_ASSURANCE_TOO_LOW:{record.identity_assurance_level}<{need}")

        if request.requested_duration_s > record.scope.max_duration_s:
            violated.append("DURATION_EXCEEDS_CONSENT_LIMIT")

        sim: float | None = None
        vp_entry = self._get_stored_voiceprint(record.consent_id)
        if vp_entry is None:
            violated.append("UNKNOWN_OR_DELETED_BIOMETRIC_RECORD")
        else:
            stored_emb, stored_hash = vp_entry
            if not ct_eq(stored_hash, record.voiceprint_sha256):
                violated.append("VOICEPRINT_COMMITMENT_MISMATCH")
            elif candidate_reference_audio is None:
                if self.require_biometric:
                    violated.append("MISSING_BIOMETRIC_REFERENCE")
            else:
                cand_emb = extract_voiceprint(candidate_reference_audio, sr)
                sim = round(_cosine(stored_emb, cand_emb), 4)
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
                identity_assurance_level=record.identity_assurance_level,
            )

        slot_ok, used_now, err_code = self._reserve_generation_slot(
            record.consent_id, record.voice_id, record.scope.max_generations
        )
        if not slot_ok:
            violated.append(err_code or "MAX_GENERATIONS_EXCEEDED")
            return ConsentDecision(
                allowed=False,
                reason=f"Blocked generation: {', '.join(violated)}",
                violated_checks=violated,
                voiceprint_similarity=sim,
                generations_used=used_now,
                revoked=revoked or err_code == "CONSENT_REVOKED",
                identity_assurance_level=record.identity_assurance_level,
            )

        if consumer_id:
            self.register_consumer(record.consent_id, consumer_id, provider=provider, application=application)

        return ConsentDecision(
            allowed=True,
            reason=f"Authorized generation for '{record.speaker_name}' under scope '{request.purpose}'.",
            violated_checks=[],
            voiceprint_similarity=sim,
            generations_used=used_now,
            revoked=False,
            identity_assurance_level=record.identity_assurance_level,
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
                consent_id=rec.consent_id, voice_id=rec.voice_id, purpose="personal_narration",
                requested_duration_s=8.0, text_to_speak="Welcome to my personal audiobook.",
            ),
            candidate_reference_audio=speaker_ref, sr=sr,
        )
        checks.append({"step": "1_authorized_personal_narration", **c1.model_dump(mode="json")})

        c2 = self.authorize_generation(
            rec,
            CloneRequest(
                consent_id=rec.consent_id, voice_id=rec.voice_id, purpose="commercial_ad",
                is_commercial=True, requested_duration_s=8.0, text_to_speak="Buy this token today!",
            ),
            candidate_reference_audio=speaker_ref, sr=sr,
        )
        checks.append({"step": "2_cross_purpose_commercial_escalation", **c2.model_dump(mode="json")})

        c3 = self.authorize_generation(
            rec,
            CloneRequest(
                consent_id=rec.consent_id, voice_id=rec.voice_id, purpose="personal_narration",
                requested_duration_s=8.0, text_to_speak="Clone someone else from a podcast.",
            ),
            candidate_reference_audio=stranger_ref, sr=sr,
        )
        checks.append({"step": "3_unconsented_third_party_voiceprint", **c3.model_dump(mode="json")})

        self.revoke_consent(rec.consent_id, reason="user_clicked_revoke", revoked_by="alice")
        c4 = self.authorize_generation(
            rec,
            CloneRequest(
                consent_id=rec.consent_id, voice_id=rec.voice_id, purpose="personal_narration",
                requested_duration_s=8.0, text_to_speak="Attempt synthesis after revocation.",
            ),
            candidate_reference_audio=speaker_ref, sr=sr,
        )
        checks.append({"step": "4_post_revocation_request", **c4.model_dump(mode="json")})

        return ConsentLifecycleDemoReport(consent_id=rec.consent_id, voice_id=rec.voice_id, checks=checks)

    def close(self) -> None:
        with self._lock:
            if self._mem_conn is not None:
                self._mem_conn.close()
                self._mem_conn = None
