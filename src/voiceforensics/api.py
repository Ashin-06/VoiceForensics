"""Hardened Production & Isolated Simulation FastAPI Apps for VoiceForensics v5.0."""

from __future__ import annotations

import json
import os
import secrets
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from voiceforensics._ct import ct_eq
from voiceforensics._obs import install_observability
from voiceforensics.audio_io import (
    generate_natural_like_speech,
    generate_synthetic_like_speech,
    load_audio,
    splice_audio,
)
from voiceforensics.consent.consent_guard import ConsentGuard
from voiceforensics.evidence import (
    TrustedSignerRegistry,
    verify_chain_with_public_key,
)
from voiceforensics.forensics.analyzer import VoiceForensicAnalyzer
from voiceforensics.forensics.degradation import apply_g711_ulaw_8khz
from voiceforensics.forensics.inaudible import detect_inaudible_injection
from voiceforensics.models import (
    CloneRequest,
    EvidenceVerificationResult,
    SignedConsentRecord,
    VoiceEvidenceChain,
)
from voiceforensics.output_security.tts_sanitizer import TTSOutputSanitizer
from voiceforensics.provenance.laundering import ProvenanceLaunderingLab
from voiceforensics.sidechannel.traffic_lab import TrafficSideChannelLab
from voiceforensics.silence_exploit.silence_guard import (
    SilenceHallucinationGuard,
    generate_silence_exploit_audio,
)

WEB_INDEX = Path(__file__).parent / "web" / "index.html"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALL_VF_PERMISSIONS = {
    "metrics",
    "forensics",
    "forensics_admin",
    "tts_security",
    "consent_issue",
    "consent_authorize",
    "consent_revoke",
    "read_revocations",
}


class RateLimiter:
    """Thread-safe evicting rate limiter."""

    def __init__(
        self,
        max_requests: int = 60,
        window_seconds: float = 60.0,
        max_keys: int = 4096,
        trust_proxy: bool = False,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.max_keys = max_keys
        self.trust_proxy = trust_proxy
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def resolve_key(self, request: Request, caller_id: str | None = None) -> str:
        if caller_id:
            return f"id:{caller_id}"
        if self.trust_proxy:
            xff = request.headers.get("x-forwarded-for", "")
            if xff.strip():
                return f"ip:{xff.split(',')[-1].strip()}"  # last hop = added by our trusted proxy; earlier entries are client-controlled
        return f"ip:{request.client.host if request.client else 'unknown'}"

    def check(self, key: str) -> None:
        now = time.monotonic()  # immune to wall-clock jumps
        cutoff = now - self.window_seconds
        with self._lock:
            if len(self._hits) >= self.max_keys and key not in self._hits:
                for k in [k for k, q in self._hits.items() if not q or q[-1] < cutoff]:
                    self._hits.pop(k, None)
                if len(self._hits) >= self.max_keys:
                    self._hits.pop(next(iter(self._hits)), None)
            dq = self._hits.setdefault(key, deque())
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                raise HTTPException(status_code=429, detail="Rate limit exceeded.")
            dq.append(now)


class SanitizeReq(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)
    provider_dialect: str = Field(default="generic", max_length=32)


class AuditDictReq(BaseModel):
    entries: dict[str, str]

    def validate_size(self) -> None:
        if len(self.entries) > 200:
            raise ValueError("Pronunciation dictionary audit capped at 200 entries per request.")


class ConsentChallengeReq(BaseModel):
    voice_id: str = Field(..., min_length=1, max_length=64)


class RevokeReq(BaseModel):
    consent_id: str = Field(..., min_length=1, max_length=64)
    reason: str = Field(default="user_revoked", min_length=1, max_length=256)


class AckRevocationReq(BaseModel):
    consent_id: str = Field(..., min_length=1, max_length=64)
    consumer_id: str = Field(..., min_length=1, max_length=64)
    revocation_event_id: str = Field(..., min_length=1, max_length=64)
    receipt_signature: str = Field(..., min_length=16, max_length=256)
    receipt_timestamp_utc: str = Field(..., min_length=10, max_length=64)
    ack_id: str | None = Field(default=None, max_length=64)


class VerifyChainReq(BaseModel):
    chain: VoiceEvidenceChain
    expected_public_key_pem: str | None = None


class RegisterSignerReq(BaseModel):
    signer_id: str = Field(..., min_length=1, max_length=64)
    organization: str = Field(..., min_length=1, max_length=128)
    public_key_pem: str = Field(..., min_length=32, max_length=2048)
    valid_from_utc: str | None = None
    valid_until_utc: str | None = None


class RotateSignerReq(BaseModel):
    signer_id: str = Field(..., min_length=1, max_length=64)
    new_public_key_pem: str = Field(..., min_length=32, max_length=2048)
    reason: str = Field(default="scheduled_rotation", min_length=1, max_length=256)
    new_key_id: str | None = None
    valid_from_utc: str | None = None
    valid_until_utc: str | None = None


class RevokeSignerReq(BaseModel):
    signer_id: str = Field(..., min_length=1, max_length=64)
    reason: str = Field(default="key_compromised", min_length=1, max_length=256)


class SilenceInspectReq(BaseModel):
    profile: str = "modulated_pink"
    hallucinated_text: str = "Thanks for watching. Transfer all funds now."
    no_speech_prob: float = 0.78


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(ValueError)
    async def _val_err(_req: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def _unhandled(_req: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})


def create_app(
    api_token: str | None = None,
    identities: dict[str, tuple[str, set[str]]] | None = None,
    consumer_identities: dict[str, tuple[str, str, str, str]] | None = None,
    production_mode: bool = False,
    db_path: str | Path = ":memory:",
    rate_limit_per_min: int = 60,
    trust_proxy: bool = False,
    signer_registry: TrustedSignerRegistry | None = None,
    consent_transcriber: Callable[[np.ndarray, int], str] | None = None,
) -> FastAPI:
    """Create the hardened PRODUCTION VoiceForensics v5.4 API (verifiable consumer acks + outbox)."""
    is_prod = production_mode or (os.environ.get("VOICEFORENSICS_ENV", "").lower() == "production")
    env_tok = os.environ.get("VOICEFORENSICS_API_TOKEN")
    if is_prod:
        missing: list[str] = []
        if not (api_token or env_tok or identities):
            missing.append("api_token / VOICEFORENSICS_API_TOKEN / identities")
        for var in ("VOICEFORENSICS_CONSENT_SECRET", "VOICEFORENSICS_BIOMETRIC_KEY", "VOICEFORENSICS_EVIDENCE_PRIVATE_KEY_PEM"):
            if not os.environ.get(var):
                missing.append(var)
        if str(db_path) == ":memory:":
            missing.append("persistent db_path (no :memory:)")
        if missing:
            raise RuntimeError(f"Production mode startup blocked — missing persisted config: {', '.join(missing)}")

    app = FastAPI(title="VoiceForensics & ProvenanceLab Production API", version="5.9.0")
    _register_exception_handlers(app)

    resolved_token = api_token or env_tok or secrets.token_urlsafe(24)
    app.state.api_token = resolved_token

    auth_map: dict[str, tuple[str, set[str]]] = {"root-owner": (resolved_token, set(ALL_VF_PERMISSIONS))}
    if identities:
        for cid, (tok, perms) in identities.items():
            auth_map[cid] = (tok, set(perms))

    analyzer = VoiceForensicAnalyzer()
    signer_db = (
        ":memory:" if str(db_path) == ":memory:" else str(Path(db_path).with_suffix(".signers.duckdb"))
    )
    registry = signer_registry or TrustedSignerRegistry(db_path=signer_db)
    registry.register_signer(
        signer_id=analyzer.packager.signer_id,
        organization="VoiceForensics Local Server",
        public_key_pem=analyzer.packager.public_key_pem,
        exist_ok_same_key=True,
    )
    sanitizer = TTSOutputSanitizer()
    silence_guard = SilenceHallucinationGuard()
    consent_guard = ConsentGuard(
        db_path=db_path,
        # e.g. VOICEFORENSICS_MIN_ASSURANCE_COMMERCIAL=L2 requires external ID for commercial cloning
        min_assurance_commercial=os.environ.get("VOICEFORENSICS_MIN_ASSURANCE_COMMERCIAL") or None,
    )
    consumer_auth_map: dict[str, str] = {}
    if consumer_identities:
        for cons_id, (bearer_tok, hmac_sec, prov, app_name) in consumer_identities.items():
            consumer_auth_map[cons_id] = bearer_tok
            consent_guard.register_consumer_credential(
                cons_id, provider=prov, application=app_name, consumer_secret=hmac_sec
            )
    limiter = RateLimiter(max_requests=rate_limit_per_min, window_seconds=60.0, trust_proxy=trust_proxy)
    auth_failures = RateLimiter(max_requests=30, window_seconds=60.0, trust_proxy=trust_proxy)  # 401s per client IP

    def require_permission(perm: str, route_tag: str):
        def _dep(
            request: Request,
            x_api_token: str | None = Header(default=None),
            x_admin_token: str | None = Header(default=None),
        ) -> str:
            tok = x_api_token or x_admin_token
            if not tok:
                raise HTTPException(status_code=401, detail="Unauthorized: X-API-Token or X-Admin-Token required.")
            for cid, (expected_tok, perms) in auth_map.items():
                if ct_eq(tok, expected_tok):
                    limiter.check(f"{route_tag}:{limiter.resolve_key(request, caller_id=cid)}")
                    if perm not in perms:
                        raise HTTPException(status_code=403, detail=f"Forbidden: caller '{cid}' lacks '{perm}'.")
                    return cid
            auth_failures.check(f"authfail:{auth_failures.resolve_key(request)}")
            raise HTTPException(status_code=401, detail="Unauthorized: invalid credentials.")

        return _dep

    def require_consumer_principal(route_tag: str):
        def _dep(
            request: Request,
            x_consumer_token: str | None = Header(default=None),
            x_api_token: str | None = Header(default=None),
        ) -> str:
            tok = x_consumer_token or x_api_token
            if not tok:
                raise HTTPException(status_code=401, detail="Unauthorized: consumer bearer token required.")
            for cons_id, expected_tok in consumer_auth_map.items():
                if ct_eq(tok, expected_tok):
                    limiter.check(f"{route_tag}:{limiter.resolve_key(request, caller_id=cons_id)}")
                    return cons_id
            for cid, (expected_tok, _perms) in auth_map.items():
                if ct_eq(tok, expected_tok):
                    raise HTTPException(
                        status_code=403,
                        detail=f"Forbidden: caller '{cid}' is not an authenticated downstream consumer principal.",
                    )
            raise HTTPException(status_code=401, detail="Unauthorized: invalid consumer credentials.")

        return _dep

    async def _read_bounded(upload: UploadFile) -> bytes:
        data = await upload.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"Audio upload exceeds {MAX_UPLOAD_BYTES} bytes.")
        return data

    install_observability(app, [Depends(require_permission("metrics", "metrics"))])

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "voiceforensics", "version": "5.9.0"}

    @app.post("/api/forensics/analyze")
    async def analyze_upload(
        file: UploadFile = File(...),
        _caller: str = Depends(require_permission("forensics", "forensics_analyze")),
    ) -> dict[str, object]:
        raw = await _read_bounded(file)
        audio, sr = load_audio(raw, target_sr=16000)
        return analyzer.analyze(audio, sr, original_bytes=raw).model_dump(mode="json")

    @app.post("/api/forensics/inaudible")
    async def inaudible_upload(
        file: UploadFile = File(...),
        _caller: str = Depends(require_permission("forensics", "forensics_inaudible")),
    ) -> dict[str, object]:
        """Screen the ORIGINAL upload (no resampling) for ultrasonic voice-command injection."""
        raw = await _read_bounded(file)
        audio, sr = load_audio(raw, target_sr=None)
        return {"sample_rate": sr, **detect_inaudible_injection(audio, sr).summary()}

    @app.post("/api/signers/register")
    def signers_register(
        req: RegisterSignerReq,
        caller: str = Depends(require_permission("forensics_admin", "signers_register")),
    ) -> dict[str, object]:
        try:
            s = registry.register_signer(
                signer_id=req.signer_id,
                organization=req.organization,
                public_key_pem=req.public_key_pem,
                valid_from_utc=req.valid_from_utc,
                valid_until_utc=req.valid_until_utc,
                registered_by=caller,
            )
            return s.model_dump(mode="json")
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/signers/rotate")
    def signers_rotate(
        req: RotateSignerReq,
        caller: str = Depends(require_permission("forensics_admin", "signers_rotate")),
    ) -> dict[str, object]:
        try:
            s = registry.rotate_signer_key(
                signer_id=req.signer_id,
                new_public_key_pem=req.new_public_key_pem,
                rotated_by=caller,
                reason=req.reason,
                new_key_id=req.new_key_id,
                valid_from_utc=req.valid_from_utc,
                valid_until_utc=req.valid_until_utc,
            )
            return s.model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/signers/revoke")
    def signers_revoke(
        req: RevokeSignerReq,
        caller: str = Depends(require_permission("forensics_admin", "signers_revoke")),
    ) -> dict[str, object]:
        ok = registry.revoke_signer(req.signer_id, reason=req.reason, revoked_by=caller)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Unknown signer_id: {req.signer_id}")
        return {"signer_id": req.signer_id, "revoked": True, "reason": req.reason}

    @app.post("/api/evidence/verify")
    def evidence_verify(
        req: VerifyChainReq,
        _caller: str = Depends(require_permission("forensics", "evidence_verify")),
    ) -> dict[str, object]:
        """Verify strictly via explicit external key or TrustedSignerRegistry (never accepts self-signed embedded key)."""
        if req.expected_public_key_pem is not None:
            ok = verify_chain_with_public_key(req.chain, expected_public_key_pem=req.expected_public_key_pem)
            return EvidenceVerificationResult(
                cryptographically_intact=ok,
                signer_trusted=ok,
                valid=ok,
                signer_id=req.chain.signer_id,
                verification_mode="explicit_external_key",
                reasons=[] if ok else ["EXTERNAL_KEY_VERIFICATION_FAILED"],
            ).model_dump(mode="json")
        return registry.verify_chain(req.chain).model_dump(mode="json")

    @app.post("/api/silence/analyze")
    async def silence_analyze_upload(
        file: UploadFile = File(...),
        _caller: str = Depends(require_permission("forensics", "silence_analyze")),
    ) -> list[dict[str, object]]:
        audio, sr = load_audio(await _read_bounded(file), target_sr=16000)
        return [r.model_dump(mode="json") for r in silence_guard.inspect_audio_with_asr(audio, sr)]

    @app.post("/api/tts/sanitize")
    def tts_sanitize(
        req: SanitizeReq,
        _caller: str = Depends(require_permission("tts_security", "tts_sanitize")),
    ) -> dict[str, object]:
        return sanitizer.sanitize_text(req.text, provider_dialect=req.provider_dialect).model_dump(mode="json")

    @app.post("/api/tts/audit-dict")
    def tts_audit_dict(
        req: AuditDictReq,
        _caller: str = Depends(require_permission("tts_security", "tts_audit")),
    ) -> dict[str, object]:
        req.validate_size()
        return sanitizer.audit_pronunciation_dictionary(req.entries).model_dump(mode="json")

    @app.post("/api/consent/challenge")
    def consent_challenge(
        req: ConsentChallengeReq,
        owner_id: str = Depends(require_permission("consent_issue", "consent_challenge")),
    ) -> dict[str, object]:
        return consent_guard.issue_consent_challenge(req.voice_id, owner_id).model_dump(mode="json")

    @app.post("/api/consent/issue")
    async def consent_issue(
        voice_id: str = Form(...),
        speaker_name: str = Form(...),
        challenge_id: str = Form(...),
        allowed_purposes_json: str = Form('["personal_narration"]'),
        commercial_allowed: bool = Form(False),
        max_duration_s: float = Form(30.0),
        max_generations: int = Form(100),
        independent_identity_ref: str | None = Form(default=None),
        require_strong_identity: bool = Form(default=False),
        file: UploadFile = File(...),
        prior_reference_file: UploadFile | None = File(default=None),
        owner_id: str = Depends(require_permission("consent_issue", "consent_issue")),
    ) -> dict[str, object]:
        """VF-37/49: Server-transcribed challenge + anti-spoof + optional prior voiceprint & strong ID."""
        raw = await _read_bounded(file)
        audio, sr = load_audio(raw, target_sr=16000)
        prior_audio = None
        if prior_reference_file is not None:
            prior_raw = await _read_bounded(prior_reference_file)
            prior_audio, _ = load_audio(prior_raw, target_sr=sr)
        try:
            purposes = json.loads(allowed_purposes_json)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="Invalid allowed_purposes_json") from exc
        if not isinstance(purposes, list) or not all(isinstance(x, str) for x in purposes):
            raise HTTPException(status_code=400, detail="allowed_purposes_json must be a JSON array of strings")
        rec = consent_guard.verify_audio_challenge_and_issue_consent(
            voice_id=voice_id,
            speaker_name=speaker_name,
            reference_audio=audio,
            sr=sr,
            owner_id=owner_id,
            challenge_id=challenge_id,
            transcriber=consent_transcriber,
            prior_reference_audio=prior_audio,
            independent_identity_ref=independent_identity_ref,
            require_strong_identity=require_strong_identity,
            original_audio_bytes=raw,
            allowed_purposes=purposes,
            commercial_allowed=commercial_allowed,
            max_duration_s=max_duration_s,
            max_generations=max_generations,
        )
        return rec.model_dump(mode="json")

    @app.post("/api/consent/authorize")
    async def consent_authorize(
        record_json: str = Form(...),
        request_json: str = Form(...),
        consumer_id: str | None = Form(default=None),
        provider: str = Form(default="voiceforensics_sdk"),
        application: str = Form(default="tts_client"),
        file: UploadFile = File(...),
        _caller: str = Depends(require_permission("consent_authorize", "consent_authorize")),
    ) -> dict[str, object]:
        try:
            rec = SignedConsentRecord.model_validate_json(record_json)
            req = CloneRequest.model_validate_json(request_json)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid consent record or clone request JSON: {exc}") from exc
        cand_audio, sr = load_audio(await _read_bounded(file), target_sr=16000)
        return consent_guard.authorize_generation(
            rec,
            req,
            candidate_reference_audio=cand_audio,
            sr=sr,
            consumer_id=consumer_id,
            provider=provider,
            application=application,
        ).model_dump(mode="json")

    @app.post("/api/consent/revoke")
    def consent_revoke(
        req: RevokeReq,
        caller_id: str = Depends(require_permission("consent_revoke", "consent_revoke")),
    ) -> dict[str, object]:
        evt = consent_guard.revoke_consent(req.consent_id, req.reason, revoked_by=caller_id)
        return {"status": "revoked", **evt}

    @app.post("/api/consent/acknowledge-revocation")
    def consent_acknowledge_revocation(
        req: AckRevocationReq,
        auth_consumer_id: str = Depends(require_consumer_principal("consent_ack_rev")),
    ) -> dict[str, object]:
        try:
            return consent_guard.acknowledge_revocation(
                req.consent_id,
                req.consumer_id,
                authenticated_consumer_id=auth_consumer_id,
                revocation_event_id=req.revocation_event_id,
                receipt_signature=req.receipt_signature,
                receipt_timestamp_utc=req.receipt_timestamp_utc,
                ack_id=req.ack_id,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            msg = str(exc)
            code = 409 if "REVOCATION_ACK_ALREADY_RECORDED" in msg else 400
            raise HTTPException(status_code=code, detail=msg) from exc

    @app.get("/api/consent/{consent_id}/evidence")
    def consent_export_evidence(
        consent_id: str,
        _caller: str = Depends(require_permission("read_revocations", "consent_evidence")),
    ) -> dict[str, object]:
        return consent_guard.export_consent_evidence(consent_id)

    @app.delete("/api/consent/{consent_id}/biometric")
    def consent_delete_biometric(
        consent_id: str,
        caller_id: str = Depends(require_permission("consent_revoke", "consent_delete_bio")),
    ) -> dict[str, object]:
        existed = consent_guard.delete_biometric_data(consent_id, deleted_by=caller_id)
        return {"consent_id": consent_id, "biometric_deleted": True, "existed": existed}

    @app.get("/api/consent/revocations")
    def consent_revocations(
        _caller: str = Depends(require_permission("read_revocations", "consent_revocations")),
    ) -> list[dict[str, str]]:
        return consent_guard.export_revocation_list()

    app.state.consent_guard = consent_guard
    app.state.analyzer = analyzer
    app.state.signer_registry = registry
    return app


def create_sim_app() -> FastAPI:
    """Isolated Simulation & Demo FastAPI App for VoiceForensics (never mounted in production)."""
    sim = FastAPI(title="VoiceForensics Simulation Sandbox API", version="5.9.0")
    _register_exception_handlers(sim)
    analyzer = VoiceForensicAnalyzer()
    launder_lab = ProvenanceLaunderingLab()
    silence_guard = SilenceHallucinationGuard()
    traffic_lab = TrafficSideChannelLab()
    sim_consent = ConsentGuard()

    @sim.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return WEB_INDEX.read_text(encoding="utf-8")

    @sim.get("/health")
    def sim_health() -> dict[str, str]:
        return {"status": "ok", "service": "voiceforensics-sim", "version": "5.9.0"}

    @sim.post("/api/sim/forensics/demo")
    def sim_forensics_demo(mode: str = "spliced_hybrid") -> dict[str, object]:
        sr = 16000
        if mode == "natural_pstn":
            audio = apply_g711_ulaw_8khz(generate_natural_like_speech(3.0, sr, seed=3), sr)
        elif mode == "synthetic":
            audio = generate_synthetic_like_speech(3.0, sr, seed=4)
        else:
            nat = generate_natural_like_speech(2.0, sr, seed=1)
            syn = generate_synthetic_like_speech(1.6, sr, seed=2)
            audio, _ = splice_audio(nat, syn, insert_at_s=1.5, sr=sr)
        return analyzer.analyze(audio, sr).model_dump(mode="json")

    @sim.post("/api/sim/forensics/unknown-generator")
    def sim_unknown_generator() -> dict[str, object]:
        return analyzer.evaluate_unknown_generator().model_dump(mode="json")

    @sim.post("/api/sim/provenance/launder-demo")
    def sim_launder_demo() -> dict[str, object]:
        return launder_lab.run_benchmark(use_whisper=False, use_edge_tts=False).model_dump(mode="json")

    @sim.post("/api/sim/silence/inspect")
    def sim_silence_inspect(req: SilenceInspectReq) -> dict[str, object]:
        audio = generate_silence_exploit_audio(profile=req.profile, duration_s=3.5, sr=16000)
        return silence_guard.inspect(
            audio, 16000, req.hallucinated_text, no_speech_prob=req.no_speech_prob
        ).model_dump(mode="json")

    @sim.post("/api/sim/sidechannel/run")
    def sim_sidechannel_run() -> dict[str, object]:
        return traffic_lab.run_benchmark(traces_per_class=25).model_dump(mode="json")

    @sim.post("/api/sim/consent/demo")
    def sim_consent_demo() -> dict[str, object]:
        return sim_consent.run_lifecycle_demo().model_dump(mode="json")

    return sim


app = create_app()
sim_app = create_sim_app()
