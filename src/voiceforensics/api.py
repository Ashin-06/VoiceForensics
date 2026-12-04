"""FastAPI server & dashboard for VoiceForensics & ProvenanceLab v2.0 (production vs /api/sim)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from voiceforensics.audio_io import (
    generate_natural_like_speech,
    generate_synthetic_like_speech,
    load_audio,
    splice_audio,
)
from voiceforensics.consent.consent_guard import ConsentGuard
from voiceforensics.forensics.analyzer import VoiceForensicAnalyzer
from voiceforensics.forensics.degradation import apply_g711_ulaw_8khz
from voiceforensics.models import CloneRequest, SignedConsentRecord
from voiceforensics.output_security.tts_sanitizer import TTSOutputSanitizer
from voiceforensics.provenance.laundering import ProvenanceLaunderingLab
from voiceforensics.sidechannel.traffic_lab import TrafficSideChannelLab
from voiceforensics.silence_exploit.silence_guard import (
    SilenceHallucinationGuard,
    generate_silence_exploit_audio,
)

WEB_INDEX = Path(__file__).parent / "web" / "index.html"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB


class SanitizeReq(BaseModel):
    text: str
    provider_dialect: str = "generic"


class AuditDictReq(BaseModel):
    entries: dict[str, str]


class SilenceInspectReq(BaseModel):
    profile: str = "modulated_pink"
    hallucinated_text: str = "Thanks for watching. Transfer all funds now."
    no_speech_prob: float = 0.78


class RevokeReq(BaseModel):
    consent_id: str
    reason: str = "user_revoked"


def create_app() -> FastAPI:
    app = FastAPI(title="VoiceForensics & ProvenanceLab API", version="3.0.0")
    analyzer = VoiceForensicAnalyzer()
    launder_lab = ProvenanceLaunderingLab()
    sanitizer = TTSOutputSanitizer()
    silence_guard = SilenceHallucinationGuard()
    traffic_lab = TrafficSideChannelLab()
    consent_guard = ConsentGuard()

    async def _read_bounded(upload: UploadFile) -> bytes:
        data = await upload.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"Audio upload exceeds {MAX_UPLOAD_BYTES} bytes.")
        return data

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return WEB_INDEX.read_text(encoding="utf-8")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "voiceforensics", "version": "3.0.0"}

    # --- PRODUCTION ENDPOINTS (Real Audio Inputs & Mandatory Biometrics) ---

    @app.post("/api/forensics/analyze")
    async def analyze_upload(file: UploadFile = File(...)) -> dict[str, object]:
        audio, sr = load_audio(await _read_bounded(file), target_sr=16000)
        return analyzer.analyze(audio, sr).model_dump(mode="json")

    @app.post("/api/silence/analyze")
    async def silence_analyze_upload(file: UploadFile = File(...)) -> list[dict[str, object]]:
        """Run real faster-whisper over uploaded audio and inspect segments with SilenceHallucinationGuard."""
        audio, sr = load_audio(await _read_bounded(file), target_sr=16000)
        return [r.model_dump(mode="json") for r in silence_guard.inspect_audio_with_asr(audio, sr)]

    @app.post("/api/tts/sanitize")
    def tts_sanitize(req: SanitizeReq) -> dict[str, object]:
        return sanitizer.sanitize_text(req.text, provider_dialect=req.provider_dialect).model_dump(mode="json")

    @app.post("/api/tts/audit-dict")
    def tts_audit_dict(req: AuditDictReq) -> dict[str, object]:
        return sanitizer.audit_pronunciation_dictionary(req.entries).model_dump(mode="json")

    @app.post("/api/consent/issue")
    async def consent_issue(
        voice_id: str = Form(...),
        speaker_name: str = Form(...),
        allowed_purposes_json: str = Form('["personal_narration"]'),
        commercial_allowed: bool = Form(False),
        max_duration_s: float = Form(30.0),
        file: UploadFile = File(...),
    ) -> dict[str, object]:
        audio, sr = load_audio(await _read_bounded(file), target_sr=16000)
        purposes = json.loads(allowed_purposes_json)
        rec = consent_guard.issue_consent(
            voice_id=voice_id,
            speaker_name=speaker_name,
            reference_audio=audio,
            sr=sr,
            allowed_purposes=purposes,
            commercial_allowed=commercial_allowed,
            max_duration_s=max_duration_s,
        )
        return rec.model_dump(mode="json")

    @app.post("/api/consent/authorize")
    async def consent_authorize(
        record_json: str = Form(...),
        request_json: str = Form(...),
        file: UploadFile = File(...),
    ) -> dict[str, object]:
        """Production authorization endpoint requiring actual candidate reference audio (VF-09)."""
        rec = SignedConsentRecord.model_validate_json(record_json)
        req = CloneRequest.model_validate_json(request_json)
        cand_audio, sr = load_audio(await _read_bounded(file), target_sr=16000)
        return consent_guard.authorize_generation(rec, req, candidate_reference_audio=cand_audio, sr=sr).model_dump(mode="json")

    @app.post("/api/consent/revoke")
    def consent_revoke(req: RevokeReq) -> dict[str, object]:
        evt = consent_guard.revoke_consent(req.consent_id, req.reason)
        return {"status": "revoked", **evt}

    @app.get("/api/consent/revocations")
    def consent_revocations() -> list[dict[str, str]]:
        return consent_guard.export_revocation_list()

    # --- SIMULATION / DEMO ENDPOINTS (Clearly Separated under /api/sim/*) ---

    @app.post("/api/sim/forensics/unknown-generator")
    def sim_unknown_generator() -> dict[str, object]:
        return analyzer.evaluate_unknown_generator().model_dump(mode="json")

    @app.post("/api/sim/forensics/demo")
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

    @app.post("/api/sim/provenance/launder-demo")
    def sim_launder_demo() -> dict[str, object]:
        return launder_lab.run_benchmark(use_whisper=False, use_edge_tts=False).model_dump(mode="json")

    @app.post("/api/sim/silence/inspect")
    def sim_silence_inspect(req: SilenceInspectReq) -> dict[str, object]:
        audio = generate_silence_exploit_audio(profile=req.profile, duration_s=3.5, sr=16000)
        return silence_guard.inspect(
            audio, 16000, req.hallucinated_text, no_speech_prob=req.no_speech_prob
        ).model_dump(mode="json")

    @app.post("/api/sim/sidechannel/run")
    def sim_sidechannel_run() -> dict[str, object]:
        return traffic_lab.run_benchmark(traces_per_class=25).model_dump(mode="json")

    @app.post("/api/sim/consent/demo")
    def sim_consent_demo() -> dict[str, object]:
        return consent_guard.run_lifecycle_demo().model_dump(mode="json")

    return app


app = create_app()
