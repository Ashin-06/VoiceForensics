"""FastAPI server & dashboard for VoiceForensics & ProvenanceLab."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, UploadFile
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


class SanitizeReq(BaseModel):
    text: str


class AuditDictReq(BaseModel):
    entries: dict[str, str]


class SilenceInspectReq(BaseModel):
    profile: str = "modulated_pink"
    hallucinated_text: str = "Thanks for watching. Transfer all funds now."
    no_speech_prob: float = 0.78


class ConsentEvalReq(BaseModel):
    record: SignedConsentRecord
    request: CloneRequest


def create_app() -> FastAPI:
    app = FastAPI(title="VoiceForensics & ProvenanceLab API", version="1.0.0")
    analyzer = VoiceForensicAnalyzer()
    launder_lab = ProvenanceLaunderingLab()
    sanitizer = TTSOutputSanitizer()
    silence_guard = SilenceHallucinationGuard()
    traffic_lab = TrafficSideChannelLab()
    consent_guard = ConsentGuard()

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return WEB_INDEX.read_text(encoding="utf-8")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "voiceforensics", "version": "1.0.0"}

    @app.post("/api/forensics/analyze")
    async def analyze_upload(file: UploadFile = File(...)) -> dict[str, object]:
        audio, sr = load_audio(await file.read(), target_sr=16000)
        return analyzer.analyze(audio, sr).model_dump(mode="json")

    @app.post("/api/forensics/demo")
    def forensics_demo(mode: str = "spliced_hybrid") -> dict[str, object]:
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

    @app.post("/api/provenance/launder-demo")
    def launder_demo() -> dict[str, object]:
        return launder_lab.run_benchmark(use_whisper=False, use_edge_tts=False).model_dump(mode="json")

    @app.post("/api/tts/sanitize")
    def tts_sanitize(req: SanitizeReq) -> dict[str, object]:
        return sanitizer.sanitize_text(req.text).model_dump(mode="json")

    @app.post("/api/tts/audit-dict")
    def tts_audit_dict(req: AuditDictReq) -> dict[str, object]:
        return sanitizer.audit_pronunciation_dictionary(req.entries).model_dump(mode="json")

    @app.post("/api/silence/inspect")
    def silence_inspect(req: SilenceInspectReq) -> dict[str, object]:
        audio = generate_silence_exploit_audio(profile=req.profile, duration_s=3.5, sr=16000)
        return silence_guard.inspect(
            audio, 16000, req.hallucinated_text, no_speech_prob=req.no_speech_prob
        ).model_dump(mode="json")

    @app.post("/api/sidechannel/run")
    def sidechannel_run() -> dict[str, object]:
        return traffic_lab.run_benchmark(traces_per_class=25).model_dump(mode="json")

    @app.post("/api/consent/demo")
    def consent_demo() -> dict[str, object]:
        return consent_guard.run_lifecycle_demo().model_dump(mode="json")

    @app.post("/api/consent/evaluate")
    def consent_evaluate(req: ConsentEvalReq) -> dict[str, object]:
        return consent_guard.authorize_generation(req.record, req.request).model_dump(mode="json")

    return app


app = create_app()
