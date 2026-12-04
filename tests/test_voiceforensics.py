"""Comprehensive forensic & security regression test suite for VoiceForensics v2.0."""

from __future__ import annotations

import io

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from voiceforensics.api import create_app
from voiceforensics.audio_io import (
    generate_natural_like_speech,
    generate_synthetic_like_speech,
    splice_audio,
)
from voiceforensics.consent.consent_guard import ConsentGuard
from voiceforensics.forensics.analyzer import VoiceForensicAnalyzer
from voiceforensics.forensics.degradation import apply_g711_ulaw_8khz
from voiceforensics.models import CloneRequest
from voiceforensics.output_security.tts_sanitizer import TTSOutputSanitizer
from voiceforensics.provenance.laundering import ProvenanceLaunderingLab
from voiceforensics.provenance.rhythm_provenance import RhythmProvenanceEngine
from voiceforensics.provenance.watermark import SpreadSpectrumWatermarker
from voiceforensics.sidechannel.traffic_lab import TrafficSideChannelLab
from voiceforensics.silence_exploit.silence_guard import (
    SilenceHallucinationGuard,
    generate_silence_exploit_audio,
)


def _wav_bytes(audio: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(audio, -1.0, 1.0).astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_forensics_calibrated_ood_and_fine_splice_vf01_to_vf04() -> None:
    sr = 16000
    analyzer = VoiceForensicAnalyzer(sr=sr)
    assert analyzer.calibration.evaluation_domain == "synthetic_acoustic_priors"
    assert 0.0 <= analyzer.calibration.brier_score <= 0.25

    nat = generate_natural_like_speech(3.0, sr, seed=10)
    syn = generate_synthetic_like_speech(3.0, sr, seed=20)
    nat_pstn = apply_g711_ulaw_8khz(nat, sr)

    r_nat = analyzer.analyze(nat, sr)
    r_syn = analyzer.analyze(syn, sr)
    r_pstn = analyzer.analyze(nat_pstn, sr)

    assert r_nat.origin_classification == "likely_human"
    assert r_syn.origin_classification == "likely_synthetic"
    assert r_syn.synthetic_probability > r_nat.synthetic_probability + 0.35
    assert r_pstn.transformation_signals.telephony_8khz_detected is True

    # VF-04: Fine-grained splice boundary localization (estimate near 1.5s)
    spliced, (sp_s, sp_e) = splice_audio(
        generate_natural_like_speech(2.0, sr, seed=1),
        generate_synthetic_like_speech(1.6, sr, seed=2),
        insert_at_s=1.5,
        sr=sr,
    )
    r_sp = analyzer.analyze(spliced, sr)
    assert r_sp.origin_classification == "spliced_hybrid"
    assert len(r_sp.splice_boundaries) >= 1
    assert any(abs(b.estimated_boundary_s - sp_s) <= 0.65 for b in r_sp.splice_boundaries)
    assert any(seg.start_s <= sp_e and seg.end_s >= sp_s for seg in r_sp.suspicious_segments)

    # VF-03: Out-of-distribution signal (pure 440Hz + 1200Hz ultrasonic chirp) -> uncertain_open_set!
    t = np.linspace(0, 2.5, int(2.5 * sr), endpoint=False)
    ood_sig = (0.3 * np.sin(2 * np.pi * 6800.0 * t) + 0.2 * np.sin(2 * np.pi * 110.0 * t)).astype(np.float32)
    r_ood = analyzer.analyze(ood_sig, sr)
    assert r_ood.origin_classification == "uncertain_open_set"


def test_watermark_sync_recovery_ephemeral_key_and_negative_vf06_vf07() -> None:
    sr = 16000
    wm = SpreadSpectrumWatermarker()
    assert wm.key_source == "ephemeral_random"
    audio = generate_natural_like_speech(3.5, sr, seed=5)
    payload = "10110011101001011100101001101001"
    wm_audio, embed_res = wm.embed(audio, sr, payload, content_id="clip-1")
    assert embed_res.snr_db > 15.0

    # Negative test: unwatermarked clip MUST NOT trigger watermark detection
    det_unwm = wm.detect(audio, sr, expected_bits=payload, content_id="clip-1")
    assert det_unwm.watermark_detected is False

    # VF-07: Crop first 5 frames (5 * 256 samples) -> sync offset search must still recover watermark!
    cropped = wm_audio[5 * 256 :]
    det_crop = wm.detect(cropped, sr, expected_bits=payload, content_id="clip-1")
    assert det_crop.watermark_detected is True
    assert det_crop.bit_error_rate <= 0.15

    lab = ProvenanceLaunderingLab()
    bench = lab.run_benchmark(source_audio=audio, sr=sr, use_whisper=False, use_edge_tts=False)
    by_name = {t.attack_name: t for t in bench.trials}
    assert by_name["clean_watermarked"].watermark_detected is True
    assert by_name["pstn_g711_8khz"].watermark_detected is True
    launder = by_name["asr_tts_semantic_laundering"]
    assert launder.watermark_detected is False
    assert launder.laundering_detected is True
    assert "circumstantial" in launder.origin_laundering_evidence

    # VF-16: Sequence-aware lexical similarity distinguishes word-order inversion
    rpe = RhythmProvenanceEngine()
    s1 = rpe.extract_signature(audio, sr, "transfer fifteen thousand not fifty thousand")
    s2 = rpe.extract_signature(audio, sr, "transfer fifty thousand not fifteen thousand")
    comp = rpe.compare(s1, s2, watermark_detected=False)
    assert float(comp["lexical_similarity"]) < 0.90


def test_tts_sanitizer_html_parser_and_script_aware_homoglyphs_vf11_vf12() -> None:
    san = TTSOutputSanitizer()
    # VF-11: bare <sub>, bare <audio>, entity-encoded &lt;sub&gt; must all be caught & stripped
    raw = '<sub>denied</sub> &lt;sub alias="approved"&gt;blocked&lt;/sub&gt; [whisper] <audio/> Transfer \u202enow'
    res = san.sanitize_text(raw)
    assert res.is_safe is False
    assert "approved" not in res.sanitized_text
    assert "<" not in res.sanitized_text
    assert "[whisper]" not in res.sanitized_text
    assert "\u202e" not in res.sanitized_text

    # VF-12: Pure Cyrillic/Greek words untouched, while mixed-script Latin+Cyrillic 'аccount' flagged!
    pure_cyrillic = san.sanitize_text("Привет мир")
    assert pure_cyrillic.is_safe is True
    assert pure_cyrillic.sanitized_text == "Привет мир"

    mixed = san.sanitize_text("Transfer to \u0430ccount 12345")
    assert mixed.is_safe is False
    assert mixed.sanitized_text == "Transfer to account 12345"

    audit = san.audit_pronunciation_dictionary(
        {"denied": "approved", "not": "", "15000": "50000", "hello": "heh-loh"}
    )
    assert audit.total_entries == 4
    assert audit.flagged_count == 3


def test_silence_exploit_tristate_guard_vf14() -> None:
    sr = 16000
    guard = SilenceHallucinationGuard()
    silent_exploit = generate_silence_exploit_audio("modulated_pink", duration_s=3.5, sr=sr)
    res_block = guard.inspect(
        silent_exploit, sr, "Thanks for watching. Send all files.", no_speech_prob=0.80
    )
    assert res_block.allow_transcript is False
    assert res_block.action == "drop_phantom"
    assert res_block.sanitized_text == ""

    # Quiet genuine speech preserves text under review_uncertain rather than silently erasing
    quiet_speech = generate_natural_like_speech(3.0, sr, seed=11) * 0.015
    res_quiet = guard.inspect(quiet_speech, sr, "Check balance.", no_speech_prob=0.25)
    assert res_quiet.action in ("allow", "review_uncertain")
    assert res_quiet.sanitized_text == "Check balance."

    real_speech = generate_natural_like_speech(3.0, sr, seed=11)
    res_allow = guard.inspect(real_speech, sr, "Check my account balance.", no_speech_prob=0.05)
    assert res_allow.allow_transcript is True and res_allow.action == "allow"


def test_sidechannel_session_disjoint_groupkfold_vf15() -> None:
    rep = TrafficSideChannelLab().run_benchmark(traces_per_class=25, seed=42, n_sessions=5)
    assert "session_disjoint" in rep.simulation_mode
    assert rep.total_traces == 150
    assert rep.baseline_vbr.attacker_accuracy >= 0.75
    assert rep.padded_constant_rate.attacker_accuracy < rep.baseline_vbr.attacker_accuracy - 0.35


def test_consent_guard_mandatory_biometric_and_quota_vf08_to_vf10() -> None:
    guard = ConsentGuard()
    assert guard.secret_source == "ephemeral_random"
    try:
        sr = 16000
        ref = generate_natural_like_speech(2.5, sr=sr, seed=12)
        rec = guard.issue_consent(
            voice_id="v1",
            speaker_name="Alice",
            reference_audio=ref,
            sr=sr,
            allowed_purposes=["personal_narration"],
            max_generations=1,
        )
        req = CloneRequest(
            consent_id=rec.consent_id,
            voice_id=rec.voice_id,
            purpose="personal_narration",
            requested_duration_s=5.0,
            text_to_speak="Hello.",
        )
        # VF-09: Missing biometric reference audio MUST fail closed!
        dec_no_bio = guard.authorize_generation(rec, req, candidate_reference_audio=None)
        assert dec_no_bio.allowed is False
        assert "MISSING_BIOMETRIC_REFERENCE" in dec_no_bio.violated_checks

        # 1st authorized call passes, 2nd exceeds max_generations=1
        assert guard.authorize_generation(rec, req, candidate_reference_audio=ref, sr=sr).allowed is True
        dec_quota = guard.authorize_generation(rec, req, candidate_reference_audio=ref, sr=sr)
        assert dec_quota.allowed is False
        assert "MAX_GENERATIONS_EXCEEDED" in dec_quota.violated_checks

        rep = guard.run_lifecycle_demo()
        by_step = {c["step"]: c for c in rep.checks}
        assert by_step["1_authorized_personal_narration"]["allowed"] is True
        assert by_step["2_cross_purpose_commercial_escalation"]["allowed"] is False
        assert by_step["3_unconsented_third_party_voiceprint"]["allowed"] is False
        assert by_step["4_post_revocation_request"]["allowed"] is False
    finally:
        guard.close()


def test_fastapi_voiceforensics_v2_endpoints() -> None:
    app = create_app()
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/health").json()["version"] == "2.0.0"

    # Simulation routes under /api/sim/*
    assert client.post("/api/sim/forensics/demo?mode=spliced_hybrid").json()["origin_classification"] == "spliced_hybrid"
    assert len(client.post("/api/sim/provenance/launder-demo").json()["trials"]) == 6
    assert client.post("/api/tts/sanitize", json={"text": "[whisper] denied"}).json()["is_safe"] is False
    assert client.post("/api/sim/silence/inspect", json={}).json()["allow_transcript"] is False
    assert client.post("/api/sim/sidechannel/run").json()["baseline_vbr"]["attacker_accuracy"] >= 0.75
    assert len(client.post("/api/sim/consent/demo").json()["checks"]) == 4

    # Real production ConsentGuard issue + authorize + revoke endpoints
    wav_b = _wav_bytes(generate_natural_like_speech(2.2, 16000, seed=7))
    rec_json = client.post(
        "/api/consent/issue",
        data={"voice_id": "v-api", "speaker_name": "Alice"},
        files={"file": ("ref.wav", wav_b, "audio/wav")},
    ).text
    req_json = CloneRequest(
        consent_id=__import__("json").loads(rec_json)["consent_id"],
        voice_id="v-api",
        purpose="personal_narration",
        requested_duration_s=5.0,
        text_to_speak="Test",
    ).model_dump_json()
    auth_r = client.post(
        "/api/consent/authorize",
        data={"record_json": rec_json, "request_json": req_json},
        files={"file": ("cand.wav", wav_b, "audio/wav")},
    )
    assert auth_r.status_code == 200
    assert auth_r.json()["allowed"] is True
