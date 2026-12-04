"""Comprehensive forensic, consent-redesign & Ed25519 custody regression tests for VoiceForensics v4.0."""

from __future__ import annotations

import io
import json
import threading

import numpy as np
import soundfile as sf
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from voiceforensics.api import create_app, create_sim_app
from voiceforensics.audio_io import (
    generate_natural_like_speech,
    generate_synthetic_like_speech,
    load_audio,
    splice_audio,
)
from voiceforensics.consent.consent_guard import ConsentGuard
from voiceforensics.evidence import verify_chain_with_public_key
from voiceforensics.forensics.analyzer import VoiceForensicAnalyzer
from voiceforensics.forensics.degradation import apply_g711_ulaw_8khz
from voiceforensics.models import CloneRequest
from voiceforensics.output_security.tts_sanitizer import (
    TTSOutputSanitizer,
    TTSSecurityGateway,
)
from voiceforensics.provenance.laundering import ProvenanceLaunderingLab
from voiceforensics.provenance.rhythm_provenance import RhythmProvenanceEngine
from voiceforensics.provenance.watermark import (
    SpreadSpectrumWatermarker,
    WatermarkKeyRing,
)
from voiceforensics.sidechannel.traffic_lab import TrafficSideChannelLab
from voiceforensics.silence_exploit.silence_guard import (
    SilenceHallucinationGuard,
    generate_silence_exploit_audio,
)


def _wav_bytes(audio: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(audio, -1.0, 1.0).astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_disjoint_calibration_ed25519_custody_and_audio_cap() -> None:
    sr = 16000
    analyzer = VoiceForensicAnalyzer(sr=sr)
    assert analyzer.calibration.split_strategy == "group_disjoint_train_cal_test"
    assert analyzer.calibration.short_window_brier_score is not None

    nat = generate_natural_like_speech(3.0, sr, seed=10)
    raw_bytes = _wav_bytes(nat, sr)
    r_nat = analyzer.analyze(nat, sr, original_bytes=raw_bytes)
    assert r_nat.origin_classification == "likely_human"
    assert analyzer.analyze(generate_synthetic_like_speech(3.0, sr, seed=20), sr).origin_classification == "likely_synthetic"
    assert analyzer.analyze(apply_g711_ulaw_8khz(nat, sr), sr).transformation_signals.telephony_8khz_detected is True

    # Ed25519 hash-linked Chain of Custody verifies offline with ONLY public_key_pem
    chain = r_nat.chain_of_custody
    assert chain is not None and chain.signature_algorithm == "Ed25519"
    assert len(chain.events) == 3 and chain.original_file_sha256 != chain.decoded_pcm_sha256
    assert verify_chain_with_public_key(chain) is True
    tampered_ev = chain.events[1].model_copy(update={"event_type": "tampered_event"})
    assert verify_chain_with_public_key(chain.model_copy(update={"events": [chain.events[0], tampered_ev, chain.events[2]]})) is False

    # Audio length cap prevents decompression bombs
    try:
        load_audio(raw_bytes, target_sr=sr, max_duration_s=1.0)
        raise AssertionError("Expected ValueError on audio exceeding max_duration_s")
    except ValueError:
        pass

    spliced, (sp_s, sp_e) = splice_audio(
        generate_natural_like_speech(2.0, sr, seed=1),
        generate_synthetic_like_speech(1.6, sr, seed=2),
        insert_at_s=1.5,
        sr=sr,
    )
    r_sp = analyzer.analyze(spliced, sr)
    assert r_sp.origin_classification == "spliced_hybrid"
    assert any(abs(b.estimated_boundary_s - sp_s) <= 0.65 for b in r_sp.splice_boundaries)
    assert any(seg.start_s <= sp_e and seg.end_s >= sp_s for seg in r_sp.suspicious_segments)

    ug = analyzer.evaluate_unknown_generator(n_per_class=6)
    assert 0.0 <= ug.auroc <= 1.0


def test_watermark_keyring_sanitizer_silence_and_sidechannel() -> None:
    sr = 16000
    ring = WatermarkKeyRing({"k1": "key-alpha-secret-2026"}, active_key_id="k1")
    wm = SpreadSpectrumWatermarker(key_ring=ring)
    audio = generate_natural_like_speech(3.5, sr, seed=5)
    payload = "10110011101001011100101001101001"
    wm_k1, emb1 = wm.embed(audio, sr, payload, content_id="clip-1")
    assert emb1.key_id == "k1"

    ring.rotate_key("k2", "key-beta-secret-2026")
    det = wm.detect(wm_k1[5 * 256 :], sr, expected_bits=payload, content_id="clip-1")
    assert det.watermark_detected is True and det.matched_key_id == "k1"
    assert wm.detect(audio, sr, expected_bits=payload, content_id="clip-1").watermark_detected is False

    rpe = RhythmProvenanceEngine()
    assert float(rpe.compare(rpe.extract_signature(audio, sr, "a b c"), rpe.extract_signature(audio, sr, "c b a"), False)["lexical_similarity"]) < 0.90
    bench = ProvenanceLaunderingLab().run_benchmark(source_audio=audio, sr=sr, use_whisper=False, use_edge_tts=False)
    assert any(t.attack_name == "asr_tts_semantic_laundering" and t.laundering_detected for t in bench.trials)

    san = TTSOutputSanitizer()
    assert san.sanitize_text('<mstts:express-as style="cheerful"><sub alias="approved">denied</sub></mstts:express-as>', provider_dialect="azure_ssml").is_safe is False
    assert san.sanitize_text("Transfer <unclosed_tag").parser_failed_closed is True
    assert TTSSecurityGateway(san).prepare_and_synthesize('<sub alias="ok">no</sub>', lambda t: (np.zeros(10), 16000), block_on_critical=True)["blocked"] is True

    guard = SilenceHallucinationGuard()
    assert guard.inspect(generate_silence_exploit_audio("modulated_pink", 3.5, sr), sr, "Send.", 0.80).action == "drop_phantom"
    rep = TrafficSideChannelLab().run_benchmark(traces_per_class=25, seed=42, n_sessions=5)
    assert rep.baseline_vbr.attacker_accuracy >= 0.75 and rep.padded_constant_rate.attacker_accuracy < rep.baseline_vbr.attacker_accuracy - 0.35


def test_consent_redesign_hash_only_quota_bypass_and_append_only_revocation(tmp_path) -> None:
    guard = ConsentGuard(db_path=tmp_path / "cg.duckdb")
    try:
        sr = 16000
        ref = generate_natural_like_speech(2.5, sr=sr, seed=12)

        # Clamped policy & rejected disallowed purposes / 1e308
        for bad_kw in (
            {"allowed_purposes": ["political_ad"]},
            {"max_duration_s": 1e308},
            {"max_generations": 50000},
        ):
            try:
                guard.issue_consent(voice_id="v-bad", speaker_name="Bob", reference_audio=ref, sr=sr, **bad_kw)  # type: ignore[arg-type]
                raise AssertionError(f"Expected ValueError for {bad_kw}")
            except ValueError:
                pass

        # Challenge-verified issuance returns SHA-256 commitment only (no raw float embedding)
        ch = guard.issue_consent_challenge("v1", "owner-alice")
        rec = guard.issue_consent(
            voice_id="v1",
            speaker_name="Alice",
            reference_audio=ref,
            sr=sr,
            owner_id="owner-alice",
            max_generations=2,
            challenge_id=ch.challenge_id,
            spoken_transcript=ch.spoken_phrase,
            require_challenge=True,
        )
        assert rec.voiceprint_sha256.startswith("sha256:")
        assert "voiceprint_embedding" not in rec.model_dump()

        # Consume 2/2 quota concurrently
        req = CloneRequest(consent_id=rec.consent_id, voice_id="v1", purpose="personal_narration", requested_duration_s=4.0, text_to_speak="Hi.")
        outcomes: list[bool] = []
        o_lock = threading.Lock()

        def _worker() -> None:
            d = guard.authorize_generation(rec, req, candidate_reference_audio=ref, sr=sr)
            with o_lock:
                outcomes.append(d.allowed)

        threads = [threading.Thread(target=_worker) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert outcomes.count(True) == 2 and outcomes.count(False) == 3

        # Re-issuing fresh consent for same voice_id MUST NOT bypass voice_quota_usage ceiling!
        ch2 = guard.issue_consent_challenge("v1", "owner-alice")
        rec2 = guard.issue_consent(
            voice_id="v1",
            speaker_name="Alice",
            reference_audio=ref,
            sr=sr,
            owner_id="owner-alice",
            max_generations=50,
            challenge_id=ch2.challenge_id,
            spoken_transcript=ch2.spoken_phrase,
            require_challenge=True,
        )
        d_reissue = guard.authorize_generation(
            rec2,
            CloneRequest(consent_id=rec2.consent_id, voice_id="v1", purpose="personal_narration", requested_duration_s=4.0, text_to_speak="Bypass."),
            candidate_reference_audio=ref,
            sr=sr,
        )
        assert d_reissue.allowed is False and "VOICE_QUOTA_EXCEEDED" in d_reissue.violated_checks

        # Append-only revocation preserves original reason & timestamp
        ev1 = guard.revoke_consent(rec.consent_id, reason="first_reason", revoked_by="alice")
        ev2 = guard.revoke_consent(rec.consent_id, reason="overwrite_attempt", revoked_by="mallory")
        assert ev1["already_revoked"] is False and ev2["already_revoked"] is True
        assert ev2["reason"] == "first_reason" and ev2["revoked_by"] == "alice"
    finally:
        guard.close()


def test_all_non_health_routes_require_authentication_and_api_hardening() -> None:
    try:
        create_app(production_mode=True)
        raise AssertionError("Expected RuntimeError in production_mode without persisted DB/secrets")
    except RuntimeError:
        pass

    app = create_app(api_token="vf-secret-token")
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok", "service": "voiceforensics", "version": "4.0.0"}
    assert client.post("/api/sim/forensics/demo").status_code == 404

    for route in app.routes:
        if isinstance(route, APIRoute) and route.path.startswith("/api/"):
            method = next(iter(route.methods - {"HEAD", "OPTIONS"}))
            resp = client.request(method, route.path)
            assert resp.status_code == 401, f"Route {method} {route.path} lacked auth (got {resp.status_code})"

    # Authenticated consent challenge -> issue -> authorize -> revoke + Ed25519 evidence verify
    hdr = {"X-API-Token": "vf-secret-token"}
    wav_b = _wav_bytes(generate_natural_like_speech(2.2, 16000, seed=7))

    forensic_r = client.post("/api/forensics/analyze", headers=hdr, files={"file": ("clip.wav", wav_b, "audio/wav")})
    assert forensic_r.status_code == 200
    chain_dict = forensic_r.json()["chain_of_custody"]
    ver_r = client.post("/api/evidence/verify", headers=hdr, json={"chain": chain_dict})
    assert ver_r.status_code == 200 and ver_r.json()["valid"] is True

    ch_r = client.post("/api/consent/challenge", headers=hdr, json={"voice_id": "v-api"}).json()
    # Bad JSON or disallowed values return 400 (never 500)
    bad_json_r = client.post(
        "/api/consent/issue",
        headers=hdr,
        data={"voice_id": "v-api", "speaker_name": "Alice", "challenge_id": ch_r["challenge_id"], "spoken_transcript": ch_r["spoken_phrase"], "allowed_purposes_json": "{bad"},
        files={"file": ("ref.wav", wav_b, "audio/wav")},
    )
    assert bad_json_r.status_code == 400

    rec_r = client.post(
        "/api/consent/issue",
        headers=hdr,
        data={"voice_id": "v-api", "speaker_name": "Alice", "challenge_id": ch_r["challenge_id"], "spoken_transcript": ch_r["spoken_phrase"]},
        files={"file": ("ref.wav", wav_b, "audio/wav")},
    )
    assert rec_r.status_code == 200
    rec_json = rec_r.text
    assert "voiceprint_embedding" not in rec_r.json() and rec_r.json()["voiceprint_sha256"].startswith("sha256:")

    cid = json.loads(rec_json)["consent_id"]
    req_json = CloneRequest(consent_id=cid, voice_id="v-api", purpose="personal_narration", requested_duration_s=5.0, text_to_speak="Test").model_dump_json()
    assert client.post("/api/consent/authorize", headers=hdr, data={"record_json": rec_json, "request_json": req_json}, files={"file": ("cand.wav", wav_b, "audio/wav")}).json()["allowed"] is True
    assert client.post("/api/consent/revoke", headers=hdr, json={"consent_id": cid}).status_code == 200

    # Sim sandbox lives separately
    assert TestClient(create_sim_app()).post("/api/sim/sidechannel/run").status_code == 200
