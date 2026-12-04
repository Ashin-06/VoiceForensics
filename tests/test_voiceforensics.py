"""Comprehensive forensic, TrustedSignerRegistry, AES-GCM biometrics & server-verified consent tests for VoiceForensics v5.0."""

from __future__ import annotations

import io
import json
import threading

import duckdb
import numpy as np
import soundfile as sf
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from voiceforensics.api import create_app, create_sim_app
from voiceforensics.audio_io import (
    generate_natural_like_speech,
    generate_synthetic_like_speech,
    load_audio,
)
from voiceforensics.consent.consent_guard import ConsentGuard
from voiceforensics.evidence import (
    TrustedSignerRegistry,
    VoiceEvidencePackager,
    verify_chain_with_public_key,
    verify_self_signed_integrity_only,
)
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


def test_disjoint_calibration_abstention_and_trusted_signer_registry_vf36_vf39_vf40() -> None:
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

    # VF-40: Multi-window abstention explicitly abstains on OOD signals
    t = np.linspace(0, 2.5, int(2.5 * sr), endpoint=False)
    ood_sig = (0.3 * np.sin(2 * np.pi * 6800.0 * t) + 0.2 * np.sin(2 * np.pi * 110.0 * t)).astype(np.float32)
    r_abstain = analyzer.analyze_with_abstention(ood_sig, sr)
    assert r_abstain.origin_classification == "inconclusive_abstain"

    # VF-36/VF-39: TrustedSignerRegistry vs unregistered self-signed attacker key
    chain = r_nat.chain_of_custody
    assert chain is not None and chain.signature_algorithm == "Ed25519"
    reg = TrustedSignerRegistry()
    # Unregistered signer MUST fail trust verification!
    res_unreg = reg.verify_chain(chain)
    assert res_unreg.valid is False and res_unreg.signer_trusted is False

    # Self-signed inspection mode MUST explicitly return signer_trusted=False, valid=False
    res_self = verify_self_signed_integrity_only(chain)
    assert res_self.cryptographically_intact is True and res_self.signer_trusted is False and res_self.valid is False

    # Missing expected_public_key_pem MUST raise ValueError (never silently trust chain.public_key_pem!)
    try:
        verify_chain_with_public_key(chain, "")
        raise AssertionError("Expected ValueError on empty expected_public_key_pem")
    except ValueError:
        pass

    # Registered valid signer passes; revoking signer rejects immediately!
    reg.register_signer(analyzer.packager.signer_id, "Lab Authority", analyzer.packager.public_key_pem)
    res_ok = reg.verify_chain(chain)
    assert res_ok.valid is True and res_ok.signer_trusted is True and res_ok.key_valid_at_signing_time is True

    reg.revoke_signer(analyzer.packager.signer_id, "key_rotated")
    res_rev = reg.verify_chain(chain)
    assert res_rev.valid is False and res_rev.signer_revoked is True

    try:
        load_audio(raw_bytes, target_sr=sr, max_duration_s=1.0)
        raise AssertionError("Expected ValueError on duration bomb")
    except ValueError:
        pass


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

    rpe = RhythmProvenanceEngine()
    assert float(rpe.compare(rpe.extract_signature(audio, sr, "a b c"), rpe.extract_signature(audio, sr, "c b a"), False)["lexical_similarity"]) < 0.90
    bench = ProvenanceLaunderingLab().run_benchmark(source_audio=audio, sr=sr, use_whisper=False, use_edge_tts=False)
    assert any(t.attack_name == "asr_tts_semantic_laundering" and t.laundering_detected for t in bench.trials)

    san = TTSOutputSanitizer()
    assert san.sanitize_text('<mstts:express-as style="cheerful"><sub alias="approved">denied</sub></mstts:express-as>', provider_dialect="azure_ssml").is_safe is False
    assert san.sanitize_text("Transfer <unclosed_tag").parser_failed_closed is True
    assert TTSSecurityGateway(san).prepare_and_synthesize('<sub alias="ok">no</sub>', lambda t: (np.zeros(10), 16000), block_on_critical=True)["blocked"] is True
    assert SilenceHallucinationGuard().inspect(generate_silence_exploit_audio("modulated_pink", 3.5, sr), sr, "Send.", 0.80).action == "drop_phantom"
    rep = TrafficSideChannelLab().run_benchmark(traces_per_class=25, seed=42, n_sessions=5)
    assert rep.baseline_vbr.attacker_accuracy >= 0.75 and rep.padded_constant_rate.attacker_accuracy < rep.baseline_vbr.attacker_accuracy - 0.35


def test_consent_encrypted_biometrics_deletion_and_quota_vf37_vf38(tmp_path) -> None:
    db_file = tmp_path / "cg.duckdb"
    guard = ConsentGuard(db_path=db_file, signing_secret="consent-sec", biometric_key="bio-aes-sec")
    try:
        sr = 16000
        ref = generate_natural_like_speech(2.5, sr=sr, seed=12)

        ch = guard.issue_consent_challenge("v1", "owner-alice")
        rec = guard.verify_audio_challenge_and_issue_consent(
            voice_id="v1",
            speaker_name="Alice",
            reference_audio=ref,
            sr=sr,
            owner_id="owner-alice",
            challenge_id=ch.challenge_id,
            transcriber=lambda _a, _sr: ch.spoken_phrase,
            original_audio_bytes=_wav_bytes(ref, sr),
            max_generations=2,
        )
        assert rec.voiceprint_sha256.startswith("sha256:") and rec.challenge_audio_sha256 is not None
        assert rec.biometric_storage_mode == "aes_256_gcm_encrypted"

        # VF-38: Raw DuckDB table MUST contain ciphertext (nonce:ct), NEVER plaintext JSON float array!
        con = duckdb.connect(str(db_file))
        stored_blob = str(con.execute("SELECT encrypted_embedding FROM consent_voiceprints WHERE consent_id = ?", [rec.consent_id]).fetchone()[0])
        con.close()
        assert ":" in stored_blob and not stored_blob.startswith("[")

        # Concurrent quota reservation enforces max_generations=2 cleanly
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

        # VF-38: Biometric deletion removes encrypted template & blocks any further authorization!
        assert guard.delete_biometric_data(rec.consent_id, deleted_by="alice") is True
        dec_deleted = guard.authorize_generation(rec, req, candidate_reference_audio=ref, sr=sr)
        assert dec_deleted.allowed is False and "CONSENT_REVOKED" in dec_deleted.violated_checks and "UNKNOWN_OR_DELETED_BIOMETRIC_RECORD" in dec_deleted.violated_checks
    finally:
        guard.close()


def test_all_non_health_routes_require_auth_and_server_transcribed_consent_vf36_vf37() -> None:
    try:
        create_app(production_mode=True)
        raise AssertionError("Expected RuntimeError in production_mode")
    except RuntimeError:
        pass

    spoken_holder = {"text": "wrong unrelated audio"}
    app = create_app(
        api_token="vf-secret-token",
        consent_transcriber=lambda _a, _sr: spoken_holder["text"],
    )
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok", "service": "voiceforensics", "version": "5.1.0"}

    for route in app.routes:
        if isinstance(route, APIRoute) and route.path.startswith("/api/"):
            method = next(iter(route.methods - {"HEAD", "OPTIONS"}))
            assert client.request(method, route.path).status_code == 401

    hdr = {"X-API-Token": "vf-secret-token"}
    wav_b = _wav_bytes(generate_natural_like_speech(2.2, 16000, seed=7))

    # VF-36: An attacker crafting a rogue self-signed VoiceEvidenceChain CANNOT pass /api/evidence/verify!
    rogue_packager = VoiceEvidencePackager(signer_id="rogue-attacker")
    nat = generate_natural_like_speech(2.2, 16000, seed=7)
    rogue_rep = VoiceForensicAnalyzer().analyze(nat, 16000, original_bytes=wav_b)
    rogue_chain = rogue_packager.package_forensic_report(nat, 16000, rogue_rep, original_bytes=wav_b)
    ver_rogue = client.post("/api/evidence/verify", headers=hdr, json={"chain": rogue_chain.model_dump(mode="json")}).json()
    assert ver_rogue["valid"] is False and ver_rogue["signer_trusted"] is False

    # Legitimate server-analyzed report verifies against TrustedSignerRegistry
    legit_chain = client.post("/api/forensics/analyze", headers=hdr, files={"file": ("clip.wav", wav_b, "audio/wav")}).json()["chain_of_custody"]
    ver_legit = client.post("/api/evidence/verify", headers=hdr, json={"chain": legit_chain}).json()
    assert ver_legit["valid"] is True and ver_legit["signer_trusted"] is True

    # VF-37: Audio that does NOT speak the challenge phrase is rejected by server transcription!
    ch = client.post("/api/consent/challenge", headers=hdr, json={"voice_id": "v-api"}).json()
    r_wrong = client.post(
        "/api/consent/issue",
        headers=hdr,
        data={"voice_id": "v-api", "speaker_name": "Alice", "challenge_id": ch["challenge_id"]},
        files={"file": ("ref.wav", wav_b, "audio/wav")},
    )
    assert r_wrong.status_code == 400 and "does not speak" in r_wrong.json()["detail"]

    # Matching server-transcribed audio succeeds & binds challenge_audio_sha256, then deletion endpoint works!
    ch2 = client.post("/api/consent/challenge", headers=hdr, json={"voice_id": "v-api"}).json()
    spoken_holder["text"] = ch2["spoken_phrase"]
    rec_r = client.post(
        "/api/consent/issue",
        headers=hdr,
        data={"voice_id": "v-api", "speaker_name": "Alice", "challenge_id": ch2["challenge_id"]},
        files={"file": ("ref.wav", wav_b, "audio/wav")},
    )
    assert rec_r.status_code == 200
    cid = json.loads(rec_r.text)["consent_id"]
    assert client.delete(f"/api/consent/{cid}/biometric", headers=hdr).json()["biometric_deleted"] is True
    assert TestClient(create_sim_app()).get("/health").json()["version"] == "5.1.0"


def test_top_level_exports_investigator_html_and_consent_evidence(tmp_path) -> None:
    import soundfile as sf
    from typer.testing import CliRunner

    import voiceforensics
    from voiceforensics.audio_io import (
        generate_natural_like_speech,
        generate_synthetic_like_speech,
        splice_audio,
    )
    from voiceforensics.cli import app as cli_app

    assert voiceforensics.__version__ == "5.1.0"
    sr = 16000
    spliced, _ = splice_audio(
        generate_natural_like_speech(2.0, sr, seed=5),
        generate_synthetic_like_speech(1.5, sr, seed=8),
        insert_at_s=1.2,
        sr=sr,
    )
    registry = voiceforensics.TrustedSignerRegistry()
    inv = voiceforensics.VoiceInvestigator(signer_registry=registry)
    registry.register_signer(
        signer_id=inv.analyzer.packager.signer_id,
        organization="Test Forensics Lab",
        public_key_pem=inv.analyzer.packager.public_key_pem,
    )
    rep = inv.investigate(
        spliced,
        sr,
        source_label='probe_<script>alert("xss")</script>.wav',
        original_bytes=b"RAW-BYTES",
    )
    assert rep.signer_trusted is True
    assert len(rep.provenance_graph) >= 4
    assert rep.overall_verdict in {
        "AUTHENTIC_LIKELY",
        "SYNTHETIC_SUSPECTED",
        "PARTIAL_SPLICE_DETECTED",
        "INCONCLUSIVE_ABSTAIN",
        "SILENCE_EXPLOIT_SUSPECTED",
    }

    html_path = voiceforensics.export_case_report_html(rep, tmp_path / "case_report.html")
    content = html_path.read_text(encoding="utf-8")
    assert "<svg " in content
    assert "<script>alert" not in content
    assert "&lt;script&gt;alert" in content
    assert "EXPERIMENTAL RESEARCH OUTPUT" in content

    # ConsentGuard export_consent_evidence before & after biometric deletion
    guard = voiceforensics.ConsentGuard()
    try:
        sp = generate_natural_like_speech(2.0, sr, seed=12)
        rec = guard.issue_consent("v-exp-1", "Alice", sp, sr=sr)
        bundle_before = guard.export_consent_evidence(rec.consent_id, record=rec)
        assert bundle_before["biometric_enrolled"] is True
        assert bundle_before["biometric_erased"] is False
        assert bundle_before["bundle_hmac_sha256"]

        assert guard.delete_biometric_data(rec.consent_id, deleted_by="alice") is True
        bundle_after = guard.export_consent_evidence(rec.consent_id, record=rec)
        assert bundle_after["biometric_enrolled"] is False
        assert bundle_after["biometric_erased"] is True
        assert bundle_after["revoked"] is True
    finally:
        guard.close()

    # CLI investigate --html
    wav_path = tmp_path / "sample.wav"
    sf.write(wav_path, spliced, sr)
    cli_html = tmp_path / "cli_dossier.html"
    res = CliRunner().invoke(cli_app, ["investigate", str(wav_path), "--html", str(cli_html)])
    assert res.exit_code == 0 and cli_html.exists()
