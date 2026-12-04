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
    assert client.get("/health").json() == {"status": "ok", "service": "voiceforensics", "version": "5.6.0"}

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
    assert TestClient(create_sim_app()).get("/health").json()["version"] == "5.6.0"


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

    assert voiceforensics.__version__ == "5.6.0"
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
        source_label='victim.user@example.com_<script>alert("xss")</script>.wav',
        original_bytes=b"RAW-BYTES",
    )
    assert rep.signer_trusted is True and rep.trust_status.signer_identity_known is True
    assert rep.trust_status.timestamp_independently_verified is False

    # VF-44: Without external registry, VoiceInvestigator MUST mark signer_trusted=False explicitly
    unreg_rep = voiceforensics.VoiceInvestigator().investigate(spliced, sr, source_label="unreg.wav")
    assert unreg_rep.trust_status.cryptographically_intact is True
    assert unreg_rep.trust_status.signer_trusted is False
    assert unreg_rep.trust_status.signer_identity_known is False

    # VF-45: Redacted PII, CSP header, XSS escaping & manifest file
    html_path = voiceforensics.export_case_report_html(rep, tmp_path / "case_report.html")
    content = html_path.read_text(encoding="utf-8")
    assert "Content-Security-Policy" in content
    assert "<svg " in content
    assert "<script>alert" not in content
    assert "victim.user@example.com" not in content
    assert "[REDACTED_EMAIL]" in content
    assert "EXPERIMENTAL RESEARCH OUTPUT" in content
    manifest = json.loads((tmp_path / "case_report.manifest.json").read_text(encoding="utf-8"))
    assert manifest["redaction_applied"] is True and manifest["investigation_id"] == rep.investigation_id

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


def test_v52_durable_signer_rotation_layered_consent_and_external_eval_vf41_to_vf46(tmp_path) -> None:
    import voiceforensics
    from voiceforensics.audio_io import (
        generate_natural_like_speech,
        generate_synthetic_like_speech,
    )

    sr = 16000
    signer_db = tmp_path / "signers.duckdb"
    pkg1 = voiceforensics.VoiceEvidencePackager(signer_id="lab-signer-1")
    pkg2 = voiceforensics.VoiceEvidencePackager(signer_id="lab-signer-1")
    analyzer = voiceforensics.VoiceForensicAnalyzer()
    nat = generate_natural_like_speech(2.2, sr, seed=3)
    f_rep = analyzer.analyze(nat, sr)
    chain_k1 = pkg1.package_forensic_report(nat, sr, f_rep)

    # VF-41 + VF-42: DuckDB persistence across instances, duplicate rejection & explicit rotation
    reg1 = voiceforensics.TrustedSignerRegistry(db_path=signer_db)
    reg1.register_signer("lab-signer-1", "Forensics Org", pkg1.public_key_pem, registered_by="ops-admin")
    try:
        reg1.register_signer("lab-signer-1", "Evil Org", pkg2.public_key_pem)
        raise AssertionError("Duplicate signer_id registration must fail")
    except ValueError:
        pass
    reg1.rotate_signer_key("lab-signer-1", pkg2.public_key_pem, rotated_by="sec-lead", reason="annual_rotation")
    reg1.close()

    reg2 = voiceforensics.TrustedSignerRegistry(db_path=signer_db)
    assert reg2.verify_chain(chain_k1).valid is True
    audit = reg2.list_audit_events("lab-signer-1")
    assert [a["action"] for a in audit] == ["register", "rotate"]
    reg2.close()

    # VF-43: Challenge rejects synthetic audio & prior voiceprint mismatch, sets assurance levels
    guard = voiceforensics.ConsentGuard()
    try:
        syn_chal = generate_synthetic_like_speech(2.2, sr, seed=19)
        ch_s = guard.issue_consent_challenge("v-sec", "owner")
        try:
            guard.verify_audio_challenge_and_issue_consent(
                voice_id="v-sec",
                speaker_name="Bob",
                reference_audio=syn_chal,
                sr=sr,
                challenge_id=ch_s.challenge_id,
                transcriber=lambda _a, _sr: ch_s.spoken_phrase,
            )
            raise AssertionError("Synthetic challenge audio must be rejected by anti-spoof gate")
        except ValueError as exc:
            assert "CONSENT_CHALLENGE_SPOOF" in str(exc)

        ch_h = guard.issue_consent_challenge("v-sec", "owner")
        rec_l3 = guard.verify_audio_challenge_and_issue_consent(
            voice_id="v-sec",
            speaker_name="Alice",
            reference_audio=nat,
            sr=sr,
            challenge_id=ch_h.challenge_id,
            transcriber=lambda _a, _sr: ch_h.spoken_phrase,
            prior_reference_audio=nat,
            independent_identity_ref="eid-alice-01",
            require_strong_identity=True,
        )
        assert rec_l3.anti_spoof_checked is True
        assert rec_l3.identity_assurance_level == "L3_independent_id_and_biometric"
    finally:
        guard.close()

    # VF-46: ExternalDatasetEvaluator reads real WAV files on disk and reports AUROC/EER
    p_hum = tmp_path / "ext_human.wav"
    p_syn = tmp_path / "ext_syn.wav"
    sf.write(p_hum, nat, sr)
    sf.write(p_syn, generate_synthetic_like_speech(2.2, sr, seed=25), sr)
    ext_rep = voiceforensics.ExternalDatasetEvaluator().evaluate_manifest(
        "mini_external_manifest",
        [
            voiceforensics.ExternalEvalSample(audio_path=str(p_hum), is_synthetic=False, generator_family="human"),
            voiceforensics.ExternalEvalSample(audio_path=str(p_syn), is_synthetic=True, generator_family="demo_tts"),
        ],
    )
    assert ext_rep.total_samples == 2 and 0.0 <= ext_rep.auroc <= 1.0 and 0.0 <= ext_rep.eer <= 1.0


def test_v53_external_eval_abstention_split_and_consent_revocation_vf47_to_vf50(tmp_path) -> None:
    import soundfile as sf
    from fastapi.testclient import TestClient

    import voiceforensics
    from voiceforensics.api import create_app
    from voiceforensics.audio_io import (
        generate_natural_like_speech,
        generate_synthetic_like_speech,
    )

    sr = 16000
    hum = generate_natural_like_speech(2.2, sr, seed=10)
    syn = generate_synthetic_like_speech(2.2, sr, seed=21)
    p_hum = tmp_path / "h.wav"
    p_syn = tmp_path / "s.wav"
    p_dup = tmp_path / "h_dup.wav"
    sf.write(p_hum, hum, sr)
    sf.write(p_syn, syn, sr)
    sf.write(p_dup, hum, sr)

    # VF-47/VF-48: abstention-aware evaluation, duplicate & speaker-overlap inspection when opt-out strictness
    rep_ext = voiceforensics.ExternalDatasetEvaluator().evaluate_manifest(
        "v53_audit_manifest",
        [
            voiceforensics.ExternalEvalSample(audio_path=str(p_hum), is_synthetic=False, speaker_id="spk-shared", split_partition="train"),
            voiceforensics.ExternalEvalSample(audio_path=str(p_dup), is_synthetic=False, speaker_id="spk-shared", split_partition="eval"),
            voiceforensics.ExternalEvalSample(audio_path=str(p_syn), is_synthetic=True, speaker_id="spk-syn", split_partition="eval"),
        ],
        reject_duplicates=False,
        reject_speaker_overlap=False,
    )
    assert rep_ext.manifest_integrity_verified is True
    assert rep_ext.external_benchmark_certified is False
    assert rep_ext.duplicate_audio_count == 1
    assert rep_ext.speaker_overlap_detected is True
    assert rep_ext.underpowered is True
    assert 0.0 <= rep_ext.coverage <= 1.0 and 0.0 <= rep_ext.abstention_rate <= 1.0

    # VF-49/VF-50 + VF-51: Fail-closed inconclusive anti-spoof, consumer credential binding & consent evidence API
    spoken = {"phrase": ""}
    app = create_app(
        db_path=tmp_path / "vf_consent_v53.duckdb",
        api_token="vf53-token",
        consumer_identities={
            "elevenlabs-worker-1": ("cons-bearer-1", "cons-hmac-1", "elevenlabs", "dubbing-app"),
        },
        consent_transcriber=lambda _a, _sr: spoken["phrase"],
    )
    client = TestClient(app)
    hdr = {"X-API-Token": "vf53-token"}
    cons_hdr = {"X-Consumer-Token": "cons-bearer-1"}
    wav_buf_path = tmp_path / "hum_ref.wav"
    sf.write(wav_buf_path, hum, sr)
    wav_bytes = wav_buf_path.read_bytes()

    # Low-energy / silent audio is inconclusive and MUST fail closed on /api/consent/issue
    sil_path = tmp_path / "silent.wav"
    sf.write(sil_path, hum * 0.0001, sr)
    ch_sil = client.post("/api/consent/challenge", headers=hdr, json={"voice_id": "v-sil"}).json()
    spoken["phrase"] = ch_sil["spoken_phrase"]
    res_sil = client.post(
        "/api/consent/issue",
        headers=hdr,
        data={"voice_id": "v-sil", "speaker_name": "Sil", "challenge_id": ch_sil["challenge_id"]},
        files={"file": ("sil.wav", sil_path.read_bytes(), "audio/wav")},
    )
    assert res_sil.status_code == 400 and "CONSENT_CHALLENGE_SPOOF_OR_INCONCLUSIVE" in res_sil.json()["detail"]

    # L3 issuance + consumer tracking + revocation propagation + authenticated signed acknowledgement
    ch_ok = client.post("/api/consent/challenge", headers=hdr, json={"voice_id": "v-l3"}).json()
    spoken["phrase"] = ch_ok["spoken_phrase"]
    res_ok = client.post(
        "/api/consent/issue",
        headers=hdr,
        data={
            "voice_id": "v-l3",
            "speaker_name": "Alice",
            "challenge_id": ch_ok["challenge_id"],
            "independent_identity_ref": "gov-id-99",
            "require_strong_identity": "true",
        },
        files=[
            ("file", ("hum.wav", wav_bytes, "audio/wav")),
            ("prior_reference_file", ("prior.wav", wav_bytes, "audio/wav")),
        ],
    )
    assert res_ok.status_code == 200
    rec_json = res_ok.json()
    cid = rec_json["consent_id"]
    assert rec_json["identity_assurance_level"] == "L3_independent_id_and_biometric"

    clone_req = {
        "consent_id": cid,
        "voice_id": "v-l3",
        "purpose": "personal_narration",
        "platform": "voiceforensics_sdk",
        "text_to_speak": "Hello",
        "requested_duration_s": 4.0,
    }
    auth_res = client.post(
        "/api/consent/authorize",
        headers=hdr,
        data={
            "record_json": res_ok.text,
            "request_json": json.dumps(clone_req),
            "consumer_id": "elevenlabs-worker-1",
            "provider": "elevenlabs",
            "application": "dubbing-app",
        },
        files={"file": ("cand.wav", wav_bytes, "audio/wav")},
    )
    assert auth_res.status_code == 200 and auth_res.json()["allowed"] is True

    rev_res = client.post("/api/consent/revoke", headers=hdr, json={"consent_id": cid, "reason": "user_opt_out"})
    assert rev_res.status_code == 200 and rev_res.json()["already_revoked"] is False
    rev_ev_id = rev_res.json()["revocation_event_id"]

    ev_pre = client.get(f"/api/consent/{cid}/evidence", headers=hdr).json()
    assert ev_pre["revocation_propagation"]["pending_consumers"] == ["elevenlabs-worker-1"]
    assert ev_pre["revocation_propagation"]["alert_pending_revocation"] is True

    receipt = voiceforensics.sign_revocation_ack_receipt(
        consent_id=cid,
        revocation_event_id=rev_ev_id,
        consumer_id="elevenlabs-worker-1",
        provider="elevenlabs",
        application="dubbing-app",
        consumer_secret="cons-hmac-1",
    )
    ack_res = client.post(
        "/api/consent/acknowledge-revocation",
        headers=cons_hdr,
        json={
            "consent_id": cid,
            "consumer_id": "elevenlabs-worker-1",
            "revocation_event_id": rev_ev_id,
            "receipt_signature": receipt["receipt_signature"],
            "receipt_timestamp_utc": receipt["timestamp_utc"],
            "ack_id": "ack-001",
        },
    )
    assert ack_res.status_code == 200 and ack_res.json()["ack_id"] == "ack-001" and ack_res.json()["receipt_verified"] is True

    ev_res = client.get(f"/api/consent/{cid}/evidence", headers=hdr)
    assert ev_res.status_code == 200
    ev = ev_res.json()
    assert ev["revocation_propagation"]["acknowledged_count"] == 1
    assert ev["revocation_propagation"]["pending_consumers"] == []
    assert ev["revocation_propagation"]["alert_pending_revocation"] is False
    assert any(e["event_type"] == "revocation_acknowledged" for e in ev["consent_events"])


def test_v54_verifiable_revocation_network_outbox_strict_eval_and_expiry_erasure_vf51_to_vf55(tmp_path) -> None:
    import time

    import soundfile as sf
    from fastapi.testclient import TestClient

    import voiceforensics
    from voiceforensics.api import create_app
    from voiceforensics.audio_io import (
        generate_natural_like_speech,
        generate_synthetic_like_speech,
    )

    sr = 16000
    hum = generate_natural_like_speech(2.2, sr, seed=11)
    syn = generate_synthetic_like_speech(2.2, sr, seed=22)
    p_hum = tmp_path / "hum_54.wav"
    p_dup = tmp_path / "hum_54_dup.wav"
    p_syn = tmp_path / "syn_54.wav"
    sf.write(p_hum, hum, sr)
    sf.write(p_dup, hum, sr)
    sf.write(p_syn, syn, sr)

    # VF-54: strict mode REJECTS duplicates and cross-partition leakage by default
    strict_bad = voiceforensics.ExternalDatasetEvaluator().evaluate_manifest(
        "vf54_leaky",
        [
            voiceforensics.ExternalEvalSample(audio_path=str(p_hum), is_synthetic=False, speaker_id="s1", split_partition="train"),
            voiceforensics.ExternalEvalSample(audio_path=str(p_dup), is_synthetic=False, speaker_id="s1", split_partition="test"),
            voiceforensics.ExternalEvalSample(audio_path=str(p_syn), is_synthetic=True, speaker_id="s2", split_partition="test"),
        ],
    )
    assert strict_bad.evaluation_status == "invalid_leakage_or_duplicates"
    assert strict_bad.auroc is None and len(strict_bad.validation_errors) >= 2

    dedup_ok = voiceforensics.ExternalDatasetEvaluator().evaluate_manifest(
        "vf54_dedup",
        [
            voiceforensics.ExternalEvalSample(audio_path=str(p_hum), is_synthetic=False, speaker_id="s1", split_partition="train"),
            voiceforensics.ExternalEvalSample(audio_path=str(p_dup), is_synthetic=False, speaker_id="s1", split_partition="test"),
            voiceforensics.ExternalEvalSample(audio_path=str(p_syn), is_synthetic=True, speaker_id="s2", split_partition="test"),
        ],
        dataset_source="internal_qa_corpus",
        dataset_license="CC-BY-4.0",
        deduplicate=True,
        reject_speaker_overlap=False,
    )
    assert dedup_ok.deduplicated_count == 1 and dedup_ok.metadata_complete is True and dedup_ok.auroc is not None

    # VF-51/VF-52/VF-53: Consumer-bound credentials, spoofing block, pre-revocation block, append-only & outbox retry
    spoken = {"phrase": ""}
    app = create_app(
        db_path=tmp_path / "vf54_net.duckdb",
        api_token="vf54-owner-tok",
        consumer_identities={
            "consumer-A": ("tok-A", "sec-A", "elevenlabs", "app-a"),
            "consumer-B": ("tok-B", "sec-B", "minimax", "app-b"),
        },
        consent_transcriber=lambda _a, _sr: spoken["phrase"],
    )
    client = TestClient(app)
    hdr = {"X-API-Token": "vf54-owner-tok"}
    wav_bytes = p_hum.read_bytes()

    ch = client.post("/api/consent/challenge", headers=hdr, json={"voice_id": "v-54"}).json()
    spoken["phrase"] = ch["spoken_phrase"]
    rec_res = client.post(
        "/api/consent/issue",
        headers=hdr,
        data={"voice_id": "v-54", "speaker_name": "Alice", "challenge_id": ch["challenge_id"]},
        files={"file": ("h.wav", wav_bytes, "audio/wav")},
    )
    assert rec_res.status_code == 200
    cid = rec_res.json()["consent_id"]

    # Authorize Consumer-A only
    clone_req = {
        "consent_id": cid,
        "voice_id": "v-54",
        "purpose": "personal_narration",
        "platform": "voiceforensics_sdk",
        "text_to_speak": "Hi",
        "requested_duration_s": 3.0,
    }
    assert (
        client.post(
            "/api/consent/authorize",
            headers=hdr,
            data={
                "record_json": rec_res.text,
                "request_json": json.dumps(clone_req),
                "consumer_id": "consumer-A",
                "provider": "elevenlabs",
                "application": "app-a",
            },
            files={"file": ("c.wav", wav_bytes, "audio/wav")},
        ).json()["allowed"]
        is True
    )

    # VF-52: Pre-revocation acknowledgment MUST fail!
    pre_rcpt = voiceforensics.sign_revocation_ack_receipt(
        consent_id=cid,
        revocation_event_id="rev-not-yet",
        consumer_id="consumer-A",
        provider="elevenlabs",
        application="app-a",
        consumer_secret="sec-A",
    )
    assert (
        client.post(
            "/api/consent/acknowledge-revocation",
            headers={"X-Consumer-Token": "tok-A"},
            json={
                "consent_id": cid,
                "consumer_id": "consumer-A",
                "revocation_event_id": "rev-not-yet",
                "receipt_signature": pre_rcpt["receipt_signature"],
                "receipt_timestamp_utc": pre_rcpt["timestamp_utc"],
            },
        ).status_code
        == 400
    )

    # Revoke queues PENDING row in revocation_outbox; simulate delivery failure -> retry -> delivery
    rev_ev_id = client.post("/api/consent/revoke", headers=hdr, json={"consent_id": cid, "reason": "revoke"}).json()["revocation_event_id"]
    cg = app.state.consent_guard
    t_now = time.time()
    d1 = cg.dispatch_revocation_outbox(lambda _p: False, consent_id=cid, base_backoff_s=1.0, now=t_now + 0.1)
    assert d1["rescheduled"] == 1
    d2 = cg.dispatch_revocation_outbox(lambda _p: True, consent_id=cid, base_backoff_s=1.0, now=t_now + 5.0)
    assert d2["delivered_awaiting_signed_ack"] == 1
    # Outbox delivery alone still leaves alert_pending_revocation=True!
    assert cg.get_revocation_propagation_status(cid)["alert_pending_revocation"] is True

    real_rcpt = voiceforensics.sign_revocation_ack_receipt(
        consent_id=cid,
        revocation_event_id=rev_ev_id,
        consumer_id="consumer-A",
        provider="elevenlabs",
        application="app-a",
        consumer_secret="sec-A",
    )
    # VF-51: Owner API token CANNOT forge consumer ack (403); Consumer-B CANNOT forge Consumer-A ack (403)
    for bad_hdr in (hdr, {"X-Consumer-Token": "tok-B"}):
        assert (
            client.post(
                "/api/consent/acknowledge-revocation",
                headers=bad_hdr,
                json={
                    "consent_id": cid,
                    "consumer_id": "consumer-A",
                    "revocation_event_id": rev_ev_id,
                    "receipt_signature": real_rcpt["receipt_signature"],
                    "receipt_timestamp_utc": real_rcpt["timestamp_utc"],
                },
            ).status_code
            == 403
        )

    # Legitimate Consumer-A ack succeeds (200); duplicate ack is rejected (409 append-only!)
    ack_payload = {
        "consent_id": cid,
        "consumer_id": "consumer-A",
        "revocation_event_id": rev_ev_id,
        "receipt_signature": real_rcpt["receipt_signature"],
        "receipt_timestamp_utc": real_rcpt["timestamp_utc"],
    }
    assert client.post("/api/consent/acknowledge-revocation", headers={"X-Consumer-Token": "tok-A"}, json=ack_payload).status_code == 200
    assert client.post("/api/consent/acknowledge-revocation", headers={"X-Consumer-Token": "tok-A"}, json=ack_payload).status_code == 409

    # VF-55: Expiry-driven biometric purge MUST log biometric_erasure_log + consent_events
    exp_guard = voiceforensics.ConsentGuard()
    try:
        rec_exp = exp_guard.issue_consent("v-exp", "Bob", hum, sr=sr, ttl_seconds=60.0)
        purged = exp_guard.purge_expired_biometrics(now=rec_exp.scope.expires_at + 10.0)
        assert purged == 1
        ev_exp = exp_guard.export_consent_evidence(rec_exp.consent_id, record=rec_exp)
        assert ev_exp["biometric_lifecycle_state"] == "expired_purged"
        assert ev_exp["biometric_erased"] is True
        assert any(e["event_type"] == "biometric_expired_purged" for e in ev_exp["consent_events"])
        assert "external backups" in ev_exp["backup_and_external_copy_disclaimer"]
    finally:
        exp_guard.close()


def test_v55_provenance_cascade_lab_and_interactive_workbench(tmp_path) -> None:
    import voiceforensics
    from voiceforensics.audio_io import generate_synthetic_like_speech

    sr = 16000
    syn = generate_synthetic_like_speech(2.4, sr=sr, seed=17)

    # ProvenanceCascadeBench: Stage 0 baseline + 6 cumulative DSP transforms
    cascade_rep = voiceforensics.ProvenanceCascadeBench().run_cascade(
        syn, sr=sr, content_id="vf55-cascade", expected_synthetic=True
    )
    assert cascade_rep.total_stages == 6 and len(cascade_rep.stages) == 7 and cascade_rep.stages[0].stage_index == 0
    assert cascade_rep.simulation_scope == "dsp_acoustic_cascade"

    # Interactive Case Workbench HTML + SHA-256 manifest
    inv_rep = voiceforensics.VoiceInvestigator().investigate(syn, sr=sr, source_label="case_alice@example.com.wav")
    wb_path = voiceforensics.export_interactive_workbench_html(
        inv_rep,
        tmp_path / "case_workbench.html",
        cascade_report=cascade_rep,
        vsif_incident={"schema_version": "vsif-1.0", "recording_sha256": inv_rep.original_file_sha256},
        redact_pii=True,
        exported_by="vf55-test",
    )
    html_txt = wb_path.read_text(encoding="utf-8")
    assert "Interactive Forensic Case Workbench" in html_txt
    assert "Multi-Stage Laundering Cascade Survival Curve" in html_txt
    assert "vsif-1.0" in html_txt
    assert "alice@example.com" not in html_txt
    manifest = json.loads(wb_path.with_suffix(".workbench.manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "vf-workbench-export-v1"



def test_v56_cascade_hardening_nonce_csp_and_revocation_race_tester_vf56_to_vf59(tmp_path) -> None:
    import re

    import voiceforensics
    from voiceforensics.audio_io import generate_synthetic_like_speech

    sr = 16000
    syn = generate_synthetic_like_speech(2.4, sr=sr, seed=17)

    # VF-56 + VF-58: Strict stage enum & parameter validation
    try:
        voiceforensics.CascadeStageSpec(name="bad-kind", kind="unknown_transform")  # type: ignore[arg-type]
        raise AssertionError("Unknown cascade stage kind must be rejected")
    except ValueError:
        pass

    try:
        voiceforensics.CascadeStageSpec(
            name="bad-band",
            kind=voiceforensics.CascadeStageKind.BANDPASS,
            params={"low_hz": 3000.0, "high_hz": 1200.0},
        )
        raise AssertionError("Inverted bandpass bounds must be rejected")
    except ValueError:
        pass

    try:
        voiceforensics.CascadeStageSpec(
            name="bad-noise",
            kind=voiceforensics.CascadeStageKind.NOISE_SNR,
            params={"snr_db": float("nan")},
        )
        raise AssertionError("Non-finite snr_db must be rejected")
    except ValueError:
        pass

    # VF-57 + VF-58: Stage 0 baseline + SHA-256 chain + separated survival booleans
    bench = voiceforensics.ProvenanceCascadeBench()
    rep = bench.run_cascade(syn, sr=sr, content_id="vf56-cascade", expected_synthetic=True)
    assert rep.baseline_passed is True
    assert rep.stages[0].stage_name == "baseline_embedded"
    assert rep.stages[0].input_sha256 != rep.stages[0].output_sha256
    assert rep.stages[1].input_sha256 == rep.stages[0].output_sha256
    assert isinstance(rep.watermark_survived, bool)
    assert isinstance(rep.rhythm_signature_survived, bool)
    assert isinstance(rep.forensic_classifier_survived, bool)
    assert rep.overall_provenance_survived == rep.provenance_survived_all_stages

    # VF-59: Nonce-based CSP removing 'unsafe-inline' & inline onclick handlers + XSS escaping
    inv_rep = voiceforensics.VoiceInvestigator().investigate(syn, sr=sr, source_label="vf59_case.wav")
    wb1 = voiceforensics.export_interactive_workbench_html(
        inv_rep,
        tmp_path / "wb1.html",
        consent_evidence={
            "consent_id": "<script>alert(1)</script>",
            "revoked": True,
            "biometric_lifecycle_state": "erased",
            "revocation_propagation": {
                "acknowledged_count": "<img src=x onerror=alert(1)>",
                "total_consumers": 1,
                "alert_pending_revocation": False,
            },
        },
        cascade_report=rep,
        exported_by="<b>ops</b>",
    )
    wb2 = voiceforensics.export_interactive_workbench_html(inv_rep, tmp_path / "wb2.html")
    txt1 = wb1.read_text(encoding="utf-8")
    txt2 = wb2.read_text(encoding="utf-8")
    assert "'unsafe-inline'" not in txt1
    assert "onclick=" not in txt1
    assert "<script>alert(1)</script>" not in txt1 and "&lt;script&gt;alert(1)&lt;/script&gt;" in txt1
    assert "<img src=x onerror=alert(1)>" not in txt1
    m1 = re.search(r"script-src 'nonce-([^']+)'", txt1)
    m2 = re.search(r"script-src 'nonce-([^']+)'", txt2)
    assert m1 is not None and m2 is not None and m1.group(1) != m2.group(1)

    # RevocationRaceTester: concurrent auth vs revocation, failure -> restart -> stale block -> retry -> ack
    race_rep = voiceforensics.RevocationRaceTester(tmp_path / "race_v56.duckdb").run_race_test()
    assert race_rep.race_invariants_passed is True
    assert race_rep.worker_a_initial_authorized is True
    assert race_rep.initial_outbox_delivery_failed is True
    assert race_rep.stale_worker_after_restart_blocked is True
    assert race_rep.post_revocation_execution_leaked is False
    assert race_rep.retry_delivery_succeeded is True
    assert race_rep.signed_ack_accepted is True
    assert race_rep.pending_count_after_ack == 0 and race_rep.acknowledged_count_after_ack == 1
