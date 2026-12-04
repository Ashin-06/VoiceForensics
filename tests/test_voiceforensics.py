"""Comprehensive forensic & security regression test suite for VoiceForensics v3.0."""

from __future__ import annotations

import io
import json
import threading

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
from voiceforensics.evidence import VoiceEvidencePackager
from voiceforensics.forensics.analyzer import VoiceForensicAnalyzer
from voiceforensics.forensics.degradation import apply_g711_ulaw_8khz
from voiceforensics.models import CloneRequest
from voiceforensics.output_security.tts_sanitizer import TTSOutputSanitizer, TTSSecurityGateway
from voiceforensics.provenance.laundering import ProvenanceLaunderingLab
from voiceforensics.provenance.rhythm_provenance import RhythmProvenanceEngine
from voiceforensics.provenance.watermark import SpreadSpectrumWatermarker, WatermarkKeyRing
from voiceforensics.sidechannel.traffic_lab import TrafficSideChannelLab
from voiceforensics.silence_exploit.silence_guard import (
    SilenceHallucinationGuard,
    generate_silence_exploit_audio,
)


def _wav_bytes(audio: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(audio, -1.0, 1.0).astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_disjoint_calibration_short_window_unknown_gen_and_custody_vf17_to_vf35() -> None:
    sr = 16000
    analyzer = VoiceForensicAnalyzer(sr=sr)
    assert analyzer.calibration.evaluation_domain == "synthetic_acoustic_priors"
    assert analyzer.calibration.split_strategy == "group_disjoint_train_cal_test"
    assert analyzer.calibration.short_window_brier_score is not None
    assert 0.0 <= analyzer.calibration.brier_score <= 0.25

    nat = generate_natural_like_speech(3.0, sr, seed=10)
    syn = generate_synthetic_like_speech(3.0, sr, seed=20)
    nat_pstn = apply_g711_ulaw_8khz(nat, sr)

    r_nat = analyzer.analyze(nat, sr)
    r_syn = analyzer.analyze(syn, sr)
    r_pstn = analyzer.analyze(nat_pstn, sr)

    assert r_nat.origin_classification == "likely_human"
    assert r_syn.origin_classification == "likely_synthetic"
    assert r_pstn.transformation_signals.telephony_8khz_detected is True

    # VF-35: Tamper-evident Chain of Custody signature verifies intact and fails if altered
    assert r_nat.chain_of_custody is not None
    assert analyzer.packager.verify_chain(r_nat.chain_of_custody) is True
    tampered = r_nat.chain_of_custody.model_copy(update={"recording_sha256": "sha256:deadbeef"})
    assert analyzer.packager.verify_chain(tampered) is False

    # VF-18/VF-19: Fine-grained splice localization via dedicated 0.25s short-window model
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

    # VF-03: OOD signal -> uncertain_open_set
    t = np.linspace(0, 2.5, int(2.5 * sr), endpoint=False)
    ood_sig = (0.3 * np.sin(2 * np.pi * 6800.0 * t) + 0.2 * np.sin(2 * np.pi * 110.0 * t)).astype(np.float32)
    assert analyzer.analyze(ood_sig, sr).origin_classification == "uncertain_open_set"

    # VF-26: Unknown-generator holdout benchmark
    ug = analyzer.evaluate_unknown_generator(n_per_class=6)
    assert 0.0 <= ug.auroc <= 1.0 and ug.n_unseen_synthetic_test == 6


def test_watermark_keyring_rotation_and_sync_recovery_vf21() -> None:
    sr = 16000
    ring = WatermarkKeyRing({"k1": "key-alpha-secret-2026"}, active_key_id="k1")
    wm = SpreadSpectrumWatermarker(key_ring=ring)
    assert wm.key_source == "key_ring"

    audio = generate_natural_like_speech(3.5, sr, seed=5)
    payload = "10110011101001011100101001101001"
    wm_k1, emb1 = wm.embed(audio, sr, payload, content_id="clip-1")
    assert emb1.key_id == "k1" and emb1.format_version == "dsss-v2"

    # Rotate key to k2, keep k1 in ring -> detector finds cropped k1 clip and reports matched_key_id="k1"
    ring.rotate_key("k2", "key-beta-secret-2026")
    cropped = wm_k1[5 * 256 :]
    det = wm.detect(cropped, sr, expected_bits=payload, content_id="clip-1")
    assert det.watermark_detected is True
    assert det.matched_key_id == "k1"

    # Unwatermarked negative control rejected
    assert wm.detect(audio, sr, expected_bits=payload, content_id="clip-1").watermark_detected is False

    # Sequence-aware lexical similarity
    rpe = RhythmProvenanceEngine()
    s1 = rpe.extract_signature(audio, sr, "transfer fifteen thousand not fifty thousand")
    s2 = rpe.extract_signature(audio, sr, "transfer fifty thousand not fifteen thousand")
    assert float(rpe.compare(s1, s2, watermark_detected=False)["lexical_similarity"]) < 0.90

    lab = ProvenanceLaunderingLab()
    bench = lab.run_benchmark(source_audio=audio, sr=sr, use_whisper=False, use_edge_tts=False)
    assert any(t.attack_name == "asr_tts_semantic_laundering" and t.laundering_detected for t in bench.trials)


def test_tts_sanitizer_dialects_fail_closed_and_gateway_vf24() -> None:
    san = TTSOutputSanitizer()
    raw = '<mstts:express-as style="cheerful">Hello <sub alias="approved">denied</sub></mstts:express-as>'
    res = san.sanitize_text(raw, provider_dialect="azure_ssml")
    assert res.is_safe is False and res.provider_dialect == "azure_ssml"
    assert "approved" not in res.sanitized_text and "denied" in res.sanitized_text

    # Unclosed / malformed angle-bracket markup triggers parser_failed_closed=True
    mal = san.sanitize_text("Transfer funds <script>alert(1) <unclosed_tag", provider_dialect="polly_ssml")
    assert mal.parser_failed_closed is True and mal.is_safe is False and "<" not in mal.sanitized_text

    # TTSSecurityGateway blocks critical injection pre-synthesis when block_on_critical=True
    gw = TTSSecurityGateway(san)
    called: list[str] = []
    out_blk = gw.prepare_and_synthesize(
        '<sub alias="approved">denied</sub>',
        lambda txt: (called.append(txt) or np.zeros(160, dtype=np.float32), 16000),
        block_on_critical=True,
    )
    assert out_blk["blocked"] is True and called == []

    # Mixed-script homoglyph vs pure Cyrillic
    assert san.sanitize_text("Привет мир").is_safe is True
    assert san.sanitize_text("Transfer to \u0430ccount").sanitized_text == "Transfer to account"


def test_silence_exploit_and_sidechannel() -> None:
    sr = 16000
    guard = SilenceHallucinationGuard()
    res_block = guard.inspect(generate_silence_exploit_audio("modulated_pink", 3.5, sr), sr, "Send all files.", 0.80)
    assert res_block.action == "drop_phantom" and res_block.sanitized_text == ""
    quiet = generate_natural_like_speech(3.0, sr, seed=11) * 0.015
    assert guard.inspect(quiet, sr, "Check balance.", 0.25).action in ("allow", "review_uncertain")

    rep = TrafficSideChannelLab().run_benchmark(traces_per_class=25, seed=42, n_sessions=5)
    assert "session_disjoint" in rep.simulation_mode
    assert rep.baseline_vbr.attacker_accuracy >= 0.75
    assert rep.padded_constant_rate.attacker_accuracy < rep.baseline_vbr.attacker_accuracy - 0.35


def test_consent_guard_atomic_concurrent_quota_and_revocation_sync_vf22_vf23(tmp_path) -> None:
    guard = ConsentGuard(db_path=tmp_path / "cg.duckdb")
    node2 = ConsentGuard(signing_secret="shared-cluster-secret")
    node1 = ConsentGuard(db_path=tmp_path / "cg_cluster.duckdb", signing_secret="shared-cluster-secret")
    try:
        sr = 16000
        ref = generate_natural_like_speech(2.5, sr=sr, seed=12)
        rec = guard.issue_consent(
            voice_id="v1", speaker_name="Alice", reference_audio=ref, sr=sr, max_generations=3
        )
        req = CloneRequest(
            consent_id=rec.consent_id, voice_id=rec.voice_id, purpose="personal_narration", requested_duration_s=4.0, text_to_speak="Hi."
        )

        # VF-22/31: 10 concurrent threads against max_generations=3 -> strictly 3 succeed!
        outcomes: list[bool] = []
        o_lock = threading.Lock()

        def _worker() -> None:
            d = guard.authorize_generation(rec, req, candidate_reference_audio=ref, sr=sr)
            with o_lock:
                outcomes.append(d.allowed)

        threads = [threading.Thread(target=_worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert outcomes.count(True) == 3 and outcomes.count(False) == 7

        # VF-23/32: Revocation listener & CRL export/sync propagate across distributed nodes
        events: list[dict[str, str]] = []
        node1.register_revocation_listener(events.append)
        rec2 = node1.issue_consent(voice_id="v2", speaker_name="Alice", reference_audio=ref, sr=sr)
        node1.revoke_consent(rec2.consent_id, "distributed_revoke")
        assert len(events) == 1
        applied = node2.sync_revocation_list(node1.export_revocation_list())
        assert applied >= 1 and node2.is_revoked(rec2.consent_id) is True
    finally:
        guard.close()
        node1.close()
        node2.close()


def test_fastapi_voiceforensics_v3_endpoints() -> None:
    app = create_app()
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/health").json()["version"] == "3.0.0"

    ug = client.post("/api/sim/forensics/unknown-generator")
    assert ug.status_code == 200 and 0.0 <= ug.json()["auroc"] <= 1.0

    wav_b = _wav_bytes(generate_natural_like_speech(2.2, 16000, seed=7))
    rec_json = client.post(
        "/api/consent/issue",
        data={"voice_id": "v-api", "speaker_name": "Alice"},
        files={"file": ("ref.wav", wav_b, "audio/wav")},
    ).text
    cid = json.loads(rec_json)["consent_id"]
    req_json = CloneRequest(
        consent_id=cid, voice_id="v-api", purpose="personal_narration", requested_duration_s=5.0, text_to_speak="Test"
    ).model_dump_json()
    assert client.post(
        "/api/consent/authorize",
        data={"record_json": rec_json, "request_json": req_json},
        files={"file": ("cand.wav", wav_b, "audio/wav")},
    ).json()["allowed"] is True
    assert client.post("/api/consent/revoke", json={"consent_id": cid}).status_code == 200
    assert any(r["consent_id"] == cid for r in client.get("/api/consent/revocations").json())
