import threading
import time

from voiceforensics.consent.consent_guard import ConsentGuard


def test_revocation_committed_after_early_check_still_blocks_reservation():
    g = ConsentGuard()
    with g._lock, g._conn() as con:
        con.execute("INSERT INTO consent_revocations VALUES ('c1', 'ev1', 'now', 'test', 'owner')")
    ok, _used, code = g._reserve_generation_slot("c1", "voice-1", max_generations=5)
    assert not ok and code == "CONSENT_REVOKED"


def test_outbox_rows_are_claimed_by_exactly_one_dispatcher(tmp_path):
    g = ConsentGuard(db_path=str(tmp_path / "c.duckdb"))
    with g._lock, g._conn() as con:
        for i in range(5):
            con.execute(
                "INSERT INTO revocation_outbox (outbox_id, consent_id, revocation_event_id, consumer_id, status,"
                " attempt_count, next_retry_at, created_at) VALUES (?, 'c1', 'ev1', ?, 'PENDING', 0, 0, 'now')",
                [f"o{i}", f"consumer-{i}"],
            )
    delivered: list[str] = []
    lock = threading.Lock()

    def deliver(payload: dict[str, str]) -> bool:
        time.sleep(0.02)
        with lock:
            delivered.append(payload["outbox_id"])
        return True

    threads = [threading.Thread(target=g.dispatch_revocation_outbox, args=(deliver,)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(delivered) == [f"o{i}" for i in range(5)], delivered  # each exactly once


def test_expired_lease_is_reclaimed_after_a_crash(tmp_path):
    g = ConsentGuard(db_path=str(tmp_path / "c.duckdb"))
    with g._lock, g._conn() as con:
        con.execute(
            "INSERT INTO revocation_outbox (outbox_id, consent_id, revocation_event_id, consumer_id, status,"
            " attempt_count, next_retry_at, created_at, lease_owner, lease_until)"
            " VALUES ('o1', 'c1', 'ev1', 'k', 'PROCESSING', 0, 0, 'now', 'dead-worker', 10)"
        )
    res = g.dispatch_revocation_outbox(lambda _p: True, now=100.0)
    assert res["delivered_awaiting_signed_ack"] == 1


def test_consent_phrase_requires_challenge_tokens_in_order():
    from voiceforensics.consent.consent_guard import _phrase_matches

    exp = "I authorize voice cloning under code amber falcon river 4821"
    assert _phrase_matches(exp, exp)
    assert _phrase_matches("i authorise voice cloning under code amber falcon river 4821", exp)  # prefix slip
    assert not _phrase_matches("I authorize voice cloning under code river falcon amber 4821", exp)  # reordered
    assert not _phrase_matches("I authorize voice cloning under code amber falcon 4821", exp)  # missing word
    assert not _phrase_matches("code amber falcon river 4821", exp)  # boilerplate missing


def test_commercial_generation_requires_configured_identity_assurance():
    from voiceforensics.audio_io import generate_natural_like_speech
    from voiceforensics.models import CloneRequest

    sp = generate_natural_like_speech(2.0, 16000, seed=12)
    for min_level, allowed in ((None, True), ("L2", False)):
        g = ConsentGuard(min_assurance_commercial=min_level)
        rec = g.issue_consent("v1", "Alice", sp, allowed_purposes=["dubbing"], commercial_allowed=True)
        req = CloneRequest(consent_id=rec.consent_id, voice_id="v1", purpose="dubbing", is_commercial=True,
                           requested_duration_s=5.0, text_to_speak="hello")
        dec = g.authorize_generation(rec, req, candidate_reference_audio=sp)
        assert dec.allowed is allowed, dec
        assert dec.identity_assurance_level == rec.identity_assurance_level
        if not allowed:
            assert any(v.startswith("IDENTITY_ASSURANCE_TOO_LOW") for v in dec.violated_checks)


def test_evidence_bundle_states_what_deletion_can_be_shown():
    from voiceforensics.audio_io import generate_natural_like_speech

    g = ConsentGuard()
    rec = g.issue_consent("v2", "Bob", generate_natural_like_speech(2.0, 16000, seed=3))
    before = g.export_consent_evidence(rec.consent_id, record=rec)["deletion_evidence"]
    assert before["revocation_received"] is False and before["deletion_independently_verified"] is False
    g.revoke_consent(rec.consent_id, reason="owner request")
    g.delete_biometric_data(rec.consent_id, deleted_by="voice-owner")
    after = g.export_consent_evidence(rec.consent_id, record=rec)["deletion_evidence"]
    assert after["revocation_received"] and after["generation_disabled"] and after["active_biometrics_deleted"]
    assert after["derived_artifacts_deleted"] == "unverifiable_from_this_system"
