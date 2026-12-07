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
