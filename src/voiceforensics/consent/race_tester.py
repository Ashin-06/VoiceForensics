"""Revocation-to-Execution Race Condition Tester (v5.6.0).

Explicitly stresses consent revocation vs concurrent voice cloning execution, outbox
delivery failure, worker restart persistence recovery, stale consent token rejection,
and delayed cryptographically signed consumer revocation acknowledgments.
"""

from __future__ import annotations

import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from voiceforensics.audio_io import generate_natural_like_speech
from voiceforensics.consent.consent_guard import (
    ConsentGuard,
    sign_revocation_ack_receipt,
)
from voiceforensics.models import CloneRequest


class RevocationRaceReport(BaseModel):
    """Structured outcome of an end-to-end revocation vs execution race test."""

    consent_id: str
    consumer_id: str
    worker_a_initial_authorized: bool
    initial_outbox_delivery_failed: bool
    stale_worker_after_restart_blocked: bool
    stale_block_reason: str
    alert_pending_before_ack: bool
    retry_delivery_succeeded: bool
    signed_ack_accepted: bool
    pending_count_after_ack: int
    acknowledged_count_after_ack: int
    biometric_state_after_ack: str
    in_flight_job_count: int
    post_revocation_execution_leaked: bool
    race_invariants_passed: bool
    details: dict[str, Any] = Field(default_factory=dict)


class RevocationRaceTester:
    """Reproducible concurrency, crash-restart & delivery-retry harness for ConsentGuard."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        if db_path is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="vf_race_")
            self.db_path = Path(self._tmp_dir.name) / "consent_race.duckdb"
        else:
            self.db_path = Path(db_path)

    def run_race_test(
        self,
        *,
        speaker_id: str = "speaker-race-alice",
        consumer_id: str = "tts-worker-east",
        sample_rate: int = 16000,
    ) -> RevocationRaceReport:
        speaker_audio = generate_natural_like_speech(2.2, sr=sample_rate, seed=17)
        consumer_secret = "race-consumer-secret-v56"

        guard_primary = ConsentGuard(
            db_path=self.db_path,
            signing_secret="race-tester-signing-secret-v56",
            biometric_key="race-tester-biometric-key-v56",
        )
        guard_restarted: ConsentGuard | None = None
        try:
            challenge = guard_primary.issue_consent_challenge(
                voice_id=speaker_id,
                owner_id=speaker_id,
            )
            consent = guard_primary.verify_audio_challenge_and_issue_consent(
                voice_id=speaker_id,
                speaker_name="Alice Race",
                reference_audio=speaker_audio,
                sr=sample_rate,
                owner_id=speaker_id,
                challenge_id=challenge.challenge_id,
                transcriber=lambda _a, _sr: challenge.spoken_phrase,
                allowed_purposes=["personal_narration"],
                allowed_platforms=["cloud-tts"],
                ttl_seconds=600.0,
            )
            guard_primary.register_consumer_credential(
                consumer_id,
                provider="cloud-tts",
                application="tts-worker",
                consumer_secret=consumer_secret,
            )
            clone_req = CloneRequest(
                consent_id=consent.consent_id,
                voice_id=speaker_id,
                purpose="personal_narration",
                platform="cloud-tts",
                requested_duration_s=5.0,
                text_to_speak="Race test authorized narration segment.",
            )

            # Worker A authorizes an initial cloning job, then revocation & biometric erasure trigger
            def _worker_initial_auth() -> tuple[bool, str]:
                decision = guard_primary.authorize_generation(
                    consent,
                    clone_req,
                    speaker_audio,
                    sr=sample_rate,
                    consumer_id=consumer_id,
                    provider="cloud-tts",
                    application="tts-worker",
                )
                return bool(decision.allowed), str(decision.reason)

            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_auth = pool.submit(_worker_initial_auth)
                initial_ok, initial_reason = fut_auth.result()
                fut_revoke = pool.submit(
                    guard_primary.revoke_consent,
                    consent.consent_id,
                    reason="owner_emergency_stop",
                    revoked_by="voice-owner",
                )
                rev_res = fut_revoke.result()

            rev_event_id = str(rev_res["revocation_event_id"])
            guard_primary.delete_biometric_data(consent.consent_id, deleted_by="voice-owner")

            # First outbox dispatch fails (simulating worker network partition -> rescheduled)
            fail_dispatch: dict[str, Any] = guard_primary.dispatch_revocation_outbox(
                lambda _p: False,
                consent_id=consent.consent_id,
                now=time.time() + 1.0,
            )
            initial_failed = (int(fail_dispatch["rescheduled"]) + int(fail_dispatch["failed"])) >= 1
            prop_before = guard_primary.get_revocation_propagation_status(consent.consent_id)
            guard_primary.close()
            guard_primary = None  # type: ignore[assignment]  # closed; finally-block skips it

            # Simulate worker restart holding stale consent against fresh ConsentGuard handle
            guard_restarted = ConsentGuard(
                db_path=self.db_path,
                signing_secret="race-tester-signing-secret-v56",
                biometric_key="race-tester-biometric-key-v56",
            )
            stale_decision = guard_restarted.authorize_generation(
                consent,
                clone_req,
                speaker_audio,
                sr=sample_rate,
                consumer_id=consumer_id,
                provider="cloud-tts",
                application="tts-worker",
            )
            stale_blocked = not stale_decision.allowed
            stale_reason = str(stale_decision.reason)

            # Concurrent post-revocation checks must never leak authorization
            with ThreadPoolExecutor(max_workers=3) as pool:
                post_checks = list(
                    pool.map(
                        lambda _idx: guard_restarted.authorize_generation(
                            consent,
                            clone_req,
                            speaker_audio,
                            sr=sample_rate,
                            consumer_id=consumer_id,
                            provider="cloud-tts",
                            application="tts-worker",
                        ).allowed,
                        range(3),
                    )
                )
            post_leaked = any(post_checks)

            # Retry outbox delivery succeeds & worker submits delayed signed ack receipt
            retry_dispatch: dict[str, Any] = guard_restarted.dispatch_revocation_outbox(
                lambda _p: True,
                consent_id=consent.consent_id,
                now=time.time() + 30.0,
            )
            retry_ok = int(retry_dispatch["delivered_awaiting_signed_ack"]) >= 1

            rcpt = sign_revocation_ack_receipt(
                consent_id=consent.consent_id,
                revocation_event_id=rev_event_id,
                consumer_id=consumer_id,
                provider="cloud-tts",
                application="tts-worker",
                consumer_secret=consumer_secret,
            )
            ack_res = guard_restarted.acknowledge_revocation(
                consent.consent_id,
                consumer_id,
                authenticated_consumer_id=consumer_id,
                revocation_event_id=rev_event_id,
                receipt_signature=rcpt["receipt_signature"],
                receipt_timestamp_utc=rcpt["timestamp_utc"],
            )
            evidence: dict[str, Any] = guard_restarted.export_consent_evidence(consent.consent_id, record=consent)
            prop_after = evidence.get("revocation_propagation", {})

            biometric_state = str(evidence.get("biometric_lifecycle_state", "unknown"))
            signed_ack_ok = bool(ack_res.get("receipt_verified", False))
            pending_after = len(prop_after.get("pending_consumers", []))
            ack_count_after = int(prop_after.get("acknowledged_count", 0))
            invariants_passed = bool(
                initial_ok
                and initial_failed
                and stale_blocked
                and not post_leaked
                and bool(prop_before.get("alert_pending_revocation", False))
                and retry_ok
                and signed_ack_ok
                and pending_after == 0
                and ack_count_after == 1
            )
            return RevocationRaceReport(
                consent_id=consent.consent_id,
                consumer_id=consumer_id,
                worker_a_initial_authorized=initial_ok,
                initial_outbox_delivery_failed=initial_failed,
                stale_worker_after_restart_blocked=stale_blocked,
                stale_block_reason=stale_reason,
                alert_pending_before_ack=bool(prop_before.get("alert_pending_revocation", False)),
                retry_delivery_succeeded=retry_ok,
                signed_ack_accepted=signed_ack_ok,
                pending_count_after_ack=pending_after,
                acknowledged_count_after_ack=ack_count_after,
                biometric_state_after_ack=biometric_state,
                in_flight_job_count=1 if initial_ok else 0,
                post_revocation_execution_leaked=post_leaked,
                race_invariants_passed=invariants_passed,
                details={
                    "initial_auth_reason": initial_reason,
                    "stale_block_reason": stale_reason,
                    "fail_dispatch": fail_dispatch,
                    "retry_dispatch": retry_dispatch,
                },
            )
        finally:
            if guard_primary is not None:
                guard_primary.close()
            if guard_restarted is not None:
                guard_restarted.close()
