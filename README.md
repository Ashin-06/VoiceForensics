# VoiceForensics & ProvenanceLab (v5.9)

[![CI](https://github.com/Ashin-06/VoiceForensics/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashin-06/VoiceForensics/actions/workflows/ci.yml)
![Python 3.11-3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Revocation-to-Execution Race Tester (`RevocationRaceTester`), Hardened Cascade Lab (`VF-56`–`VF-58`), Nonce-CSP Case Workbench (`VF-59`), Verifiable Consumer Revocation Network (`VF-51`–`VF-53`), and Leakage-Free Evaluation (`VF-54`–`VF-55`).**

> **Research & Legal Disclaimer:** Default deepfake detectors are calibrated on locally synthesized acoustic priors and have **not** yet been evaluated on ASVspoof 5 or In-the-Wild commercial deepfake corpora. `ExternalDatasetEvaluator` strictly rejects duplicate audio and cross-partition speaker leakage by default, evaluates non-abstained samples only, and keeps `external_benchmark_certified=False` unless independently audited.

---

## v5.9 Identity Assurance Policy & Deletion Evidence

- **Minimum identity assurance per request.** `ConsentGuard(min_assurance_commercial="L2", min_assurance_by_purpose={...})` blocks under-assured consents (`IDENTITY_ASSURANCE_TOO_LOW`). Every `ConsentDecision` records the assurance level. In the API, set `VOICEFORENSICS_MIN_ASSURANCE_COMMERCIAL`.
- **Signed evidence bundles include a `deletion_evidence` ladder:** revocation received, generation disabled, active biometrics deleted, consumers acknowledged, and explicitly *unverifiable* derived-artifact and backup deletion. `deletion_independently_verified` is never claimed.
- **CI audits locked dependencies with pip-audit.**

## v5.8 Audit Fixes

- **Revocation wins the race.** Generation reservation re-checks revocation inside the same locked transaction (`CONSENT_REVOKED`).
- **Exactly-once outbox claims.** Dispatch claims rows atomically (`PROCESSING`, with lease owner and expiry). Expired leases are reclaimed after a crash, and results apply only while the dispatcher still holds the lease.
- **Strict consent phrases.** The challenge words and PIN must appear verbatim, contiguous and in order; only the boilerplate tolerates one ASR slip.
- **Ultrasonic screening is part of investigations.** `investigate(..., wideband_audio=, wideband_sr=)`, the CLI (which decodes at the native rate) and `POST /api/forensics/inaudible` all run it. Every report says whether audio was actually screened (`not_evaluated`, `insufficient_bandwidth`, `insufficient_audio`, `invalid_input`). A detection also requires a narrow carrier (>= 20 dB prominence), and recovered audio is reported as a hashed *candidate*.
- **Proxy-aware rate limits use the trusted hop** (last `X-Forwarded-For` entry).

**Still research-grade (roadmap):** acoustic detectors are calibrated on synthetic priors and have not been evaluated on ASVspoof 5 or in-the-wild corpora. The ultrasonic detector is validated on synthetic AM signals only. Revocation acknowledgments are signed consumer assertions, not proof of deletion.

## v5.7 Inaudible Command Injection

`detect_inaudible_injection(audio, sr)` flags DolphinAttack-style commands amplitude-modulated onto a >20 kHz carrier (needs >= 44.1 kHz audio) and returns the recovered command at 16 kHz for ASR and evidence. Lower sample rates report `insufficient_bandwidth` rather than a false "clean".

## v5.6 Race Testing, Hardened Cascade & Nonce-CSP Workbench

- **Revocation-to-Execution Race Tester (`RevocationRaceTester`)**: Concurrently races voice cloning authorization against consent revocation, simulated outbox webhook failure, worker restart with stale consent rejection, retry webhook dispatch, and cryptographically signed consumer acknowledgments (`race_invariants_passed`).
- **Cascade Schema & Baseline Hardening (`VF-56`–`VF-58`)**: Enforces strict `CascadeStageKind` enum and finite parameter validation, executes a Stage 0 `baseline_embedded` check prior to DSP degradation, hashes `input_sha256`/`output_sha256` per stage, and separates `watermark_survived`, `rhythm_signature_survived`, `forensic_classifier_survived`, and `overall_provenance_survived`.
- **Nonce-CSP Interactive Workbench (`VF-59`)**: Replaces `'unsafe-inline'` and inline `onclick` attributes with a fresh cryptographic CSP nonce per export, `data-filter` + `addEventListener`, and HTML-escaped telemetry counters.

## v5.5 Cascade Provenance & Interactive Workbench Upgrades

- **Multi-Stage Laundering Cascade Lab (`ProvenanceCascadeBench`)**: Evaluates cumulative real DSP/channel transforms (`g711_8khz` -> `dynamic_compress` -> `room_reverb` -> `noise_snr` -> `pitch_shift` -> `speed_warp`) and pinpoints the exact breakdown stages (`watermark_break_stage`, `forensic_evasion_stage`, `abstention_triggered_stage`).
- **Interactive Forensic Case Workbench (`export_interactive_workbench_html`)**: Exports a CSP-hardened self-contained HTML investigator workbench combining SVG timelines, interactive evidence-kind filtering (`cryptographic_fact` vs `algorithmic_estimate`), consent revocation outbox receipts, cascade survival curves, and linked `vsif-1.0` incidents.

## v5.4 Security, Trust & Validation Upgrades

- **Verifiable Authenticated Consumer Acknowledgments (`VF-51`/`VF-52`)**: `POST /api/consent/acknowledge-revocation` requires dedicated per-consumer credentials (`consumer_identities`) rather than ordinary `consent_authorize` tokens, enforces consumer principal binding (`CONSUMER_PRINCIPAL_MISMATCH`), verifies HMAC-SHA256 challenge-bound receipts (`sign_revocation_ack_receipt`), rejects pre-revocation or event-mismatched acks, and persists append-only immutable rows in `revocation_acknowledgments`.
- **Durable Revocation Outbox & Delivery Retry (`VF-53`)**: `revoke_consent()` queues `PENDING` records in `revocation_outbox` per registered consumer; `dispatch_revocation_outbox()` delivers with exponential backoff and keeps delivery transmission status strictly separated from verified consumer-signed enforcement receipts (`alert_pending_revocation=True`).
- **Strict Leakage-Free External Manifest Evaluation (`VF-54`)**: `validate_external_manifest()` verifies file paths, duplicates, cross-partition speaker overlap, source/license metadata, and optional Ed25519 manifest signatures; `ExternalDatasetEvaluator` rejects duplicate audio and cross-partition speaker leakage by default (`invalid_leakage_or_duplicates`) and attaches per-generator / per-condition 95% CIs.
- **Accurate Biometric Lifecycle & Expiry Erasure Logs (`VF-55`)**: Both explicit deletion and `purge_expired_biometrics()` log per-consent entries in `biometric_erasure_log` and `consent_events`; `export_consent_evidence()` reports `biometric_lifecycle_state`, `erasure_audit_records`, retained audit artifacts, and an explicit external-backup disclaimer.
- **v5.3 Upgrades Preserved (`VF-47`–`VF-50`)**: Selective non-abstained evaluation metrics, fail-closed `likely_human` consent screening, durable `TrustedSignerRegistry` key rotation, and redacted CSP case dossiers.

- **Durable `TrustedSignerRegistry` & Immutable Signer Rotation (`VF-41`/`VF-42`)**: Persists signers, key fingerprints (`sha256`), key validity windows, and an immutable `signer_audit_events` log in DuckDB; `register_signer()` rejects silent overwrites (`ValueError`), while `rotate_signer_key()` (`POST /api/signers/rotate`) records explicit rotations while preserving non-revoked historical keys.
- **Layered Consent Identity Assurance (`VF-43`)**: `verify_audio_challenge_and_issue_consent()` pairs server-side ASR phrase matching with anti-spoof synthetic/splice screening, optional prior-voiceprint matching (`prior_reference_audio`), external identity binding (`independent_identity_ref`), and explicit `identity_assurance_level` (`L1_challenge_and_antispoof`, `L2_prior_voiceprint_verified`, `L3_independent_id_and_biometric`).
- **Granular Trust Status & Redacted Case Dossiers (`VF-44`/`VF-45`)**: `VoiceInvestigator` produces `EvidenceTrustStatus` cleanly separating self-signed cryptographic integrity from external `TrustedSignerRegistry` trust and timestamp verification. `export_case_report_html()` enforces CSP headers, redacts PII emails/phones by default, supports `restricted_mode=True`, and writes a `.manifest.json` audit file.
- **Honest External Dataset Evaluation Harness (`VF-46`)**: `ExternalDatasetEvaluator` evaluates real on-disk WAV/FLAC/OGG manifests (`ExternalEvalSample`) reporting AUROC, EER, Brier score, abstention rate, and per-generator breakdown without synthetic score inflation.
- **Trusted Forensic Signer Registry & External Trust Anchors (`VF-36`/`VF-39`)**: `TrustedSignerRegistry` stores registered Ed25519 signers with validity windows and revocation controls (`POST /api/signers/register`, `POST /api/signers/revoke`). `POST /api/evidence/verify` verifies strictly against the registry or a caller-supplied external key — arbitrary self-signed keys embedded inside an evidence packet return `signer_trusted=False, valid=False` (`verify_self_signed_integrity_only` is separated explicitly).
- **Server-Transcribed Audio Consent Challenges (`VF-37`)**: Production `POST /api/consent/issue` **never** accepts client-supplied `spoken_transcript`; the server independently transcribes the uploaded audio (via `faster-whisper` or configured `consent_transcriber`), matches the issued one-time phrase, and binds `challenge_audio_sha256` into `SignedConsentRecord`.
- **AES-256-GCM Encrypted Biometrics & Erasure Controls (`VF-38`)**: Server-side speaker voiceprints in DuckDB (`consent_voiceprints`) are encrypted at rest with **AES-256-GCM** using `VOICEFORENSICS_BIOMETRIC_KEY` (only SHA-256 commitments appear in `SignedConsentRecord`). Supports explicit deletion (`DELETE /api/consent/{consent_id}/biometric` / `delete_biometric_data`) and expired biometric purging (`purge_expired_biometrics`).
- **Forensic Abstention (`VF-40`)**: `VoiceForensicAnalyzer.analyze_with_abstention()` compares 1.0s and 0.25s detectors alongside open-set novelty, returning `origin_classification="inconclusive_abstain"` when out-of-distribution or conflicting.

---

## Quickstart

```python
from voiceforensics import VoiceInvestigator, export_case_report_html

report = VoiceInvestigator().investigate(audio, sr=16000, source_label="sample.wav")
export_case_report_html(report, "dossier.html")
```

```bash
git clone https://github.com/Ashin-06/VoiceForensics.git
cd VoiceForensics
uv sync --frozen
uv run pytest -v
```

```bash
uv run voiceforensics investigate path/to/clip.wav --html reports/dossier.html
uv run voiceforensics launder-bench
uv run voiceforensics serve --port 8003        # Hardened production API
uv run voiceforensics serve --sim --port 8003  # Isolated simulation sandbox UI
```

## Related Repositories
- **[VoiceSentinel](https://github.com/Ashin-06/VoiceSentinel)** · **[IndicVoiceSec](https://github.com/Ashin-06/IndicVoiceSec)**

## Docker

```bash
docker build -t voiceforensics .
docker run -p 8003:8003 -e VOICEFORENSICS_ENV=production ... voiceforensics
```

Prebuilt images: `ghcr.io/ashin-06/voiceforensics:latest` (published on each `v*` tag). `GET /metrics` serves Prometheus counters (auth required); every response carries `X-Request-ID` and one JSON access-log line.

Production mode refuses to start without its required secrets (see the API section). Failed logins are limited to 30 per minute per client IP.
