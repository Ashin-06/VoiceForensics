# VoiceForensics & ProvenanceLab (v5.3)

[![CI](https://github.com/Ashin-06/VoiceForensics/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashin-06/VoiceForensics/actions/workflows/ci.yml)
![Python 3.11-3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Selective-Coverage External Evaluator, Strong-Identity Consent API with Consumer Revocation Propagation, Durable `TrustedSignerRegistry`, and Redacted Case Dossiers.**

> **Research & Legal Disclaimer:** Default deepfake detectors are calibrated on locally synthesized acoustic priors and have **not** yet been evaluated on ASVspoof 5 or In-the-Wild commercial deepfake corpora. `ExternalDatasetEvaluator` strictly evaluates non-abstained samples and keeps `external_benchmark_certified=False` unless independently audited.

---

## v5.3 Security, Trust & Validation Upgrades

- **Honest Selective External Evaluation (`VF-47`/`VF-48`)**: `ExternalDatasetEvaluator` computes AUROC (+95% bootstrap CI), EER, Brier score, and selective risk strictly over **non-abstained** predictions, separately reporting `coverage`, `abstention_rate`, `duplicate_audio_count`, `speaker_overlap_detected`, manifest SHA-256, and `per_generator`/`per_speaker`/`per_condition` slices.
- **API-Exposed Strong Identity Assurance & Fail-Closed Anti-Spoof (`VF-49`)**: `POST /api/consent/issue` accepts `prior_reference_file`, `independent_identity_ref`, and `require_strong_identity`; default anti-spoof screening fails closed on `inconclusive_abstain` or `uncertain_open_set` challenge audio (`likely_human` required).
- **Consent Event Ledger & Downstream Revocation Propagation (`VF-50`)**: Persists every issuance, generation, consumer registration, revocation dispatch, and downstream acknowledgement in DuckDB (`consent_events` & `consent_consumers`), exposed via `POST /api/consent/acknowledge-revocation` and `GET /api/consent/{consent_id}/evidence`.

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
