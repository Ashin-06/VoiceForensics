# VoiceForensics & ProvenanceLab (v5.0)

[![CI](https://github.com/Ashin-06/VoiceForensics/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashin-06/VoiceForensics/actions/workflows/ci.yml)
![Python 3.11-3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Trusted Ed25519 Signer Registry & Hash-Linked Custody (`vse-1.0`), Server-Transcribed Consent Challenges, AES-256-GCM Encrypted Biometric Templates, Multi-Window Forensic Abstention, Key-Rotated Watermarking, and Side-Channel Analysis Toolkit.**

> **Research & Legal Disclaimer:** Default deepfake detectors are calibrated on locally synthesized acoustic priors and have **not** yet been evaluated on ASVspoof 5 or In-the-Wild commercial deepfake corpora. Use `analyze_with_abstention()` for conservative abstention and do **not** present synthetic-domain outputs as standalone forensic proof.

---

## v5.0 Security & Trust Upgrades

- **Trusted Forensic Signer Registry & External Trust Anchors (`VF-36`/`VF-39`)**: `TrustedSignerRegistry` stores registered Ed25519 signers with validity windows and revocation controls (`POST /api/signers/register`, `POST /api/signers/revoke`). `POST /api/evidence/verify` verifies strictly against the registry or a caller-supplied external key — arbitrary self-signed keys embedded inside an evidence packet return `signer_trusted=False, valid=False` (`verify_self_signed_integrity_only` is separated explicitly).
- **Server-Transcribed Audio Consent Challenges (`VF-37`)**: Production `POST /api/consent/issue` **never** accepts client-supplied `spoken_transcript`; the server independently transcribes the uploaded audio (via `faster-whisper` or configured `consent_transcriber`), matches the issued one-time phrase, and binds `challenge_audio_sha256` into `SignedConsentRecord`.
- **AES-256-GCM Encrypted Biometrics & Erasure Controls (`VF-38`)**: Server-side speaker voiceprints in DuckDB (`consent_voiceprints`) are encrypted at rest with **AES-256-GCM** using `VOICEFORENSICS_BIOMETRIC_KEY` (only SHA-256 commitments appear in `SignedConsentRecord`). Supports explicit deletion (`DELETE /api/consent/{consent_id}/biometric` / `delete_biometric_data`) and expired biometric purging (`purge_expired_biometrics`).
- **Forensic Abstention (`VF-40`)**: `VoiceForensicAnalyzer.analyze_with_abstention()` compares 1.0s and 0.25s detectors alongside open-set novelty, returning `origin_classification="inconclusive_abstain"` when out-of-distribution or conflicting.

---

## Quickstart

```bash
git clone https://github.com/Ashin-06/VoiceForensics.git
cd VoiceForensics
uv sync --frozen
uv run pytest -v
```

```bash
uv run voiceforensics launder-bench
uv run voiceforensics serve --port 8003        # Hardened production API
uv run voiceforensics serve --sim --port 8003  # Isolated simulation sandbox UI
```

## Related Repositories
- **[VoiceSentinel](https://github.com/Ashin-06/VoiceSentinel)** · **[IndicVoiceSec](https://github.com/Ashin-06/IndicVoiceSec)**
