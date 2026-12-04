# VoiceForensics & ProvenanceLab (v5.1)

[![CI](https://github.com/Ashin-06/VoiceForensics/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashin-06/VoiceForensics/actions/workflows/ci.yml)
![Python 3.11-3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Unified Forensic Case Dossiers (`VoiceInvestigator` + HTML/SVG Timeline), Trusted Ed25519 Signer Registry (`vse-1.0`), Server-Transcribed Consent Challenges & Compliance Exports, AES-256-GCM Encrypted Biometric Templates, Multi-Window Abstention, Key-Rotated Watermarking, and Side-Channel Analysis.**

> **Research & Legal Disclaimer:** Default deepfake detectors are calibrated on locally synthesized acoustic priors and have **not** yet been evaluated on ASVspoof 5 or In-the-Wild commercial deepfake corpora. Use `analyze_with_abstention()` or `VoiceInvestigator` for conservative abstention and do **not** present synthetic-domain outputs as standalone forensic proof.

---

## v5.1 Security & Investigator Upgrades

- **Unified `VoiceInvestigator` & Self-Contained HTML Case Dossier**: Combines abstention-aware deepfake/splice scoring, watermark probing, silence-exploit checking, a Multi-Stage Provenance Graph, inline SVG manipulation timeline (`export_case_report_html`), and Ed25519 custody chain via CLI (`voiceforensics investigate clip.wav --html dossier.html`) or SDK.
- **Compliance & Erasure Audit Bundles (`ConsentGuard.export_consent_evidence`)**: Exports HMAC-signed consent usage, revocation, and biometric erasure verification proofs (`biometric_enrolled`, `biometric_erased`, `voiceprint_sha256`).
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
