# VoiceForensics & ProvenanceLab (v4.0)

[![CI](https://github.com/Ashin-06/VoiceForensics/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashin-06/VoiceForensics/actions/workflows/ci.yml)
![Python 3.11-3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Ed25519 Hash-Linked Evidence Packaging (`vse-1.0`), Challenge-Verified & Hash-Only Biometric ConsentGuard, Key-Rotated Spread-Spectrum Watermarking, Provider-Dialect SSML Security Gateway, and Group-Disjoint Deepfake Calibration Research Toolkit.**

> **Research & Legal Disclaimer:** Default deepfake classifiers are calibrated on locally synthesized acoustic priors and have **not** yet been evaluated on ASVspoof 5 or In-the-Wild commercial deepfake corpora. Do **not** present synthetic-domain outputs as standalone forensic or legal proof.

---

## v4.0 Live Red-Team Remediation

- **Universal Route Authentication & Isolated Simulation App**: Production `create_app()` has **zero `/api/sim/*` routes** and requires `X-API-Token`/`X-Admin-Token` with granular RBAC on every endpoint except minimal `GET /health` (`{"status": "ok", "service": "voiceforensics", "version": "4.0.0"}`). Demo/simulation endpoints run exclusively in `create_sim_app()` (`voiceforensics serve --sim`).
- **Redesigned Consent Issuance, Quota & Revocation Security**:
  - `POST /api/consent/issue` requires a live one-time `POST /api/consent/challenge` phrase spoken by the authenticated owner, rejects out-of-policy purposes (e.g. `political_ad`), clamps `max_duration_s <= 120` and `max_generations <= 1000`, and verifies non-silent reference audio.
  - **No Biometric Template Leakage**: `SignedConsentRecord` carries only `voiceprint_sha256`; raw float embeddings remain encrypted/isolated inside server-side `consent_voiceprints`.
  - **Anti-Quota-Bypass & Append-Only Revocation**: Tracks cumulative per-`voice_id` usage in `voice_quota_usage` inside the DuckDB transaction so re-issuing consent cannot reset quotas. `revoke_consent` is append-only (never overwrites prior timestamp/reason).
- **Ed25519 Asymmetric, Hash-Linked Chain of Custody (`VoiceEvidencePackager`)**:
  - Hashes **both** `original_file_sha256` (raw uploaded bytes) and `decoded_pcm_sha256`, links three custody events (`audio_ingested` → `forensic_analyzed` → `report_sealed`), and signs with **Ed25519** (`verify_chain_with_public_key` / `POST /api/evidence/verify` works with ONLY `public_key_pem`).
- **Fail-Fast `production_mode=True` & Decoded Audio Cap**: Refuses to start with `:memory:` DuckDB or ephemeral keys when `production_mode=True`; caps decoded audio at `120s` and maps malformed inputs to clean HTTP `400`/`422`.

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
