# VoiceForensics & ProvenanceLab (v3.0)

[![CI](https://github.com/Ashin-06/VoiceForensics/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashin-06/VoiceForensics/actions/workflows/ci.yml)
![Python 3.11-3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Group-Disjoint Calibrated Deepfake & 0.25s Splice Forensics, Tamper-Evident Chain of Custody (`vse-1.0`), Key-Rotated Watermark Laundering Lab, Provider-Dialect TTS Security Gateway, Tri-State Silence Guard, Session-Disjoint Side-Channel Lab, and Transactional ConsentGuard.**

> **Research Status Notice:** VoiceForensics is an advanced experimental forensic research toolkit — not a certified forensic product or production deepfake detector. See *Experimental Validation & Known Limitations* below for exact boundaries.

---

## v3.0 Forensic & Security Upgrades

- **Zero-Leakage Group-Disjoint Calibration & `0.25s` Short-Window Splice Model (`VF-17`/`VF-18`/`VF-19`/`VF-26`)**:
  - Splits base recording identities *before* augmentation into strictly disjoint Train, Calibration (Platt sigmoid), and Test partitions (`split_strategy="group_disjoint_train_cal_test"`).
  - Trains and calibrates a dedicated `0.25s` short-window classifier for fine-grained `SpliceBoundaryEstimate` refinement plus a calibrated logistic boundary-confidence mapper.
  - Includes `evaluate_unknown_generator()` to test generalization against an unseen neural-vocoder generator held out from training/calibration.
- **Tamper-Evident Voice Evidence Chain of Custody (`VF-35`, `VoiceEvidencePackager`)**: Packages every `ForensicEvidenceReport` with `vse-1.0` SHA-256 recording hash, tool versions, transformations detected, calibration uncertainty note, UTC timestamp, and HMAC-SHA256 signature.
- **Watermark KeyRing & Rotation (`VF-21`)**: `WatermarkKeyRing` supports versioned key IDs (`dsss-v2`), key rotation, crop-sync offset search, and multi-key Bonferroni-corrected detection.
- **Transactional Quotas & Distributed Revocation Sync (`VF-22`/`VF-23`/`VF-31`/`VF-32`)**: `ConsentGuard` executes atomic DuckDB `BEGIN TRANSACTION` quota slot reservations under `threading.Lock()` plus signed revocation listeners (`register_revocation_listener`) and CRL export/sync (`/api/consent/revocations`).
- **Provider-Dialect SSML Sanitizer & `TTSSecurityGateway` (`VF-24`)**: Supports `azure_ssml`, `polly_ssml`, `google_ssml`, `elevenlabs`, fails closed on malformed XML/unbalanced tags (`parser_failed_closed=True`), and wraps pre-synthesis checks in `TTSSecurityGateway`.

---

## Experimental Validation & Known Limitations

- **What uses real models/data**: Neural watermarking & laundering trials use real `edge-tts` (`en-IN-NeerjaNeural` → `faster-whisper-tiny` → `en-US-GuyNeural`) and real PyAV MP3/G.711 transformations; `POST /api/silence/analyze` runs real `faster-whisper`.
- **What is synthetic/simulated**:
  - Default `VoiceForensicAnalyzer` priors (`evaluation_domain="synthetic_acoustic_priors"`) are calibrated on group-disjoint locally synthesized formant/vocoder audio, **not** ASVspoof or commercial deepfake corpora — use `fit_from_directories(...)` on real human/TTS datasets before deployment.
  - `evaluate_unknown_generator()` tests an unseen local vocoder archetype rather than external commercial TTS systems.
  - `TrafficSideChannelLab` evaluates synthetic VBR packet archetypes (`simulation_mode="synthetic_vbr_archetypes_session_disjoint_cv"`), not live WebRTC packet captures.

---

## Quickstart

```bash
git clone https://github.com/Ashin-06/VoiceForensics.git
cd VoiceForensics
uv sync
uv run pytest -v
```

```bash
uv run voiceforensics launder-bench
uv run voiceforensics sidechannel-bench
uv run voiceforensics consent-demo
uv run voiceforensics serve --port 8003
```

## Related Repositories
- **[VoiceSentinel](https://github.com/Ashin-06/VoiceSentinel)** · **[IndicVoiceSec](https://github.com/Ashin-06/IndicVoiceSec)**
