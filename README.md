# VoiceForensics & ProvenanceLab (v2.0)

[![CI](https://github.com/Ashin-06/VoiceForensics/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashin-06/VoiceForensics/actions/workflows/ci.yml)
![Python 3.11-3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Calibrated Deepfake & Fine-Grained Splice Forensics, Sync-Recovering Watermark Laundering Lab, Hardened SSML/Unicode TTS Sanitizer, Tri-State Silence-Exploit Guardrail, Session-Disjoint Traffic Side-Channel Lab, and Biometric-Bound ConsentGuard.**

---

## v2.0 Forensic & Security Upgrades

- **Calibrated Classifier + Decoupled OOD + Fine Splice Localization (`VF-01`..`VF-05`)**: Uses `CalibratedClassifierCV` with held-out Brier score and Expected Calibration Error (`CalibrationMetrics`), standardized-space nearest-neighbor OOD decoupling (`uncertain_open_set`), and `0.25s`/`0.05s` fine-grained `SpliceBoundaryEstimate` localization. Acoustic jitter/shimmer/SNR metrics are explicitly labeled as proxy descriptors. Supports `fit_from_directories(human_dir, synthetic_dir)`.
- **Cryptographic Keyed Watermark + Crop Sync Recovery (`VF-06`/`VF-07`)**: Ephemeral/env-provisioned secrets (`VOICEFORENSICS_WM_SECRET`), full 256-bit HMAC-SHA256 `SeedSequence`, frame-offset synchronization search across cropped audio, and Bonferroni-corrected statistical p-values.
- **Sequence-Aware Laundering Evidence (`VF-16`)**: Separates `content_similarity_score` (SequenceMatcher + bigram Jaccard) from `origin_laundering_evidence` rather than conflating shared wording with common origin.
- **Hardened `TTSOutputSanitizer` (`VF-11`/`VF-12`)**: Real `HTMLParser` + entity-unescape stripping across all non-allowlisted tags (including bare `<sub>`, `<audio>`, and `&lt;sub&gt;`), plus script-aware mixed-script homoglyph normalization that leaves pure Cyrillic/Greek/Indic text intact.
- **Tri-State `SilenceHallucinationGuard` (`VF-14`)**: `allow` | `review_uncertain` (preserves quiet genuine speech) | `drop_phantom`, plus `POST /api/silence/analyze` running real `faster-whisper` on uploaded audio.
- **Session-Disjoint Side-Channel Lab (`VF-15`)**: Evaluates encrypted VBR packet leakage vs `ConstantRatePadder` with `GroupKFold` across independent sessions.
- **Biometric-Mandatory `ConsentGuard` (`VF-08`..`VF-10`)**: Ephemeral/env signing secret, mandatory candidate voiceprint verification (`MISSING_BIOMETRIC_REFERENCE` fail-closed), DuckDB `max_generations` quota enforcement, and production lifecycle routes (`/api/consent/issue`, `/api/consent/authorize`, `/api/consent/revoke`).

---

## Experimental Validation & Known Limitations

- **What uses real models/data**: Neural watermarking & laundering trials use real `edge-tts` (`en-IN-NeerjaNeural` → `faster-whisper-tiny` → `en-US-GuyNeural`) and real PyAV MP3/G.711 transformations; `POST /api/silence/analyze` runs real `faster-whisper`.
- **What is synthetic/simulated**:
  - The default `VoiceForensicAnalyzer` priors (`evaluation_domain="synthetic_acoustic_priors"`) are calibrated on locally synthesized formant/vocoder audio, **not** ASVspoof or commercial deepfake corpora — use `fit_from_directories(...)` on real human/TTS datasets before production deployment.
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
