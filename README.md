# VoiceForensics & ProvenanceLab

[![CI](https://github.com/Ashin-06/VoiceForensics/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashin-06/VoiceForensics/actions/workflows/ci.yml)
![Python 3.11-3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Telephony-Resilient Deepfake & Splice Forensics, Neural ASR→TTS Watermark Laundering Lab, TTS Output-Channel Sanitizer, Streaming Silence-Exploit Guardrail, Encrypted Traffic Side-Channel Lab, and ConsentGuard Voice Cloning Protocol.**

---

## Six Integrated Security & Forensics Modules

1. **LFCC & Splice-Localized Deepfake Forensics (`VoiceForensicAnalyzer`)**
   - Extracts Linear Frequency Cepstral Coefficients (LFCCs), silence-floor dB, micro-prosodic F0 jitter/shimmer, effective bandwidth, and SNR.
   - Combines calibrated `LogisticRegression` scoring, `IsolationForest` open-set novelty detection, and sliding-window splice-boundary localization (`likely_human`, `likely_synthetic`, `spliced_hybrid`, `uncertain_open_set`).
2. **Watermark vs. Neural ASR→TTS Laundering Lab (`ProvenanceLaunderingLab`)**
   - Benchmarks keyed 1200–3400 Hz DSSS spread-spectrum watermarking (with binomial p-value) against 8 kHz G.711 µ-law PSTN, PyAV MP3 compression, additive noise, speed/pitch shift, and **`edge-tts -> faster-whisper -> edge-tts` semantic laundering**.
   - Pairs acoustic watermarking with `RhythmProvenanceEngine` (IOI rhythm histogram + F0 macro-contour + canonical lexical SimHash) to flag provenance laundering even after full re-synthesis.
3. **TTS Output-Channel Sanitizer (`TTSOutputSanitizer`)**
   - Strips SSML `<sub alias>`, `<phoneme>`, `<audio src>`, inline neural control tags (`[whisper]`, `<|angry|>`), invisible BiDi overrides, and Cyrillic/Greek homoglyphs; audits custom pronunciation dictionaries for polarity/numeric poisoning.
4. **Streaming Silence-Exploit Guardrail (`SilenceHallucinationGuard`)**
   - Suppresses phantom Whisper/ASR transcripts emitted on near-silent modulated static or low-SNR frames.
5. **Encrypted Voice-Agent Traffic Side-Channel Lab (`TrafficSideChannelLab`)**
   - Quantifies VBR packet-size & inter-arrival timing leakage across streaming voice responses vs `ConstantRatePadder` defense.
6. **ConsentGuard (`ConsentGuard`)**
   - Cryptographically signed (HMAC-SHA256), purpose-scoped, voiceprint-bound, DuckDB-revocable runtime consent verification on every voice-cloning synthesis request.

---

## Observed Experimental Results

- **Neural Provenance Laundering (`edge-tts:en-IN-NeerjaNeural` → `faster-whisper` → `GuyNeural`)**:
  - DSSS watermark survived `pstn_g711_8khz`, `mp3_32kbps_lossy`, and `additive_noise_15db` (`BER=0.000`, `WM Detected=True`).
  - Under `asr_tts_semantic_laundering`, acoustic watermark collapsed (`BER=0.438`, `WM Detected=False`), while Rhythm+Lexical provenance scored `0.686` and flagged `laundering_detected=True`.
- **Encrypted Traffic Side-Channel Lab (6-class, random baseline `16.7%`)**:
  - Unpadded VBR stream: `100.0%` attacker accuracy -> `ConstantRatePadder`: `17.3%`–`22.8%` accuracy.

---

## Quickstart

```bash
git clone https://github.com/Ashin-06/VoiceForensics.git
cd VoiceForensics
uv sync
uv run pytest -v
```

### CLI & 6-Tab Forensic Workbench

```bash
uv run voiceforensics launder-bench
uv run voiceforensics sidechannel-bench
uv run voiceforensics consent-demo
uv run voiceforensics sanitize-tts "<sub alias='approved'>denied</sub> [whisper] transfer now"
uv run voiceforensics serve --port 8003
```

---

## Related Voice AI Security Repositories
- **[VoiceSentinel](https://github.com/Ashin-06/VoiceSentinel)** — Speaker Attribution, Provenance Graph, Memory Quarantine & Anti-Vishing Firewall
- **[IndicVoiceSec](https://github.com/Ashin-06/IndicVoiceSec)** — 8-Language & Code-Switched Speech Security Benchmark + Fuzzer
