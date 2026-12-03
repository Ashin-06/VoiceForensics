"""Segment-level & open-set forensic analyzer with splice localization & transformation detection."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from voiceforensics.audio_io import generate_natural_like_speech, generate_synthetic_like_speech
from voiceforensics.forensics.degradation import apply_g711_ulaw_8khz, apply_noise
from voiceforensics.forensics.features import (
    compute_micro_prosody,
    compute_silence_floor_db,
    estimate_bandwidth_and_snr,
    extract_forensic_vector,
)
from voiceforensics.models import (
    ForensicEvidenceReport,
    SegmentForensicScore,
    TransformationSignals,
)


class VoiceForensicAnalyzer:
    """Calibrated multi-signal speech forensic analyzer supporting open-set novelty & splice localization."""

    def __init__(self, sr: int = 16000) -> None:
        self.sr = sr
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(max_iter=500, random_state=42)
        self.ood = IsolationForest(contamination=0.05, random_state=42)
        self._fit_calibrated_baseline()

    def _fit_calibrated_baseline(self) -> None:
        """Fit baseline on natural-like vs synthetic-like speech + PSTN/noisy variants."""
        X_list: list[np.ndarray] = []
        y_list: list[int] = []
        human_feats: list[np.ndarray] = []

        for seed in range(10):
            nat = generate_natural_like_speech(2.5, self.sr, seed=seed)
            syn = generate_synthetic_like_speech(2.5, self.sr, seed=seed + 100)
            for aug_nat in (nat, apply_g711_ulaw_8khz(nat, self.sr), apply_noise(nat, 18.0, seed=seed)):
                fv = extract_forensic_vector(aug_nat, self.sr)
                X_list.append(fv)
                y_list.append(0)
                human_feats.append(fv)
            for aug_syn in (syn, apply_g711_ulaw_8khz(syn, self.sr), apply_noise(syn, 18.0, seed=seed)):
                fv = extract_forensic_vector(aug_syn, self.sr)
                X_list.append(fv)
                y_list.append(1)

        self.fit_examples(np.stack(X_list), np.array(y_list), np.stack(human_feats))

    def fit_examples(
        self, X: np.ndarray, y: np.ndarray, in_distribution_X: np.ndarray | None = None
    ) -> None:
        Xs = self.scaler.fit_transform(X)
        self.clf.fit(Xs, y)
        ood_src = self.scaler.transform(in_distribution_X if in_distribution_X is not None else X)
        self.ood.fit(ood_src)

    def _score_chunk(self, chunk: np.ndarray) -> tuple[float, float, np.ndarray]:
        fv = extract_forensic_vector(chunk, self.sr)
        fvs = self.scaler.transform(fv.reshape(1, -1))
        prob = float(self.clf.predict_proba(fvs)[0, 1])
        # decision_function > 0 means inlier; < 0 means OOD / unseen generator
        raw_df = float(self.ood.decision_function(fvs)[0])
        novelty = float(np.clip(0.5 - raw_df * 2.5, 0.0, 1.0))
        return prob, novelty, fvs[0]

    def analyze(
        self,
        audio: np.ndarray,
        sr: int = 16000,
        window_s: float = 1.0,
        hop_s: float = 0.5,
    ) -> ForensicEvidenceReport:
        dur_s = round(len(audio) / max(sr, 1), 3)
        bw_hz, snr_db = estimate_bandwidth_and_snr(audio, sr)
        floor_db = compute_silence_floor_db(audio, sr)
        jitter, shimmer = compute_micro_prosody(audio, sr)

        telephony_detected = bw_hz < 3850.0
        compression_detected = bw_hz < 5600.0
        indicators: list[str] = []
        if telephony_detected:
            indicators.append("8khz_telephony_bandwidth_limit")
        elif compression_detected:
            indicators.append("lossy_high_freq_cutoff")
        if floor_db < -62.0:
            indicators.append("sterile_digital_silence_floor")
        if jitter < 0.014:
            indicators.append("hyper_regular_f0_periodicity")
        if snr_db < 18.0:
            indicators.append("elevated_background_noise")

        trans_signals = TransformationSignals(
            estimated_bandwidth_hz=round(bw_hz, 1),
            telephony_8khz_detected=telephony_detected,
            lossy_compression_detected=compression_detected,
            estimated_snr_db=round(snr_db, 2),
            indicators=indicators,
        )

        # Sliding-window segment forensics & splice-boundary anomaly detection
        win_n = max(int(window_s * sr), 1024)
        hop_n = max(int(hop_s * sr), 512)
        timeline: list[SegmentForensicScore] = []
        vecs: list[np.ndarray] = []

        if len(audio) <= win_n:
            positions = [0]
        else:
            positions = list(range(0, len(audio) - win_n + 1, hop_n))
            if positions[-1] + win_n < len(audio):
                positions.append(len(audio) - win_n)

        for idx, pos in enumerate(positions):
            chunk = audio[pos : pos + win_n]
            prob, novelty, fvs = self._score_chunk(chunk)
            c_floor = compute_silence_floor_db(chunk, sr)
            vecs.append(fvs)

            splice_anom = 0.0
            if idx > 0:
                dist = float(np.linalg.norm(fvs - vecs[idx - 1]))
                floor_jump = abs(c_floor - timeline[-1].silence_floor_db) / 25.0
                splice_anom = float(np.clip((dist - 2.5) / 6.0 + 0.35 * floor_jump, 0.0, 1.0))

            timeline.append(
                SegmentForensicScore(
                    start_s=round(pos / sr, 3),
                    end_s=round((pos + len(chunk)) / sr, 3),
                    synthetic_probability=round(prob, 4),
                    splice_boundary_anomaly=round(splice_anom, 4),
                    open_set_novelty=round(novelty, 4),
                    silence_floor_db=round(c_floor, 2),
                    is_suspicious=(prob >= 0.55 or (splice_anom >= 0.78 and prob >= 0.25)),
                )
            )

        # Propagate boundary anomaly into suspicious flag if one half looks synthetic and other human
        probs = [s.synthetic_probability for s in timeline]
        mean_prob = float(np.mean(probs))
        max_prob = float(np.max(probs))
        min_prob = float(np.min(probs))
        max_novelty = float(np.max([s.open_set_novelty for s in timeline]))
        suspicious = [s for s in timeline if s.is_suspicious]

        # Classify origin
        if (max_prob - min_prob >= 0.45) and 0 < len(suspicious) < len(timeline):
            origin = "spliced_hybrid"
            overall_prob = round(max_prob, 4)
        elif max_novelty >= 0.72 and 0.30 <= mean_prob <= 0.70:
            origin = "uncertain_open_set"
            overall_prob = round(mean_prob, 4)
        elif mean_prob >= 0.55:
            origin = "likely_synthetic"
            overall_prob = round(mean_prob, 4)
        else:
            origin = "likely_human"
            overall_prob = round(mean_prob, 4)

        dist_from_mid = abs(overall_prob - 0.5)
        if max_novelty >= 0.75:
            conf_level = "low_open_set_shift"
        elif dist_from_mid >= 0.30 and not telephony_detected:
            conf_level = "high"
        elif dist_from_mid >= 0.15:
            conf_level = "medium"
        else:
            conf_level = "low"

        findings: list[str] = [
            f"Estimated bandwidth: {bw_hz:.0f} Hz, SNR: {snr_db:.1f} dB, silence floor: {floor_db:.1f} dBFS.",
            f"Micro-prosody F0 jitter={jitter:.4f}, amplitude shimmer={shimmer:.4f}.",
        ]
        if origin == "spliced_hybrid":
            spans = ", ".join(f"{s.start_s:.1f}-{s.end_s:.1f}s" for s in suspicious[:4])
            findings.append(f"Spliced hybrid audio suspected across intervals: {spans}.")
        if telephony_detected:
            findings.append("8 kHz PSTN / telephony band-limiting detected; confidence calibrated accordingly.")
        if max_novelty >= 0.70:
            findings.append("Open-set acoustic shift detected (distribution differs from enrolled generator priors).")

        return ForensicEvidenceReport(
            duration_s=dur_s,
            synthetic_probability=overall_prob,
            confidence_level=conf_level,
            origin_classification=origin,
            open_set_novelty_score=round(max_novelty, 4),
            transformation_signals=trans_signals,
            suspicious_segments=suspicious,
            segment_timeline=timeline,
            evidence_findings=findings,
        )
