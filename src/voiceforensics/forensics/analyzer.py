"""Group-disjoint calibrated forensic analyzer, dedicated 0.25s splice model & Unknown-Generator evaluator."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler

from voiceforensics.audio_io import (
    generate_natural_like_speech,
    generate_synthetic_like_speech,
    load_audio,
    splice_audio,
)
from voiceforensics.evidence import VoiceEvidencePackager
from voiceforensics.forensics.degradation import apply_g711_ulaw_8khz, apply_noise
from voiceforensics.forensics.features import (
    compute_prosody_variation_proxies,
    compute_silence_floor_db,
    estimate_bandwidth_and_snr_proxy,
    extract_forensic_vector,
)
from voiceforensics.models import (
    CalibrationMetrics,
    ForensicEvidenceReport,
    SegmentForensicScore,
    SpliceBoundaryEstimate,
    TransformationSignals,
    UnknownGeneratorReport,
)


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 8) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y_true), 1)
    for lo, hi in itertools.pairwise(bins):
        mask = (y_prob >= lo) & (y_prob <= hi if hi == 1.0 else y_prob < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return round(float(ece), 4)


def _generate_unseen_vocoder_speech(duration_s: float = 2.5, sr: int = 16000, seed: int = 0) -> np.ndarray:
    """Unseen synthetic speech generator held out completely from training & calibration (VF-26)."""
    rng = np.random.default_rng(seed)
    n = max(int(duration_s * sr), 1)
    t = np.arange(n, dtype=np.float64) / sr
    f0 = 172.0 + 5.0 * np.sin(2.0 * np.pi * 0.65 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    exc = sum((1.0 / (k**0.68)) * np.sin(k * phase) for k in range(1, 36))
    # Distinct neural-vocoder spectral checkerboard & buzzy HF harmonic comb (never seen in training)
    comb = 0.14 * np.sin(2.0 * np.pi * 4200.0 * t + 0.4 * np.cos(2.0 * np.pi * f0 * t))
    formant = 0.45 * np.sin(2.0 * np.pi * 620.0 * t) * 0.05 + comb
    from scipy import signal as sp_signal

    out = np.zeros_like(exc)
    for f_hz, bw, w in zip((590.0, 1710.0, 2780.0), (75.0, 115.0, 175.0), (1.0, 0.75, 0.55)):
        r = np.exp(-np.pi * bw / sr)
        th = 2.0 * np.pi * f_hz / sr
        out += w * sp_signal.lfilter(np.array([1.0 - r, 0.0, -(1.0 - r)]), np.array([1.0, -2.0 * r * np.cos(th), r * r]), exc)
    env = 0.45 + 0.55 * np.maximum(0.0, np.sin(2.0 * np.pi * 4.7 * t))
    pause = np.where((t % 1.15) > 0.96, 0.0, 1.0)
    y = (out + formant + 0.015 * rng.standard_normal(n)) * env * pause
    y = y / max(float(np.max(np.abs(y))), 1e-6) * 0.64
    return np.clip(y, -1.0, 1.0).astype(np.float32)


class VoiceForensicAnalyzer:
    """Group-disjoint calibrated speech forensic analyzer with dedicated 0.25s splice model & custody."""

    def __init__(self, sr: int = 16000, evidence_private_key_pem: str | None = None) -> None:
        self.sr = sr
        self.packager = VoiceEvidencePackager(private_key_pem=evidence_private_key_pem)

        # Full / 1.0s detector + Platt calibration
        self.scaler = StandardScaler()
        self._base_clf = LogisticRegression(max_iter=500, random_state=42)
        self._platt = LogisticRegression(max_iter=300, random_state=42)
        self._platt_active = False

        # Dedicated 0.25s short-window detector + Platt calibration (VF-18)
        self._short_scaler = StandardScaler()
        self._short_clf = LogisticRegression(max_iter=500, random_state=42)
        self._short_platt = LogisticRegression(max_iter=300, random_state=42)
        self._short_ready = False

        # Calibrated splice boundary confidence estimator (VF-19)
        self._boundary_cal = LogisticRegression(max_iter=300, random_state=42)
        self._boundary_cal_ready = False

        self._train_ref_X: np.ndarray = np.zeros((1, 42), dtype=np.float64)
        self.calibration = CalibrationMetrics(
            brier_score=0.0,
            expected_calibration_error=0.0,
            evaluation_domain="synthetic_acoustic_priors",
            split_strategy="group_disjoint_train_cal_test",
        )
        self._fit_disjoint_baseline()

    def _build_split_arrays(self, seeds: range, offset_syn: int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate augmented full/1s features AND 0.25s short-window features strictly within `seeds`."""
        X_full: list[np.ndarray] = []
        y_full: list[int] = []
        groups_full: list[str] = []
        X_short: list[np.ndarray] = []
        y_short: list[int] = []
        q_n = max(int(0.25 * self.sr), 512)

        for seed in seeds:
            nat = generate_natural_like_speech(2.5, self.sr, seed=seed)
            syn = generate_synthetic_like_speech(2.5, self.sr, seed=seed + offset_syn)

            for aug_nat in (nat, apply_g711_ulaw_8khz(nat, self.sr), apply_noise(nat, 18.0, seed=seed)):
                X_full.append(extract_forensic_vector(aug_nat, self.sr))
                y_full.append(0)
                groups_full.append(f"nat-{seed}")
                X_full.append(extract_forensic_vector(aug_nat[: self.sr], self.sr))
                y_full.append(0)
                groups_full.append(f"nat-{seed}")
                for off in (0, int(0.6 * self.sr), int(1.2 * self.sr)):
                    X_short.append(extract_forensic_vector(aug_nat[off : off + q_n], self.sr))
                    y_short.append(0)

            for aug_syn in (syn, apply_g711_ulaw_8khz(syn, self.sr), apply_noise(syn, 18.0, seed=seed)):
                X_full.append(extract_forensic_vector(aug_syn, self.sr))
                y_full.append(1)
                groups_full.append(f"syn-{seed}")
                X_full.append(extract_forensic_vector(aug_syn[: self.sr], self.sr))
                y_full.append(1)
                groups_full.append(f"syn-{seed}")
                for off in (0, int(0.6 * self.sr), int(1.2 * self.sr)):
                    X_short.append(extract_forensic_vector(aug_syn[off : off + q_n], self.sr))
                    y_short.append(1)

        return (
            np.stack(X_full),
            np.array(y_full),
            np.array(groups_full),
            np.stack(X_short),
            np.array(y_short),
        )

    def _fit_platt(self, clf: LogisticRegression, Xs_cal: np.ndarray, y_cal: np.ndarray) -> tuple[LogisticRegression, bool]:
        logits = clf.decision_function(Xs_cal).reshape(-1, 1)
        if len(set(y_cal.tolist())) >= 2:
            platt = LogisticRegression(max_iter=300, random_state=42)
            platt.fit(logits, y_cal)
            return platt, True
        return LogisticRegression(max_iter=300, random_state=42), False

    def _predict_calibrated(self, clf: LogisticRegression, platt: LogisticRegression, platt_active: bool, Xs: np.ndarray) -> np.ndarray:
        if platt_active:
            logits = clf.decision_function(Xs).reshape(-1, 1)
            return platt.predict_proba(logits)[:, 1]
        return clf.predict_proba(Xs)[:, 1]

    def _fit_disjoint_baseline(self) -> None:
        """Strictly partition base recording identities BEFORE augmentation (VF-17/18/19)."""
        X_tr, y_tr, _, Xs_tr_raw, ys_tr = self._build_split_arrays(range(10))
        X_cal, y_cal, _, Xs_cal_raw, ys_cal = self._build_split_arrays(range(10, 14))
        X_te, y_te, _, Xs_te_raw, ys_te = self._build_split_arrays(range(14, 18))

        # Fit main model on Train, Platt-calibrate on Cal, evaluate strictly on disjoint Test
        Xs_tr = self.scaler.fit_transform(X_tr)
        Xs_cal = self.scaler.transform(X_cal)
        Xs_te = self.scaler.transform(X_te)
        self._base_clf.fit(Xs_tr, y_tr)
        self._platt, self._platt_active = self._fit_platt(self._base_clf, Xs_cal, y_cal)
        self._train_ref_X = Xs_tr

        probs_te = self._predict_calibrated(self._base_clf, self._platt, self._platt_active, Xs_te)
        brier = round(float(brier_score_loss(y_te, probs_te)), 4)
        ece = _compute_ece(y_te, probs_te)

        # Fit dedicated 0.25s short-window classifier on Train/Cal 0.25s windows, eval on Test 0.25s (VF-18)
        S_tr = self._short_scaler.fit_transform(Xs_tr_raw)
        S_cal = self._short_scaler.transform(Xs_cal_raw)
        S_te = self._short_scaler.transform(Xs_te_raw)
        self._short_clf.fit(S_tr, ys_tr)
        self._short_platt, s_platt_ok = self._fit_platt(self._short_clf, S_cal, ys_cal)
        self._short_ready = True
        s_probs_te = self._predict_calibrated(self._short_clf, self._short_platt, s_platt_ok, S_te)
        short_brier = round(float(brier_score_loss(ys_te, s_probs_te)), 4)

        # Fit calibrated splice-boundary confidence mapper on Cal transitions (VF-19)
        self._fit_boundary_calibrator(cal_seeds=range(10, 14))

        self.calibration = CalibrationMetrics(
            brier_score=brier,
            expected_calibration_error=ece,
            evaluation_domain="synthetic_acoustic_priors",
            split_strategy="group_disjoint_train_cal_test",
            short_window_brier_score=short_brier,
            test_samples=len(y_te),
        )

    def _fit_boundary_calibrator(self, cal_seeds: range) -> None:
        win_n = max(int(0.25 * self.sr), 512)
        hop_n = max(int(0.05 * self.sr), 160)
        bx: list[list[float]] = []
        by: list[int] = []

        for seed in cal_seeds:
            nat = generate_natural_like_speech(1.6, self.sr, seed=seed)
            syn = generate_synthetic_like_speech(1.0, self.sr, seed=seed + 100)
            sp, (sp_s, sp_e) = splice_audio(nat, syn, insert_at_s=0.7, sr=self.sr)

            for audio_item, is_splice in ((sp, True), (nat, False)):
                times: list[float] = []
                probs: list[float] = []
                for pos in range(0, len(audio_item) - win_n + 1, hop_n):
                    p, _, _ = self._score_short_chunk(audio_item[pos : pos + win_n])
                    times.append((pos + 0.5 * win_n) / self.sr)
                    probs.append(p)
                if len(probs) >= 2:
                    diffs = np.abs(np.diff(probs))
                    idx = int(np.argmax(diffs))
                    est_t = 0.5 * (times[idx] + times[idx + 1])
                    hit = is_splice and (abs(est_t - sp_s) <= 0.35 or abs(est_t - sp_e) <= 0.35)
                    bx.append([float(diffs[idx]), float(max(probs) - min(probs))])
                    by.append(1 if hit else 0)

        if len(set(by)) >= 2:
            self._boundary_cal.fit(np.array(bx), np.array(by))
            self._boundary_cal_ready = True

    def fit_from_directories(self, human_dir: str | Path, synthetic_dir: str | Path) -> CalibrationMetrics:
        """Fit and calibrate detector on real user directories using filename group-disjoint splits."""
        X_list: list[np.ndarray] = []
        y_list: list[int] = []
        groups: list[str] = []

        for p in sorted(Path(human_dir).glob("*")):
            if p.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg"}:
                a, s = load_audio(p, target_sr=self.sr)
                X_list.append(extract_forensic_vector(a, s))
                y_list.append(0)
                groups.append(f"h-{p.stem.split('_')[0]}")
        for p in sorted(Path(synthetic_dir).glob("*")):
            if p.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg"}:
                a, s = load_audio(p, target_sr=self.sr)
                X_list.append(extract_forensic_vector(a, s))
                y_list.append(1)
                groups.append(f"s-{p.stem.split('_')[0]}")

        if len(X_list) < 10 or len(set(y_list)) < 2:
            raise ValueError("Need at least 10 total files across both human and synthetic classes.")

        self.fit_examples(
            np.stack(X_list),
            np.array(y_list),
            groups=np.array(groups),
            evaluation_domain="user_fitted_real_dataset",
        )
        return self.calibration

    def fit_examples(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray | None = None,
        evaluation_domain: str = "synthetic_acoustic_priors",
    ) -> None:
        """Group-disjoint 3-way split (Train / Calibration / Test) preventing same-recording leakage."""
        if groups is not None and len(set(groups.tolist())) >= 6:
            gss1 = GroupShuffleSplit(n_splits=1, test_size=0.35, random_state=42)
            tr_idx, cal_te_idx = next(gss1.split(X, y, groups))
            gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
            cal_rel, te_rel = next(gss2.split(X[cal_te_idx], y[cal_te_idx], groups[cal_te_idx]))
            cal_idx = cal_te_idx[cal_rel]
            te_idx = cal_te_idx[te_rel]
            strategy = "group_disjoint_train_cal_test"
        else:
            all_idx = np.arange(len(y))
            tr_idx, cal_te_idx = train_test_split(all_idx, test_size=0.35, stratify=y, random_state=42)
            cal_idx, te_idx = train_test_split(cal_te_idx, test_size=0.5, stratify=y[cal_te_idx], random_state=42)
            strategy = "stratified_train_cal_test"

        Xs_tr = self.scaler.fit_transform(X[tr_idx])
        Xs_cal = self.scaler.transform(X[cal_idx])
        Xs_te = self.scaler.transform(X[te_idx])
        self._base_clf.fit(Xs_tr, y[tr_idx])
        self._platt, self._platt_active = self._fit_platt(self._base_clf, Xs_cal, y[cal_idx])
        self._train_ref_X = Xs_tr

        probs_te = self._predict_calibrated(self._base_clf, self._platt, self._platt_active, Xs_te)
        brier = round(float(brier_score_loss(y[te_idx], probs_te)), 4)
        ece = _compute_ece(y[te_idx], probs_te)
        self.calibration = CalibrationMetrics(
            brier_score=brier,
            expected_calibration_error=ece,
            evaluation_domain=evaluation_domain,
            split_strategy=strategy,
            short_window_brier_score=self.calibration.short_window_brier_score,
            test_samples=len(te_idx),
        )

    def _score_chunk(self, chunk: np.ndarray) -> tuple[float, float, np.ndarray]:
        fv = extract_forensic_vector(chunk, self.sr)
        fvs = self.scaler.transform(fv.reshape(1, -1))
        prob = float(self._predict_calibrated(self._base_clf, self._platt, self._platt_active, fvs)[0])
        min_z_dist = float(np.min(np.linalg.norm(self._train_ref_X - fvs[0], axis=1)))
        novelty = float(np.clip((min_z_dist - 2.0) / 12.0, 0.0, 1.0))
        return prob, novelty, fvs[0]

    def _score_short_chunk(self, chunk: np.ndarray) -> tuple[float, float, np.ndarray]:
        """Dedicated 0.25s short-window scoring pipeline for splice refinement (VF-18)."""
        fv = extract_forensic_vector(chunk, self.sr)
        if self._short_ready:
            s_vec = self._short_scaler.transform(fv.reshape(1, -1))
            prob = float(self._predict_calibrated(self._short_clf, self._short_platt, True, s_vec)[0])
            min_z_dist = float(np.min(np.linalg.norm(self._train_ref_X - self.scaler.transform(fv.reshape(1, -1))[0], axis=1)))
            novelty = float(np.clip((min_z_dist - 2.0) / 12.0, 0.0, 1.0))
            return prob, novelty, s_vec[0]
        return self._score_chunk(chunk)

    def _refine_splice_boundary(
        self, audio: np.ndarray, sr: int, coarse_start_s: float, coarse_end_s: float
    ) -> SpliceBoundaryEstimate:
        """Fine 0.25s/0.05s splice boundary scan using dedicated short-window model & calibrated confidence."""
        s_i = max(0, int((coarse_start_s - 0.5) * sr))
        e_i = min(len(audio), int((coarse_end_s + 0.5) * sr))
        win_n = max(int(0.25 * sr), 512)
        hop_n = max(int(0.05 * sr), 160)
        if e_i - s_i <= win_n:
            mid = round(0.5 * (coarse_start_s + coarse_end_s), 3)
            return SpliceBoundaryEstimate(
                estimated_boundary_s=mid,
                uncertainty_s=0.25,
                confidence=0.5,
                calibration_method="insufficient_span_fallback",
            )

        times: list[float] = []
        probs: list[float] = []
        for pos in range(s_i, e_i - win_n + 1, hop_n):
            p, _, _ = self._score_short_chunk(audio[pos : pos + win_n])
            times.append((pos + win_n * 0.5) / sr)
            probs.append(p)

        if len(probs) < 2:
            mid = round(0.5 * (coarse_start_s + coarse_end_s), 3)
            return SpliceBoundaryEstimate(
                estimated_boundary_s=mid,
                uncertainty_s=0.25,
                confidence=0.5,
                calibration_method="insufficient_windows_fallback",
            )

        diffs = np.abs(np.diff(probs))
        best_idx = int(np.argmax(diffs))
        est_t = round(0.5 * (times[best_idx] + times[best_idx + 1]), 3)
        jump = float(diffs[best_idx])
        span = float(max(probs) - min(probs))

        if self._boundary_cal_ready:
            cal_conf = float(self._boundary_cal.predict_proba(np.array([[jump, span]]))[0, 1])
            cal_method = "calibrated_short_window_logistic"
        else:
            cal_conf = float(np.clip(0.35 + jump, 0.0, 0.99))
            cal_method = "uncalibrated_heuristic"

        return SpliceBoundaryEstimate(
            estimated_boundary_s=est_t,
            uncertainty_s=0.125,
            confidence=round(cal_conf, 4),
            calibration_method=cal_method,
        )

    def evaluate_unknown_generator(self, n_per_class: int = 8) -> UnknownGeneratorReport:
        """Benchmark generalization against an unseen neural-vocoder generator held out from training (VF-26)."""
        probs: list[float] = []
        labels: list[int] = []
        for idx in range(n_per_class):
            nat = generate_natural_like_speech(2.5, self.sr, seed=500 + idx)
            p_nat, _, _ = self._score_chunk(nat)
            probs.append(p_nat)
            labels.append(0)

            unseen = _generate_unseen_vocoder_speech(2.5, self.sr, seed=800 + idx)
            p_syn, _, _ = self._score_chunk(unseen)
            probs.append(p_syn)
            labels.append(1)

        y_arr = np.array(labels)
        p_arr = np.array(probs)
        auroc = round(float(roc_auc_score(y_arr, p_arr)), 4)
        brier = round(float(brier_score_loss(y_arr, p_arr)), 4)
        ece = _compute_ece(y_arr, p_arr)
        syn_preds = p_arr[y_arr == 1] >= 0.5
        hum_preds = p_arr[y_arr == 0] >= 0.5
        return UnknownGeneratorReport(
            train_generators=["baseline_harmonic_vocoder_v1"],
            unseen_generator="heldout_highband_checkerboard_vocoder_v2",
            auroc=auroc,
            brier_score=brier,
            expected_calibration_error=ece,
            synthetic_detection_rate=round(float(np.mean(syn_preds)), 4),
            human_false_positive_rate=round(float(np.mean(hum_preds)), 4),
            n_human_test=n_per_class,
            n_unseen_synthetic_test=n_per_class,
        )

    def analyze(
        self,
        audio: np.ndarray,
        sr: int = 16000,
        window_s: float = 1.0,
        hop_s: float = 0.5,
        original_bytes: bytes | None = None,
    ) -> ForensicEvidenceReport:
        dur_s = round(len(audio) / max(sr, 1), 3)
        bw_hz, snr_db = estimate_bandwidth_and_snr_proxy(audio, sr)
        floor_db = compute_silence_floor_db(audio, sr)
        f0_proxy, rms_proxy = compute_prosody_variation_proxies(audio, sr)

        telephony_detected = bw_hz < 3850.0
        compression_detected = bw_hz < 5600.0
        indicators: list[str] = []
        if telephony_detected:
            indicators.append("8khz_telephony_bandwidth_limit")
        elif compression_detected:
            indicators.append("lossy_high_freq_cutoff")
        if floor_db < -62.0:
            indicators.append("sterile_digital_silence_floor")
        if f0_proxy < 0.014:
            indicators.append("hyper_regular_f0_periodicity")
        if snr_db < 18.0:
            indicators.append("elevated_background_noise")

        trans_signals = TransformationSignals(
            estimated_bandwidth_hz=round(bw_hz, 1),
            telephony_8khz_detected=telephony_detected,
            lossy_compression_detected=compression_detected,
            estimated_snr_proxy_db=round(snr_db, 2),
            f0_delta_jitter_proxy=round(f0_proxy, 5),
            rms_delta_shimmer_proxy=round(rms_proxy, 5),
            indicators=indicators,
        )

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

        probs = [s.synthetic_probability for s in timeline]
        mean_prob = float(np.mean(probs))
        max_prob = float(np.max(probs))
        min_prob = float(np.min(probs))
        max_novelty = float(np.max([s.open_set_novelty for s in timeline]))
        suspicious = [s for s in timeline if s.is_suspicious]
        splice_boundaries: list[SpliceBoundaryEstimate] = []

        if (max_prob - min_prob >= 0.45) and 0 < len(suspicious) < len(timeline):
            origin = "spliced_hybrid"
            overall_prob = round(max_prob, 4)
            for i in range(1, len(timeline)):
                if abs(timeline[i].synthetic_probability - timeline[i - 1].synthetic_probability) >= 0.35:
                    splice_boundaries.append(
                        self._refine_splice_boundary(audio, sr, timeline[i - 1].end_s - 0.5, timeline[i].start_s + 0.5)
                    )
        elif max_novelty >= 0.65:
            origin = "uncertain_open_set"
            overall_prob = round(mean_prob, 4)
        elif mean_prob >= 0.55:
            origin = "likely_synthetic"
            overall_prob = round(mean_prob, 4)
        else:
            origin = "likely_human"
            overall_prob = round(mean_prob, 4)

        dist_from_mid = abs(overall_prob - 0.5)
        if origin == "uncertain_open_set":
            conf_level = "low_open_set_shift"
        elif dist_from_mid >= 0.30 and not telephony_detected:
            conf_level = "high"
        elif dist_from_mid >= 0.15:
            conf_level = "medium"
        else:
            conf_level = "low"

        findings: list[str] = [
            f"Disjoint calibration domain: {self.calibration.evaluation_domain} (split={self.calibration.split_strategy}, Brier={self.calibration.brier_score}, ECE={self.calibration.expected_calibration_error}, 0.25s Brier={self.calibration.short_window_brier_score}).",
            f"Estimated bandwidth: {bw_hz:.0f} Hz, SNR proxy: {snr_db:.1f} dB, silence floor: {floor_db:.1f} dBFS.",
            f"Prosody proxies: F0_delta={f0_proxy:.4f}, RMS_delta={rms_proxy:.4f}.",
        ]
        if origin == "spliced_hybrid":
            spans = ", ".join(f"{s.start_s:.1f}-{s.end_s:.1f}s" for s in suspicious[:4])
            findings.append(f"Spliced hybrid audio suspected across intervals: {spans}.")
        if telephony_detected:
            findings.append("8 kHz PSTN / telephony band-limiting detected; confidence calibrated accordingly.")
        if origin == "uncertain_open_set":
            findings.append("Out-of-distribution audio detected; decoupled from synthetic verdict as uncertain_open_set.")

        report = ForensicEvidenceReport(
            duration_s=dur_s,
            synthetic_probability=overall_prob,
            confidence_level=conf_level,
            origin_classification=origin,
            open_set_novelty_score=round(max_novelty, 4),
            calibration=self.calibration,
            transformation_signals=trans_signals,
            splice_boundaries=splice_boundaries,
            suspicious_segments=suspicious,
            segment_timeline=timeline,
            evidence_findings=findings,
        )
        custody = self.packager.package_forensic_report(audio, sr, report, original_bytes=original_bytes)
        return report.model_copy(update={"chain_of_custody": custody})

    def analyze_with_abstention(
        self,
        audio: np.ndarray,
        sr: int = 16000,
        original_bytes: bytes | None = None,
    ) -> ForensicEvidenceReport:
        """Multi-window detector agreement & explicit forensic abstention (VF-40)."""
        base = self.analyze(audio, sr, original_bytes=original_bytes)
        q_n = max(int(0.25 * sr), 512)
        short_probs: list[float] = []
        if len(audio) >= q_n:
            for pos in range(0, len(audio) - q_n + 1, q_n):
                sp, _, _ = self._score_short_chunk(audio[pos : pos + q_n])
                short_probs.append(sp)
        mean_short = float(np.mean(short_probs)) if short_probs else base.synthetic_probability
        disagreement = abs(base.synthetic_probability - mean_short)
        ambiguous_band = (
            base.origin_classification in ("likely_human", "likely_synthetic")
            and 0.38 <= base.synthetic_probability <= 0.62
        )
        should_abstain = (
            base.origin_classification == "uncertain_open_set"
            or (disagreement >= 0.35 and base.origin_classification != "spliced_hybrid")
            or ambiguous_band
        )
        if not should_abstain:
            return base
        findings = list(base.evidence_findings)
        findings.append(
            f"Forensic abstention triggered: 1s_prob={base.synthetic_probability:.3f}, 0.25s_mean={mean_short:.3f}, ood_novelty={base.open_set_novelty_score:.3f}."
        )
        abstained = base.model_copy(
            update={
                "origin_classification": "inconclusive_abstain",
                "confidence_level": "abstain",
                "evidence_findings": findings,
            }
        )
        custody = self.packager.package_forensic_report(audio, sr, abstained, original_bytes=original_bytes)
        return abstained.model_copy(update={"chain_of_custody": custody})
