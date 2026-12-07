"""Encrypted Voice-Agent Traffic Side-Channel Lab (session-disjoint GroupKFold CV)."""

from __future__ import annotations

from typing import cast

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_score

from voiceforensics.models import (
    SideChannelDefenseResult,
    SideChannelReport,
    TrafficClassMetrics,
)

_RESPONSE_ARCHETYPES: dict[str, dict[str, object]] = {
    "payment_approved": {"frames": (48, 62), "mean_bytes": 112.0, "std_bytes": 18.0, "burst_idx": 0.65},
    "payment_denied": {"frames": (32, 42), "mean_bytes": 84.0, "std_bytes": 12.0, "burst_idx": 0.30},
    "pin_digit_low": {"frames": (18, 24), "mean_bytes": 68.0, "std_bytes": 9.0, "burst_idx": 0.25},
    "pin_digit_high": {"frames": (26, 33), "mean_bytes": 134.0, "std_bytes": 16.0, "burst_idx": 0.80},
    "identity_verified": {"frames": (58, 74), "mean_bytes": 126.0, "std_bytes": 15.0, "burst_idx": 0.50},
    "account_locked": {"frames": (78, 96), "mean_bytes": 96.0, "std_bytes": 14.0, "burst_idx": 0.40},
}


class ConstantRatePadder:
    """Defense: pads/fragments streaming audio packets to fixed size, fixed frame count, & 20ms pacing."""

    def __init__(self, bucket_bytes: int = 160, fixed_frames: int = 100, frame_ms: float = 20.0) -> None:
        self.bucket_bytes = bucket_bytes
        self.fixed_frames = fixed_frames
        self.frame_ms = frame_ms

    def transform_trace(
        self, packet_sizes: np.ndarray, iat_ms: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, float]:
        orig_total_bytes = float(np.sum(packet_sizes))
        padded_sizes = np.full(self.fixed_frames, float(self.bucket_bytes), dtype=np.float64)
        padded_iat = np.full(self.fixed_frames, self.frame_ms, dtype=np.float64) + rng.normal(
            0.0, 0.35, size=self.fixed_frames
        )
        padded_iat = np.maximum(padded_iat, 15.0)
        overhead_pct = ((float(np.sum(padded_sizes)) - orig_total_bytes) / max(orig_total_bytes, 1.0)) * 100.0
        return padded_sizes, padded_iat, overhead_pct


def _extract_trace_features(packet_sizes: np.ndarray, iat_ms: np.ndarray) -> np.ndarray:
    n = len(packet_sizes)
    q25, q50, q75 = np.percentile(packet_sizes, [25, 50, 75])
    first_half = float(np.mean(packet_sizes[: max(1, n // 2)]))
    second_half = float(np.mean(packet_sizes[max(1, n // 2) :]))
    return np.array(
        [
            float(n),
            float(np.sum(packet_sizes)),
            float(np.mean(packet_sizes)),
            float(np.std(packet_sizes)),
            float(q25),
            float(q50),
            float(q75),
            first_half - second_half,
            float(np.mean(iat_ms)),
            float(np.std(iat_ms)),
            float(np.sum(iat_ms)),
        ],
        dtype=np.float64,
    )


class TrafficSideChannelLab:
    """Evaluates encrypted VBR audio packet leakage vs Constant-Rate Padding using GroupKFold (VF-15)."""

    def run_benchmark(self, traces_per_class: int = 30, seed: int = 42, n_sessions: int = 5) -> SideChannelReport:
        rng = np.random.default_rng(seed)
        padder = ConstantRatePadder(bucket_bytes=160, fixed_frames=100, frame_ms=20.0)

        X_vbr: list[np.ndarray] = []
        X_pad: list[np.ndarray] = []
        y: list[int] = []
        groups: list[int] = []
        class_names = list(_RESPONSE_ARCHETYPES.keys())
        class_metrics: list[TrafficClassMetrics] = []
        overheads: list[float] = []

        # Per-session network jitter/MTU shift so train and test sessions differ realistically
        session_jitter = rng.normal(0.0, 2.5, size=n_sessions)

        for cls_idx, cname in enumerate(class_names):
            spec = _RESPONSE_ARCHETYPES[cname]
            lo_f, hi_f = cast("tuple[int, int]", spec["frames"])
            mean_b = float(spec["mean_bytes"])  # type: ignore[arg-type]
            std_b = float(spec["std_bytes"])  # type: ignore[arg-type]
            burst = float(spec["burst_idx"])  # type: ignore[arg-type]

            cls_bytes: list[float] = []
            cls_durs: list[float] = []

            for t_i in range(traces_per_class):
                sess_id = t_i % n_sessions
                n_frames = int(rng.integers(lo_f, hi_f + 1))
                t_norm = np.linspace(0.0, 1.0, n_frames)
                envelope = np.exp(-((t_norm - burst) ** 2) / 0.08) * 26.0
                pkt_sizes = np.clip(
                    rng.normal(mean_b + session_jitter[sess_id], std_b, size=n_frames) + envelope,
                    36.0,
                    260.0,
                )
                iat_ms = np.maximum(5.0, rng.normal(20.0 + 0.4 * sess_id, 2.2, size=n_frames))

                X_vbr.append(_extract_trace_features(pkt_sizes, iat_ms))
                p_sz, p_iat, oh = padder.transform_trace(pkt_sizes, iat_ms, rng)
                X_pad.append(_extract_trace_features(p_sz, p_iat))
                overheads.append(oh)
                y.append(cls_idx)
                groups.append(sess_id)

                cls_bytes.append(float(np.mean(pkt_sizes)))
                cls_durs.append(float(np.sum(iat_ms)))

            class_metrics.append(
                TrafficClassMetrics(
                    response_class=cname,
                    sample_count=traces_per_class,
                    mean_packet_bytes=round(float(np.mean(cls_bytes)), 1),
                    mean_duration_ms=round(float(np.mean(cls_durs)), 1),
                )
            )

        y_arr = np.array(y)
        grp_arr = np.array(groups)
        gkf = GroupKFold(n_splits=min(n_sessions, 5))
        clf_vbr = RandomForestClassifier(n_estimators=60, random_state=seed)
        clf_pad = RandomForestClassifier(n_estimators=60, random_state=seed)

        acc_vbr = float(np.mean(cross_val_score(clf_vbr, np.stack(X_vbr), y_arr, groups=grp_arr, cv=gkf)))
        acc_pad = float(np.mean(cross_val_score(clf_pad, np.stack(X_pad), y_arr, groups=grp_arr, cv=gkf)))
        rand_acc = 1.0 / len(class_names)

        return SideChannelReport(
            classes=class_metrics,
            total_traces=len(y_arr),
            baseline_vbr=SideChannelDefenseResult(
                defense_name="unpadded_vbr_stream",
                attacker_accuracy=round(acc_vbr, 4),
                random_baseline_accuracy=round(rand_acc, 4),
                leakage_advantage=round(acc_vbr - rand_acc, 4),
                bandwidth_overhead_pct=0.0,
                added_latency_ms=0.0,
            ),
            padded_constant_rate=SideChannelDefenseResult(
                defense_name="constant_rate_padding_160B",
                attacker_accuracy=round(acc_pad, 4),
                random_baseline_accuracy=round(rand_acc, 4),
                leakage_advantage=round(acc_pad - rand_acc, 4),
                bandwidth_overhead_pct=round(float(np.mean(overheads)), 1),
                added_latency_ms=20.0,
            ),
        )
