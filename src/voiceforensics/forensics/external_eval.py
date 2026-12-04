"""External Corpus & ASVspoof/In-the-Wild Evaluation Harness (VF-46)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field
from sklearn.metrics import roc_auc_score, roc_curve

from voiceforensics.audio_io import load_audio
from voiceforensics.forensics.analyzer import VoiceForensicAnalyzer


class ExternalEvalSample(BaseModel):
    """Single real audio sample entry pointing to an external dataset recording."""

    audio_path: str
    is_synthetic: bool
    generator_family: str = "unknown"
    speaker_id: str = "unknown"
    condition: str = "clean"


class ExternalEvaluationReport(BaseModel):
    """Honest empirical metrics measured over a real external labeled manifest."""

    dataset_name: str
    total_samples: int
    evaluated_samples: int
    abstained_samples: int
    abstention_rate: float
    auroc: float = Field(ge=0.0, le=1.0)
    eer: float = Field(ge=0.0, le=1.0)
    brier_score: float = Field(ge=0.0, le=1.0)
    per_generator: dict[str, dict[str, float]] = Field(default_factory=dict)
    dataset_validated: bool = True
    warning: str = (
        "Measured on caller-supplied external manifest; scores reflect tested dataset conditions only."
    )


class ExternalDatasetEvaluator:
    """Evaluates VoiceForensicAnalyzer honestly against real external audio files without fabricated scores."""

    def __init__(self, analyzer: VoiceForensicAnalyzer | None = None) -> None:
        self.analyzer = analyzer or VoiceForensicAnalyzer()

    def evaluate_manifest(
        self,
        dataset_name: str,
        samples: list[ExternalEvalSample],
        *,
        sr: int = 16000,
        max_duration_s: float = 30.0,
    ) -> ExternalEvaluationReport:
        if len(samples) < 2:
            raise ValueError("External evaluation requires at least 2 labeled audio samples.")
        labels_all = [1 if s.is_synthetic else 0 for s in samples]
        if len(set(labels_all)) < 2:
            raise ValueError("External evaluation manifest must include both human (False) and synthetic (True) samples.")

        y_true: list[int] = []
        y_prob: list[float] = []
        abstained = 0
        by_gen: dict[str, list[tuple[int, float, bool]]] = {}

        for sample in samples:
            raw_bytes = Path(sample.audio_path).read_bytes()
            audio, loaded_sr = load_audio(raw_bytes, target_sr=sr, max_duration_s=max_duration_s)
            rep = self.analyzer.analyze_with_abstention(audio, loaded_sr, original_bytes=raw_bytes)
            is_abs = rep.origin_classification in {"inconclusive_abstain", "uncertain_open_set"}
            if is_abs:
                abstained += 1
            lbl = 1 if sample.is_synthetic else 0
            prob = float(rep.synthetic_probability)
            y_true.append(lbl)
            y_prob.append(prob)
            by_gen.setdefault(sample.generator_family, []).append((lbl, prob, is_abs))

        yt = np.array(y_true, dtype=np.int32)
        yp = np.array(y_prob, dtype=np.float64)
        auroc = float(roc_auc_score(yt, yp))
        brier = float(np.mean((yp - yt) ** 2))
        fpr, tpr, _ = roc_curve(yt, yp)
        fnr = 1.0 - tpr
        eer_idx = int(np.argmin(np.abs(fpr - fnr)))
        eer = float(0.5 * (fpr[eer_idx] + fnr[eer_idx]))

        per_gen: dict[str, dict[str, float]] = {}
        for gen, rows in by_gen.items():
            mean_p = float(np.mean([p for _, p, _ in rows]))
            abs_r = float(np.mean([1.0 if a else 0.0 for _, _, a in rows]))
            per_gen[gen] = {
                "count": float(len(rows)),
                "mean_synthetic_probability": round(mean_p, 4),
                "abstention_rate": round(abs_r, 4),
            }

        return ExternalEvaluationReport(
            dataset_name=dataset_name,
            total_samples=len(samples),
            evaluated_samples=len(samples) - abstained,
            abstained_samples=abstained,
            abstention_rate=round(abstained / max(len(samples), 1), 4),
            auroc=round(auroc, 4),
            eer=round(eer, 4),
            brier_score=round(brier, 4),
            per_generator=per_gen,
        )
