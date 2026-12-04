"""External Corpus Evaluation Harness with Selective Abstention, Leakage Rejection & Manifest Verification (VF-47/48/54)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel, Field
from sklearn.metrics import roc_auc_score, roc_curve

from voiceforensics.audio_io import load_audio
from voiceforensics.evidence import verify_chain_with_public_key
from voiceforensics.forensics.analyzer import VoiceForensicAnalyzer

if TYPE_CHECKING:
    from voiceforensics.evidence import TrustedSignerRegistry


class ExternalEvalSample(BaseModel):
    """Single external corpus audio sample entry with speaker & recording condition metadata."""

    audio_path: str
    is_synthetic: bool
    generator_family: str = "unknown"
    speaker_id: str = "unknown"
    condition: str = "clean"
    split_partition: str = "test"


class ManifestValidationReport(BaseModel):
    """Pre-evaluation external manifest integrity, duplication, leakage & provenance report (VF-54)."""

    valid: bool
    manifest_sha256: str
    total_samples: int
    duplicate_audio_count: int = 0
    speaker_overlap_detected: bool = False
    missing_files: list[str] = Field(default_factory=list)
    metadata_complete: bool = False
    manifest_signature_verified: bool = False
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ExternalEvaluationReport(BaseModel):
    """Honest selective classification metrics (non-abstained only) & strict leakage-checked report (VF-47/48/54)."""

    dataset_name: str
    dataset_version: str = "unspecified"
    dataset_source: str = "caller_supplied"
    dataset_license: str = "unspecified"
    manifest_sha256: str
    manifest_integrity_verified: bool
    manifest_signature_verified: bool = False
    metadata_complete: bool = False
    external_benchmark_certified: bool = False
    evaluation_status: str  # ok | insufficient_non_abstained_classes | underpowered | invalid_leakage_or_duplicates
    total_samples: int
    deduplicated_count: int = 0
    evaluated_samples: int
    abstained_samples: int
    coverage: float
    abstention_rate: float
    auroc: float | None = None
    auroc_ci_95: tuple[float, float] | None = None
    eer: float | None = None
    brier_score: float | None = None
    selective_risk: float | None = None
    underpowered: bool = False
    duplicate_audio_count: int = 0
    speaker_overlap_detected: bool = False
    validation_errors: list[str] = Field(default_factory=list)
    per_generator: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    per_speaker: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    per_condition: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    warning: str = (
        "Measured strictly on non-abstained samples from caller-supplied manifest; "
        "external_benchmark_certified=False unless independently audited."
    )


def _bootstrap_auroc_ci(
    yt: np.ndarray, yp: np.ndarray, *, n_boot: int = 200, seed: int = 42
) -> tuple[float, float] | None:
    if len(yt) < 6 or len(set(yt.tolist())) < 2:
        return None
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    n = len(yt)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = yt[idx]
        if len(set(yb.tolist())) < 2:
            continue
        vals.append(float(roc_auc_score(yb, yp[idx])))
    if len(vals) < 10:
        return None
    return (round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4))


def _bootstrap_mean_ci(vals: list[float], *, n_boot: int = 200, seed: int = 42) -> tuple[float | None, float | None]:
    if len(vals) < 4:
        return (None, None)
    arr = np.array(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return (round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4))


def validate_external_manifest(
    samples: list[ExternalEvalSample],
    *,
    dataset_source: str = "unspecified",
    dataset_license: str = "unspecified",
    manifest_signature: str | None = None,
    signer_id: str | None = None,
    signer_registry: TrustedSignerRegistry | None = None,
    require_signed_manifest: bool = False,
) -> ManifestValidationReport:
    """Validate audio existence, duplicate audio hashes, split speaker leakage & manifest provenance (VF-54)."""
    manifest_bytes = json.dumps([s.model_dump(mode="json") for s in samples], sort_keys=True).encode("utf-8")
    manifest_sha = f"sha256:{hashlib.sha256(manifest_bytes).hexdigest()}"

    missing_files: list[str] = []
    seen_hashes: set[str] = set()
    duplicate_count = 0
    part_speakers: dict[str, set[str]] = {}
    errors: list[str] = []
    warnings: list[str] = []

    for s in samples:
        p = Path(s.audio_path)
        if not p.is_file():
            missing_files.append(s.audio_path)
            continue
        audio_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if audio_sha in seen_hashes:
            duplicate_count += 1
        seen_hashes.add(audio_sha)
        if s.speaker_id != "unknown":
            part_speakers.setdefault(s.split_partition, set()).add(s.speaker_id)

    part_names = list(part_speakers.keys())
    speaker_overlap = any(
        len(part_speakers[part_names[i]] & part_speakers[part_names[j]]) > 0
        for i in range(len(part_names))
        for j in range(i + 1, len(part_names))
    )

    metadata_complete = (
        dataset_source.strip().lower() not in {"", "unspecified", "caller_supplied"}
        and dataset_license.strip().lower() not in {"", "unspecified"}
    )
    if not metadata_complete:
        warnings.append("Missing external dataset_source or dataset_license provenance metadata.")
    if missing_files:
        errors.append(f"MISSING_AUDIO_FILES:{len(missing_files)}")
    if duplicate_count > 0:
        errors.append(f"DUPLICATE_AUDIO_DETECTED:{duplicate_count}")
    if speaker_overlap:
        errors.append("CROSS_PARTITION_SPEAKER_LEAKAGE_DETECTED")

    sig_verified = False
    if manifest_signature and signer_id and signer_registry is not None:
        signer = signer_registry.get_signer(signer_id)
        if signer is not None and not signer.revoked:
            from cryptography.hazmat.primitives.asymmetric.ed25519 import (
                Ed25519PublicKey,
            )
            from cryptography.hazmat.primitives.serialization import load_pem_public_key

            pub = load_pem_public_key(signer.public_key_pem.encode("utf-8"))
            if isinstance(pub, Ed25519PublicKey):
                try:
                    pub.verify(bytes.fromhex(manifest_signature), manifest_bytes)
                    sig_verified = True
                except Exception:  # noqa: BLE001
                    errors.append("INVALID_MANIFEST_SIGNATURE")
        else:
            errors.append("UNTRUSTED_OR_REVOKED_MANIFEST_SIGNER")
    elif require_signed_manifest:
        errors.append("SIGNED_MANIFEST_REQUIRED")

    _ = verify_chain_with_public_key
    return ManifestValidationReport(
        valid=(len(errors) == 0),
        manifest_sha256=manifest_sha,
        total_samples=len(samples),
        duplicate_audio_count=duplicate_count,
        speaker_overlap_detected=speaker_overlap,
        missing_files=missing_files,
        metadata_complete=metadata_complete,
        manifest_signature_verified=sig_verified,
        errors=errors,
        warnings=warnings,
    )


class ExternalDatasetEvaluator:
    """Evaluates VoiceForensicAnalyzer strictly on non-abstained samples with strict leakage/duplicate enforcement."""

    def __init__(self, analyzer: VoiceForensicAnalyzer | None = None) -> None:
        self.analyzer = analyzer or VoiceForensicAnalyzer()

    def evaluate_manifest(
        self,
        dataset_name: str,
        samples: list[ExternalEvalSample],
        *,
        dataset_version: str = "unspecified",
        dataset_source: str = "caller_supplied",
        dataset_license: str = "unspecified",
        min_evaluated_samples: int = 20,
        reject_duplicates: bool = True,
        reject_speaker_overlap: bool = True,
        deduplicate: bool = False,
        manifest_signature: str | None = None,
        signer_id: str | None = None,
        signer_registry: TrustedSignerRegistry | None = None,
        sr: int = 16000,
        max_duration_s: float = 30.0,
    ) -> ExternalEvaluationReport:
        if len(samples) < 2:
            raise ValueError("External evaluation requires at least 2 labeled audio samples.")
        if len({1 if s.is_synthetic else 0 for s in samples}) < 2:
            raise ValueError("External evaluation manifest must include both human (False) and synthetic (True) samples.")

        val_rep = validate_external_manifest(
            samples,
            dataset_source=dataset_source,
            dataset_license=dataset_license,
            manifest_signature=manifest_signature,
            signer_id=signer_id,
            signer_registry=signer_registry,
        )
        if val_rep.missing_files:
            raise FileNotFoundError(f"External sample missing on disk: {val_rep.missing_files[0]}")

        seen_hashes: set[str] = set()
        effective_samples: list[tuple[ExternalEvalSample, bytes]] = []
        duplicate_count = 0
        deduplicated_count = 0

        for sample in samples:
            raw_bytes = Path(sample.audio_path).read_bytes()
            audio_sha = hashlib.sha256(raw_bytes).hexdigest()
            if audio_sha in seen_hashes:
                duplicate_count += 1
                if deduplicate:
                    deduplicated_count += 1
                    continue
            seen_hashes.add(audio_sha)
            effective_samples.append((sample, raw_bytes))

        validation_errors: list[str] = []
        if duplicate_count > 0 and reject_duplicates and not deduplicate:
            validation_errors.append(f"DUPLICATE_AUDIO_REJECTED:{duplicate_count}")
        if val_rep.speaker_overlap_detected and reject_speaker_overlap:
            validation_errors.append("CROSS_PARTITION_SPEAKER_LEAKAGE_REJECTED")
        if any(e in val_rep.errors for e in ("INVALID_MANIFEST_SIGNATURE", "UNTRUSTED_OR_REVOKED_MANIFEST_SIGNER")):
            validation_errors.extend(
                e for e in val_rep.errors if e in ("INVALID_MANIFEST_SIGNATURE", "UNTRUSTED_OR_REVOKED_MANIFEST_SIGNER")
            )

        if validation_errors:
            return ExternalEvaluationReport(
                dataset_name=dataset_name,
                dataset_version=dataset_version,
                dataset_source=dataset_source,
                dataset_license=dataset_license,
                manifest_sha256=val_rep.manifest_sha256,
                manifest_integrity_verified=True,
                manifest_signature_verified=val_rep.manifest_signature_verified,
                metadata_complete=val_rep.metadata_complete,
                external_benchmark_certified=False,
                evaluation_status="invalid_leakage_or_duplicates",
                total_samples=len(samples),
                deduplicated_count=deduplicated_count,
                evaluated_samples=0,
                abstained_samples=0,
                coverage=0.0,
                abstention_rate=0.0,
                underpowered=True,
                duplicate_audio_count=duplicate_count,
                speaker_overlap_detected=val_rep.speaker_overlap_detected,
                validation_errors=validation_errors,
            )

        eval_y_true: list[int] = []
        eval_y_prob: list[float] = []
        abstained = 0
        by_gen: dict[str, list[tuple[int, float, bool]]] = {}
        by_spk: dict[str, list[tuple[int, float, bool]]] = {}
        by_cond: dict[str, list[tuple[int, float, bool]]] = {}

        for sample, raw_bytes in effective_samples:
            audio, loaded_sr = load_audio(raw_bytes, target_sr=sr, max_duration_s=max_duration_s)
            rep = self.analyzer.analyze_with_abstention(audio, loaded_sr, original_bytes=raw_bytes)
            is_abs = rep.origin_classification in {"inconclusive_abstain", "uncertain_open_set"}
            lbl = 1 if sample.is_synthetic else 0
            prob = float(rep.synthetic_probability)

            if is_abs:
                abstained += 1
            else:
                eval_y_true.append(lbl)
                eval_y_prob.append(prob)

            by_gen.setdefault(sample.generator_family, []).append((lbl, prob, is_abs))
            by_spk.setdefault(sample.speaker_id, []).append((lbl, prob, is_abs))
            by_cond.setdefault(sample.condition, []).append((lbl, prob, is_abs))

        evaluated = len(eval_y_true)
        underpowered = evaluated < min_evaluated_samples
        has_both_eval_classes = len(set(eval_y_true)) == 2

        auroc: float | None = None
        auroc_ci: tuple[float, float] | None = None
        eer: float | None = None
        brier: float | None = None
        selective_risk: float | None = None

        if evaluated > 0:
            yt = np.array(eval_y_true, dtype=np.int32)
            yp = np.array(eval_y_prob, dtype=np.float64)
            brier = round(float(np.mean((yp - yt) ** 2)), 4)
            preds = (yp >= 0.5).astype(np.int32)
            selective_risk = round(float(np.mean(preds != yt)), 4)
            if has_both_eval_classes:
                auroc = round(float(roc_auc_score(yt, yp)), 4)
                auroc_ci = _bootstrap_auroc_ci(yt, yp)
                fpr, tpr, _ = roc_curve(yt, yp)
                fnr = 1.0 - tpr
                eer_idx = int(np.argmin(np.abs(fpr - fnr)))
                eer = round(float(0.5 * (fpr[eer_idx] + fnr[eer_idx])), 4)

        if not has_both_eval_classes:
            status = "insufficient_non_abstained_classes"
        elif underpowered:
            status = "underpowered"
        else:
            status = "ok"

        def _summarize(group: dict[str, list[tuple[int, float, bool]]]) -> dict[str, dict[str, float | None]]:
            out: dict[str, dict[str, float | None]] = {}
            for key, rows in group.items():
                non_abs = [p for _lbl, p, a in rows if not a]
                ci_low, ci_high = _bootstrap_mean_ci(non_abs)
                out[key] = {
                    "count": float(len(rows)),
                    "evaluated_count": float(len(non_abs)),
                    "abstention_rate": round(float(np.mean([1.0 if a else 0.0 for _, _, a in rows])), 4),
                    "mean_synthetic_probability_non_abstained": round(
                        float(np.mean(non_abs)) if non_abs else 0.0, 4
                    ),
                    "prob_ci_95_low": ci_low,
                    "prob_ci_95_high": ci_high,
                }
            return out

        return ExternalEvaluationReport(
            dataset_name=dataset_name,
            dataset_version=dataset_version,
            dataset_source=dataset_source,
            dataset_license=dataset_license,
            manifest_sha256=val_rep.manifest_sha256,
            manifest_integrity_verified=True,
            manifest_signature_verified=val_rep.manifest_signature_verified,
            metadata_complete=val_rep.metadata_complete,
            external_benchmark_certified=False,
            evaluation_status=status,
            total_samples=len(effective_samples),
            deduplicated_count=deduplicated_count,
            evaluated_samples=evaluated,
            abstained_samples=abstained,
            coverage=round(evaluated / max(len(effective_samples), 1), 4),
            abstention_rate=round(abstained / max(len(effective_samples), 1), 4),
            auroc=auroc,
            auroc_ci_95=auroc_ci,
            eer=eer,
            brier_score=brier,
            selective_risk=selective_risk,
            underpowered=underpowered,
            duplicate_audio_count=duplicate_count,
            speaker_overlap_detected=val_rep.speaker_overlap_detected,
            validation_errors=[],
            per_generator=_summarize(by_gen),
            per_speaker=_summarize(by_spk),
            per_condition=_summarize(by_cond),
        )
