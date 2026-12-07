"""VoiceInvestigator: Granular Trust Verification, Redacted Case Dossiers & Export Manifest (VF-44/45)."""

from __future__ import annotations

import hashlib
import html
import importlib.metadata
import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from voiceforensics.evidence import (
    TrustedSignerRegistry,
    verify_self_signed_integrity_only,
)
from voiceforensics.forensics.analyzer import VoiceForensicAnalyzer
from voiceforensics.models import ForensicEvidenceReport, VoiceEvidenceChain
from voiceforensics.provenance.watermark import SpreadSpectrumWatermarker
from voiceforensics.silence_exploit.silence_guard import SilenceHallucinationGuard

_NON_FORENSIC_DISCLAIMER = (
    "EXPERIMENTAL RESEARCH OUTPUT: Acoustic spoof/splice scores are algorithmic estimates calibrated on "
    "synthetic acoustic priors and have not been validated on ASVspoof 5 or forensic benchmarks. "
    "Cryptographic hashes/signatures are exact; classification verdicts are not standalone legal proof."
)

_EMAIL_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}(?![A-Za-z])")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+\d{1,3}[\s\-]?)?(?:\(\d{2,4}\)|\d{3})[\s\-]\d{3}[\s\-]\d{4}(?!\d)")


def _resolve_vf_version() -> str:
    try:
        return importlib.metadata.version("voiceforensics")
    except importlib.metadata.PackageNotFoundError:
        return "5.8.0"


def _redact_text(text: str) -> str:
    masked = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    return _PHONE_RE.sub("[REDACTED_PHONE]", masked)


class EvidenceTrustStatus(BaseModel):
    """Explicit separation between cryptographic integrity, signer identity & external trust (VF-44)."""

    cryptographically_intact: bool
    signer_identity_known: bool
    signer_trusted: bool
    signer_trusted_at_signing_time: bool
    signing_key_revoked: bool
    timestamp_independently_verified: bool = False
    trust_summary: str


class ProvenanceStageNode(BaseModel):
    """Single stage inside a VoiceInvestigator end-to-end provenance graph."""

    stage: str
    status: str  # ok | suspicious | abstained | not_configured | tampered | untrusted
    evidence_kind: str = "algorithmic_estimate"  # cryptographic_fact | algorithmic_estimate | unverified
    summary: str
    metrics: dict[str, Any] = Field(default_factory=dict)


class ManipulationTimelineEvent(BaseModel):
    """Sorted timeline interval highlighting detected acoustic/provenance anomalies."""

    start_s: float
    end_s: float
    event_type: str
    severity: str
    confidence: float = Field(ge=0.0, le=1.0)
    detail: str


_ULTRASONIC_NOT_SCREENED: dict[str, object] = {
    "status": "not_evaluated",
    "evaluated": False,
    "reason": "No wideband (>=44.1 kHz) original capture supplied.",
}


class VoiceInvestigationReport(BaseModel):
    """Unified forensic investigation dossier bundling analysis, timeline, graph, and trust status."""

    investigation_id: str
    tool_version: str
    source_label: str
    duration_s: float
    sample_rate: int
    original_file_sha256: str
    overall_verdict: str
    abstained: bool
    abstention_reason: str | None = None
    forensic_report: ForensicEvidenceReport
    watermark_probed: bool = False
    watermark_present: bool = False
    watermark_ber: float | None = None
    provenance_graph: list[ProvenanceStageNode] = Field(default_factory=list)
    manipulation_timeline: list[ManipulationTimelineEvent] = Field(default_factory=list)
    evidence_chain: VoiceEvidenceChain
    signer_trusted: bool = False
    trust_status: EvidenceTrustStatus
    ultrasonic_injection: dict[str, object] = Field(default_factory=lambda: dict(_ULTRASONIC_NOT_SCREENED))
    disclaimer: str = _NON_FORENSIC_DISCLAIMER


class VoiceInvestigator:
    """Orchestrates abstention-aware forensics, splice localization, watermark probing & signed dossiers."""

    def __init__(
        self,
        analyzer: VoiceForensicAnalyzer | None = None,
        watermark_engine: SpreadSpectrumWatermarker | None = None,
        silence_guard: SilenceHallucinationGuard | None = None,
        signer_registry: TrustedSignerRegistry | None = None,
    ) -> None:
        self.analyzer = analyzer or VoiceForensicAnalyzer()
        self.watermark_engine = watermark_engine
        self.silence_guard = silence_guard or SilenceHallucinationGuard()
        self.signer_registry = signer_registry

    def investigate(
        self,
        audio: np.ndarray,
        sr: int = 16000,
        *,
        source_label: str = "in-memory.wav",
        original_bytes: bytes | None = None,
        transcript_hint: str | None = None,
        watermark_secret: str | None = None,
        watermark_content_id: str = "default",
        wideband_audio: np.ndarray | None = None,
        wideband_sr: int | None = None,
    ) -> VoiceInvestigationReport:
        """Analyze audio end-to-end and return a provenance-linked VoiceInvestigationReport."""
        report = self.analyzer.analyze_with_abstention(audio, sr, original_bytes=original_bytes)
        if report.chain_of_custody is None:
            raise RuntimeError("VoiceForensicAnalyzer did not produce an Ed25519 custody chain.")

        chain = report.chain_of_custody
        orig_sha = (
            f"sha256:{hashlib.sha256(original_bytes).hexdigest()}"
            if original_bytes is not None
            else chain.original_file_sha256
        )

        nodes: list[ProvenanceStageNode] = [
            ProvenanceStageNode(
                stage="ingest",
                status="ok",
                evidence_kind="cryptographic_fact",
                summary=f"Ingested '{source_label}' ({report.duration_s:.2f}s at {sr} Hz).",
                metrics={"original_file_sha256": orig_sha, "decoded_pcm_sha256": chain.decoded_pcm_sha256},
            )
        ]
        timeline: list[ManipulationTimelineEvent] = []

        abstained = report.origin_classification in {"inconclusive_abstain", "uncertain_open_set"}
        abstention_reason: str | None = None
        if abstained:
            abstention_reason = (
                f"Origin='{report.origin_classification}', confidence='{report.confidence_level}', "
                f"open_set_novelty={report.open_set_novelty_score:.3f}."
            )

        acoustic_status = (
            "abstained"
            if abstained
            else ("suspicious" if report.origin_classification in {"likely_synthetic", "spliced_hybrid"} else "ok")
        )
        nodes.append(
            ProvenanceStageNode(
                stage="acoustic_forensics",
                status=acoustic_status,
                evidence_kind="algorithmic_estimate",
                summary=(
                    f"Algorithmic estimate='{report.origin_classification}' "
                    f"(p_syn={report.synthetic_probability:.3f}, conf='{report.confidence_level}')."
                ),
                metrics={
                    "synthetic_probability": report.synthetic_probability,
                    "open_set_novelty_score": report.open_set_novelty_score,
                    "calibration_domain": report.calibration.evaluation_domain,
                },
            )
        )

        for seg in report.suspicious_segments:
            sev = "high" if seg.synthetic_probability >= 0.75 else "medium"
            timeline.append(
                ManipulationTimelineEvent(
                    start_s=seg.start_s,
                    end_s=seg.end_s,
                    event_type="splice_anomaly" if report.origin_classification == "spliced_hybrid" else "synthetic_segment",
                    severity=sev,
                    confidence=seg.synthetic_probability,
                    detail=(
                        f"Window {seg.start_s:.2f}-{seg.end_s:.2f}s flagged "
                        f"(p_syn={seg.synthetic_probability:.2f}, boundary_anom={seg.splice_boundary_anomaly:.2f})."
                    ),
                )
            )
        for sb in report.splice_boundaries:
            timeline.append(
                ManipulationTimelineEvent(
                    start_s=max(0.0, round(sb.estimated_boundary_s - sb.uncertainty_s, 3)),
                    end_s=min(report.duration_s, round(sb.estimated_boundary_s + sb.uncertainty_s, 3)),
                    event_type="boundary_discontinuity",
                    severity="high" if sb.confidence >= 0.7 else "medium",
                    confidence=sb.confidence,
                    detail=(
                        f"Estimated splice transition near {sb.estimated_boundary_s:.2f}s "
                        f"(+/-{sb.uncertainty_s:.2f}s, {sb.calibration_method})."
                    ),
                )
            )

        splice_status = "suspicious" if (report.splice_boundaries or report.suspicious_segments) else "ok"
        nodes.append(
            ProvenanceStageNode(
                stage="splice_localization",
                status=splice_status,
                evidence_kind="algorithmic_estimate",
                summary=f"{len(report.suspicious_segments)} suspicious segment(s), {len(report.splice_boundaries)} refined boundary estimate(s).",
                metrics={
                    "suspicious_segment_count": len(report.suspicious_segments),
                    "boundary_count": len(report.splice_boundaries),
                },
            )
        )

        wm_probed = False
        wm_present = False
        wm_ber: float | None = None
        wm_engine = self.watermark_engine or (
            SpreadSpectrumWatermarker(secret_key=watermark_secret) if watermark_secret else None
        )
        if wm_engine is not None:
            wm_probed = True
            wm_res = wm_engine.detect(audio, sr=sr, content_id=watermark_content_id)
            wm_present = wm_res.watermark_detected
            wm_ber = wm_res.bit_error_rate
            nodes.append(
                ProvenanceStageNode(
                    stage="watermark_probe",
                    status="ok" if wm_present else "suspicious",
                    evidence_kind="algorithmic_estimate",
                    summary=(
                        f"DSSS-v2 watermark {'detected' if wm_present else 'not detected'} "
                        f"(BER={wm_ber:.3f}, p={wm_res.p_value:.3g})."
                    ),
                    metrics={"watermark_detected": wm_present, "ber": wm_ber, "matched_key_id": wm_res.matched_key_id},
                )
            )
            if not wm_present:
                timeline.append(
                    ManipulationTimelineEvent(
                        start_s=0.0,
                        end_s=report.duration_s,
                        event_type="watermark_missing",
                        severity="low",
                        confidence=round(min(1.0, wm_ber), 4),
                        detail=f"Expected watermark sync absent or stripped across clip (BER={wm_ber:.3f}).",
                    )
                )
        else:
            nodes.append(
                ProvenanceStageNode(
                    stage="watermark_probe",
                    status="not_configured",
                    evidence_kind="unverified",
                    summary="Watermark probe skipped (no watermark_secret or SpreadSpectrumWatermarker configured).",
                    metrics={},
                )
            )

        silence_flagged = False
        if transcript_hint is not None:
            s_res = self.silence_guard.inspect(audio, sr, transcript_hint)
            silence_flagged = s_res.action == "drop_phantom"
            s_status = "suspicious" if s_res.action != "allow" else "ok"
            nodes.append(
                ProvenanceStageNode(
                    stage="silence_exploit_guard",
                    status=s_status,
                    evidence_kind="algorithmic_estimate",
                    summary=f"Silence guard action='{s_res.action}' (risk={s_res.hallucination_risk:.2f}, rms={s_res.segment_rms_db:.1f} dBFS).",
                    metrics={"action": s_res.action, "hallucination_risk": s_res.hallucination_risk, "voiced_ratio": s_res.voiced_ratio},
                )
            )
            if s_res.action != "allow":
                timeline.append(
                    ManipulationTimelineEvent(
                        start_s=0.0,
                        end_s=report.duration_s,
                        event_type="silence_hallucination_risk",
                        severity="high" if silence_flagged else "medium",
                        confidence=s_res.hallucination_risk,
                        detail="; ".join(s_res.reasons) or f"Silence exploit risk action={s_res.action}.",
                    )
                )

        # VF-44: Granular external trust status (never infer trusted signer without registry!)
        if self.signer_registry is not None:
            ver = self.signer_registry.verify_chain(chain)
            signer_known = self.signer_registry.get_signer(chain.signer_id) is not None
            trust_status = EvidenceTrustStatus(
                cryptographically_intact=ver.cryptographically_intact,
                signer_identity_known=signer_known,
                signer_trusted=ver.signer_trusted,
                signer_trusted_at_signing_time=ver.key_valid_at_signing_time and not ver.signer_revoked,
                signing_key_revoked=ver.signer_revoked,
                timestamp_independently_verified=False,
                trust_summary=(
                    f"TRUSTED via TrustedSignerRegistry (signer='{chain.signer_id}'; timestamp self-asserted, not external TSA)."
                    if ver.valid
                    else f"UNTRUSTED ({', '.join(ver.reasons)})"
                ),
            )
            ev_status = "ok" if ver.valid else "tampered"
        else:
            self_res = verify_self_signed_integrity_only(chain)
            trust_status = EvidenceTrustStatus(
                cryptographically_intact=self_res.cryptographically_intact,
                signer_identity_known=False,
                signer_trusted=False,
                signer_trusted_at_signing_time=False,
                signing_key_revoked=False,
                timestamp_independently_verified=False,
                trust_summary=(
                    "UNTRUSTED: Cryptographic signature matches embedded key only; "
                    "no external TrustedSignerRegistry or independent timestamp authority verified."
                ),
            )
            ev_status = "untrusted"

        nodes.append(
            ProvenanceStageNode(
                stage="evidence_trust",
                status=ev_status,
                evidence_kind="cryptographic_fact" if trust_status.signer_trusted else "unverified",
                summary=trust_status.trust_summary,
                metrics={
                    "evidence_id": chain.evidence_id,
                    "chain_tip_hash": chain.chain_tip_hash,
                    **trust_status.model_dump(mode="json"),
                },
            )
        )

        if abstained:
            verdict = "INCONCLUSIVE_ABSTAIN"
        elif silence_flagged:
            verdict = "SILENCE_EXPLOIT_SUSPECTED"
        elif report.origin_classification == "spliced_hybrid":
            verdict = "PARTIAL_SPLICE_DETECTED"
        elif report.origin_classification == "likely_synthetic":
            verdict = "SYNTHETIC_SUSPECTED"
        else:
            verdict = "AUTHENTIC_LIKELY"

        timeline.sort(key=lambda e: (e.start_s, e.end_s))
        ultrasonic: dict[str, object] | None = None
        if wideband_audio is not None and wideband_sr:
            from voiceforensics.forensics.inaudible import detect_inaudible_injection

            ultrasonic = detect_inaudible_injection(wideband_audio, int(wideband_sr)).summary()
        return VoiceInvestigationReport(
            investigation_id=f"inv-{uuid.uuid4().hex[:10]}",
            tool_version=_resolve_vf_version(),
            source_label=source_label,
            duration_s=report.duration_s,
            sample_rate=sr,
            original_file_sha256=orig_sha,
            overall_verdict=verdict,
            abstained=abstained,
            abstention_reason=abstention_reason,
            forensic_report=report,
            watermark_probed=wm_probed,
            watermark_present=wm_present,
            watermark_ber=wm_ber,
            provenance_graph=nodes,
            manipulation_timeline=timeline,
            evidence_chain=chain,
            signer_trusted=trust_status.signer_trusted,
            ultrasonic_injection=ultrasonic or dict(_ULTRASONIC_NOT_SCREENED),
            trust_status=trust_status,
        )


def export_case_report_html(
    report: VoiceInvestigationReport,
    out_path: str | Path,
    *,
    redact_pii: bool = True,
    restricted_mode: bool = False,
    exported_by: str = "investigator",
    write_manifest: bool = True,
) -> Path:
    """Export a CSP-hardened, PII-redacted standalone HTML dossier + export audit manifest (VF-45)."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    exported_at = datetime.now(UTC).isoformat()

    raw_label = report.source_label
    if restricted_mode:
        label_digest = hashlib.sha256(raw_label.encode("utf-8")).hexdigest()[:12]
        display_source = f"[RESTRICTED:{label_digest}]"
    elif redact_pii:
        display_source = _redact_text(raw_label)
    else:
        display_source = raw_label

    dur = max(float(report.duration_s), 0.1)
    svg_w = 820
    svg_h = 92
    pad_x = 20
    track_w = svg_w - 2 * pad_x

    bars_svg: list[str] = [
        f'<rect x="{pad_x}" y="28" width="{track_w}" height="28" rx="6" fill="#e2e8f0" stroke="#94a3b8"/>'
    ]
    visible_events = [] if restricted_mode else report.manipulation_timeline
    for ev in visible_events:
        x0 = pad_x + (max(0.0, ev.start_s) / dur) * track_w
        x1 = pad_x + (min(dur, max(ev.start_s + 0.05, ev.end_s)) / dur) * track_w
        w = max(4.0, x1 - x0)
        color = "#dc2626" if ev.severity == "high" else ("#d97706" if ev.severity == "medium" else "#2563eb")
        detail_txt = _redact_text(ev.detail) if redact_pii else ev.detail
        label = html.escape(f"{ev.event_type} ({ev.start_s:.2f}-{ev.end_s:.2f}s, {ev.confidence:.2f})")
        bars_svg.append(
            f'<rect x="{x0:.1f}" y="28" width="{w:.1f}" height="28" rx="3" fill="{color}" fill-opacity="0.82">'
            f"<title>{label}: {html.escape(detail_txt)}</title></rect>"
        )
    svg_markup = (
        f'<svg viewBox="0 0 {svg_w} {svg_h}" width="100%" height="{svg_h}" xmlns="http://www.w3.org/2000/svg">'
        + "".join(bars_svg)
        + f'<text x="{pad_x}" y="76" font-size="12" fill="#475569">0.00s</text>'
        + f'<text x="{svg_w - pad_x}" y="76" text-anchor="end" font-size="12" fill="#475569">{dur:.2f}s</text>'
        + "</svg>"
    )

    stage_rows = "".join(
        f"<tr><td><code>{html.escape(n.stage)}</code></td>"
        f"<td><strong>{html.escape(n.status)}</strong></td>"
        f"<td><code>{html.escape(n.evidence_kind)}</code></td>"
        f"<td>{html.escape(_redact_text(n.summary) if (redact_pii and n.stage != 'ingest') else (display_source if n.stage == 'ingest' and restricted_mode else (_redact_text(n.summary) if redact_pii else n.summary)))}</td></tr>"
        for n in report.provenance_graph
    )
    timeline_rows = (
        '<tr><td colspan="5">Segment details suppressed in restricted investigator mode.</td></tr>'
        if restricted_mode
        else (
            "".join(
                f"<tr><td>{ev.start_s:.2f}s - {ev.end_s:.2f}s</td>"
                f"<td><code>{html.escape(ev.event_type)}</code></td>"
                f"<td>{html.escape(ev.severity)}</td>"
                f"<td>{ev.confidence:.3f}</td>"
                f"<td>{html.escape(_redact_text(ev.detail) if redact_pii else ev.detail)}</td></tr>"
                for ev in report.manipulation_timeline
            )
            or '<tr><td colspan="5">No manipulation anomalies flagged in timeline.</td></tr>'
        )
    )
    custody_rows = "".join(
        f"<tr><td>{ev.seq}</td><td><code>{html.escape(ev.event_type)}</code></td>"
        f"<td>{html.escape(ev.timestamp_utc)}</td>"
        f"<td><code>{html.escape(ev.event_hash[:24])}...</code></td></tr>"
        for ev in report.evidence_chain.events
    )

    verdict_color = "#15803d" if report.overall_verdict == "AUTHENTIC_LIKELY" else (
        "#b45309" if report.abstained else "#b91c1c"
    )
    ts = report.trust_status
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:;"/>
<title>VoiceForensics Investigation Dossier - {html.escape(report.investigation_id)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem auto; max-width: 960px; color: #0f172a; background: #f8fafc; line-height: 1.5; }}
  .card {{ background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 1.25rem; margin-bottom: 1.25rem; }}
  .badge {{ display: inline-block; padding: 0.25rem 0.7rem; border-radius: 999px; color: #fff; font-weight: 600; background: {verdict_color}; }}
  .warn {{ background: #fffbeb; border: 1px solid #f59e0b; padding: 0.9rem; border-radius: 8px; margin-bottom: 1.25rem; font-size: 0.92rem; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.92rem; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; text-align: left; padding: 0.5rem; vertical-align: top; }}
  th {{ background: #f1f5f9; }}
  code {{ background: #f1f5f9; padding: 0.1rem 0.3rem; border-radius: 4px; font-size: 0.86rem; }}
</style>
</head>
<body>
  <div class="card">
    <h1>VoiceForensics Case Dossier <code>{html.escape(report.investigation_id)}</code></h1>
    <p><span class="badge">{html.escape(report.overall_verdict)}</span> &nbsp; Version <code>{html.escape(report.tool_version)}</code>
       &nbsp;|&nbsp; Redacted PII: <code>{redact_pii}</code> &nbsp;|&nbsp; Restricted Mode: <code>{restricted_mode}</code></p>
    <p><strong>Source:</strong> {html.escape(display_source)} &nbsp;|&nbsp;
       <strong>Duration:</strong> {report.duration_s:.2f}s &nbsp;|&nbsp;
       <strong>Sample Rate:</strong> {report.sample_rate} Hz</p>
    <p><strong>Original File SHA-256 (Cryptographic Fact):</strong> <code>{html.escape(report.original_file_sha256)}</code></p>
    <p><strong>Ed25519 Chain Tip:</strong> <code>{html.escape(report.evidence_chain.chain_tip_hash)}</code> (signer: <code>{html.escape(report.evidence_chain.signer_id)}</code>)</p>
  </div>
  <div class="warn"><strong>Methodology &amp; Non-Forensic Disclaimer:</strong> {html.escape(report.disclaimer)}</div>
  <div class="card">
    <h2>Cryptographic Evidence Trust Matrix (Exact Facts vs Unverified Claims)</h2>
    <table>
      <tr><th>Check</th><th>Result</th></tr>
      <tr><td>Cryptographically Intact (Events + Ed25519 Signature)</td><td><strong>{ts.cryptographically_intact}</strong></td></tr>
      <tr><td>Signer Identity Known in Registry</td><td><strong>{ts.signer_identity_known}</strong></td></tr>
      <tr><td>Signer Trusted (Registered &amp; Unrevoked)</td><td><strong>{ts.signer_trusted}</strong></td></tr>
      <tr><td>Signer Key Valid at Signing Time</td><td><strong>{ts.signer_trusted_at_signing_time}</strong></td></tr>
      <tr><td>Signing Key Currently Revoked</td><td><strong>{ts.signing_key_revoked}</strong></td></tr>
      <tr><td>Timestamp Independently Verified (External TSA)</td><td><strong>{ts.timestamp_independently_verified}</strong></td></tr>
      <tr><td>Summary</td><td>{html.escape(ts.trust_summary)}</td></tr>
    </table>
  </div>
  <div class="card">
    <h2>Manipulation Timeline Visualization (Algorithmic Estimate)</h2>
    {svg_markup}
    <table><thead><tr><th>Window</th><th>Event</th><th>Severity</th><th>Confidence</th><th>Detail</th></tr></thead>
    <tbody>{timeline_rows}</tbody></table>
  </div>
  <div class="card">
    <h2>Multi-Stage Provenance Graph</h2>
    <table><thead><tr><th>Stage</th><th>Status</th><th>Evidence Kind</th><th>Summary</th></tr></thead>
    <tbody>{stage_rows}</tbody></table>
  </div>
  <div class="card">
    <h2>Ed25519 Custody Chain (<code>{html.escape(report.evidence_chain.evidence_id)}</code>)</h2>
    <table><thead><tr><th>Seq</th><th>Event Type</th><th>Timestamp UTC</th><th>Event SHA-256</th></tr></thead>
    <tbody>{custody_rows}</tbody></table>
  </div>
  <p style="font-size:0.82rem;color:#64748b;">Exported by {html.escape(exported_by)} at {html.escape(exported_at)}</p>
</body>
</html>
"""
    dest.write_text(doc, encoding="utf-8")
    if write_manifest:
        html_sha = f"sha256:{hashlib.sha256(dest.read_bytes()).hexdigest()}"
        manifest = {
            "schema_version": "vf-export-manifest-v1",
            "investigation_id": report.investigation_id,
            "html_file": dest.name,
            "html_sha256": html_sha,
            "original_file_sha256": report.original_file_sha256,
            "evidence_id": report.evidence_chain.evidence_id,
            "signer_trusted": ts.signer_trusted,
            "cryptographically_intact": ts.cryptographically_intact,
            "redaction_applied": redact_pii,
            "restricted_mode": restricted_mode,
            "exported_by": exported_by,
            "exported_at_utc": exported_at,
        }
        manifest_path = dest.with_suffix(".manifest.json")
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return dest
