"""Self-Contained Interactive Forensic Case Workbench HTML Exporter (v5.6)."""

from __future__ import annotations

import hashlib
import html
import json
import secrets
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from voiceforensics.provenance.cascade_lab import CascadeSurvivalReport
from voiceforensics.provenance.timeline import VoiceInvestigationReport, _redact_text


def export_interactive_workbench_html(
    investigation: VoiceInvestigationReport,
    output_path: str | Path,
    *,
    consent_evidence: dict[str, Any] | None = None,
    cascade_report: CascadeSurvivalReport | None = None,
    vsif_incident: dict[str, Any] | None = None,
    redact_pii: bool = True,
    exported_by: str = "voiceforensics-workbench",
) -> Path:
    """Export a CSP-hardened interactive HTML forensic workbench linking custody, timeline, consent & cascades."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    ts = investigation.trust_status
    dur = max(investigation.duration_s, 0.1)
    svg_w, svg_h, pad_x = 760, 88, 16
    bars: list[str] = [
        f'<rect x="{pad_x}" y="26" width="{svg_w - 2 * pad_x}" height="28" rx="4" fill="#e2e8f0"/>'
    ]
    for ev in investigation.manipulation_timeline:
        x0 = pad_x + (max(0.0, ev.start_s) / dur) * (svg_w - 2 * pad_x)
        x1 = pad_x + (min(dur, ev.end_s) / dur) * (svg_w - 2 * pad_x)
        w = max(6.0, x1 - x0)
        color = "#dc2626" if ev.severity == "high" else "#d97706"
        det = _redact_text(ev.detail) if redact_pii else ev.detail
        bars.append(
            f'<rect x="{x0:.1f}" y="26" width="{w:.1f}" height="28" rx="3" fill="{color}" fill-opacity="0.85">'
            f"<title>{html.escape(ev.event_type)}: {html.escape(det)}</title></rect>"
        )
    svg_timeline = (
        f'<svg viewBox="0 0 {svg_w} {svg_h}" width="100%" height="{svg_h}" xmlns="http://www.w3.org/2000/svg">'
        + "".join(bars)
        + f'<text x="{pad_x}" y="72" font-size="11" fill="#475569">0.00s</text>'
        + f'<text x="{svg_w - pad_x}" y="72" text-anchor="end" font-size="11" fill="#475569">{dur:.2f}s</text>'
        + "</svg>"
    )

    timeline_rows = "".join(
        f'<tr data-kind="suspicious" data-sev="{html.escape(ev.severity)}">'
        f"<td>{ev.start_s:.2f}s - {ev.end_s:.2f}s</td>"
        f"<td><code>{html.escape(ev.event_type)}</code></td>"
        f"<td>{html.escape(ev.severity)}</td>"
        f"<td>{ev.confidence:.3f}</td>"
        f"<td>{html.escape(_redact_text(ev.detail) if redact_pii else ev.detail)}</td></tr>"
        for ev in investigation.manipulation_timeline
    ) or '<tr data-kind="all"><td colspan="5">No manipulation anomalies detected.</td></tr>'

    graph_rows = "".join(
        f'<tr data-kind="{html.escape(n.evidence_kind)}">'
        f"<td><code>{html.escape(n.stage)}</code></td>"
        f"<td><strong>{html.escape(n.status)}</strong></td>"
        f"<td><code>{html.escape(n.evidence_kind)}</code></td>"
        f"<td>{html.escape(_redact_text(n.summary) if redact_pii else n.summary)}</td></tr>"
        for n in investigation.provenance_graph
    )

    csp_nonce = secrets.token_urlsafe(18)

    consent_section = ""
    if consent_evidence is not None:
        prop = consent_evidence.get("revocation_propagation", {})
        ack_count = html.escape(str(prop.get("acknowledged_count", 0)))
        total_consumers = html.escape(str(prop.get("total_consumers", 0)))
        consent_section = (
            '<div class="card"><h2>Consent &amp; Verified Consumer Revocation Status</h2>'
            f"<p><strong>Consent ID:</strong> <code>{html.escape(str(consent_evidence.get('consent_id', 'n/a')))}</code> · "
            f"<strong>Revoked:</strong> <code>{html.escape(str(consent_evidence.get('revoked', False)))}</code> · "
            f"<strong>Biometric State:</strong> <code>{html.escape(str(consent_evidence.get('biometric_lifecycle_state', 'unknown')))}</code> · "
            f"<strong>Signed Acks:</strong> {ack_count}/{total_consumers} · "
            f"<strong>Pending Alert:</strong> <code>{html.escape(str(prop.get('alert_pending_revocation', False)))}</code></p></div>"
        )

    cascade_section = ""
    if cascade_report is not None:
        c_rows = "".join(
            f"<tr><td>{s.stage_index}</td><td><code>{html.escape(s.stage_name)}</code></td>"
            f"<td>{s.watermark_detected}</td><td>{s.watermark_ber:.3f}</td>"
            f"<td>{s.rhythm_similarity:.3f}</td><td>{s.synthetic_probability:.3f}</td>"
            f"<td><code>{html.escape(s.origin_classification)}</code></td></tr>"
            for s in cascade_report.stages
        )
        cascade_section = (
            '<div class="card"><h2>Multi-Stage Laundering Cascade Survival Curve</h2>'
            f"<p><strong>Watermark Break:</strong> <code>{html.escape(str(cascade_report.watermark_break_stage))}</code> · "
            f"<strong>Forensic Evasion:</strong> <code>{html.escape(str(cascade_report.forensic_evasion_stage))}</code> · "
            f"<strong>Abstention Stage:</strong> <code>{html.escape(str(cascade_report.abstention_triggered_stage))}</code></p>"
            "<table><thead><tr><th>#</th><th>Stage</th><th>WM</th><th>BER</th><th>Rhythm Sim</th><th>P(Synth)</th><th>Origin</th></tr></thead>"
            f"<tbody>{c_rows}</tbody></table></div>"
        )

    vsif_section = ""
    if vsif_incident is not None:
        vsif_json = html.escape(json.dumps(vsif_incident, indent=2, default=str))
        vsif_section = (
            '<div class="card"><h2>Unified Cross-Ecosystem Incident (<code>vsif-1.0</code>)</h2>'
            f"<pre>{vsif_json}</pre></div>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'nonce-{csp_nonce}'; script-src 'nonce-{csp_nonce}'; img-src data:;"/>
<title>VoiceForensics Interactive Case Workbench - {html.escape(investigation.investigation_id)}</title>
<style nonce="{csp_nonce}">
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem auto; max-width: 1020px; color: #0f172a; background: #f8fafc; line-height: 1.5; }}
  .card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 1.2rem; margin-bottom: 1.1rem; }}
  .warn {{ background: #fffbeb; border: 1px solid #f59e0b; padding: 0.85rem; border-radius: 8px; margin-bottom: 1rem; font-size: 0.9rem; }}
  .toolbar button {{ margin-right: 0.4rem; padding: 0.35rem 0.7rem; border: 1px solid #94a3b8; border-radius: 6px; background: #f1f5f9; cursor: pointer; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 0.48rem; text-align: left; }}
  th {{ background: #f1f5f9; }}
  pre {{ background: #0f172a; color: #e2e8f0; padding: 0.9rem; border-radius: 8px; overflow-x: auto; font-size: 0.82rem; }}
</style>
</head>
<body>
  <div class="card">
    <h1>Interactive Forensic Case Workbench</h1>
    <p><strong>Case:</strong> <code>{html.escape(investigation.investigation_id)}</code> · <strong>Verdict:</strong> <code>{html.escape(investigation.overall_verdict)}</code> · <strong>SHA-256:</strong> <code>{html.escape(investigation.original_file_sha256[:24])}...</code></p>
    <p><strong>Cryptographically Intact:</strong> <code>{html.escape(str(ts.cryptographically_intact))}</code> · <strong>Signer Trusted:</strong> <code>{html.escape(str(ts.signer_trusted))}</code> · <strong>Exported By:</strong> <code>{html.escape(exported_by)}</code></p>
  </div>
  <div class="warn"><strong>Disclaimer:</strong> {html.escape(investigation.disclaimer)}</div>
  <div class="card"><h2>Segment Anomaly Timeline</h2>{svg_timeline}</div>
  <div class="card">
    <h2>Interactive Stage &amp; Anomaly Filter</h2>
    <div class="toolbar">
      <button type="button" data-filter="all">All Evidence</button>
      <button type="button" data-filter="cryptographic_fact">Cryptographic Facts Only</button>
      <button type="button" data-filter="algorithmic_estimate">Algorithmic Estimates Only</button>
    </div>
    <table id="stage-table"><thead><tr><th>Stage</th><th>Status</th><th>Evidence Kind</th><th>Summary</th></tr></thead><tbody>{graph_rows}</tbody></table>
  </div>
  <div class="card">
    <h2>Manipulation Events</h2>
    <table><thead><tr><th>Window</th><th>Event</th><th>Severity</th><th>Confidence</th><th>Detail</th></tr></thead><tbody>{timeline_rows}</tbody></table>
  </div>
  {consent_section}
  {cascade_section}
  {vsif_section}
<script nonce="{csp_nonce}">
(function() {{
  function filterRows(kind) {{
    var rows = document.querySelectorAll('#stage-table tbody tr');
    rows.forEach(function(r) {{
      r.style.display = (kind === 'all' || r.dataset.kind === kind) ? '' : 'none';
    }});
  }}
  document.querySelectorAll('.toolbar button[data-filter]').forEach(function(btn) {{
    btn.addEventListener('click', function() {{
      filterRows(btn.getAttribute('data-filter') || 'all');
    }});
  }});
}})();
</script>
</body>
</html>"""
    out.write_text(doc, encoding="utf-8")
    manifest = {
        "schema_version": "vf-workbench-export-v1",
        "investigation_id": investigation.investigation_id,
        "html_sha256": f"sha256:{hashlib.sha256(doc.encode('utf-8')).hexdigest()}",
        "exported_by": exported_by,
        "exported_at_utc": datetime.now(UTC).isoformat(),
    }
    out.with_suffix(".workbench.manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out
