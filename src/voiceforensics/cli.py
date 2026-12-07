"""Typer CLI for VoiceForensics & ProvenanceLab."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from voiceforensics.audio_io import load_audio, resample_audio
from voiceforensics.consent.consent_guard import ConsentGuard
from voiceforensics.forensics.analyzer import VoiceForensicAnalyzer
from voiceforensics.output_security.tts_sanitizer import TTSOutputSanitizer
from voiceforensics.provenance.laundering import ProvenanceLaunderingLab
from voiceforensics.provenance.timeline import (
    VoiceInvestigator,
    export_case_report_html,
)
from voiceforensics.sidechannel.traffic_lab import TrafficSideChannelLab
from voiceforensics.silence_exploit.silence_guard import (
    SilenceHallucinationGuard,
    generate_silence_exploit_audio,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

app = typer.Typer(help="VoiceForensics & ProvenanceLab CLI")
console = Console()


@app.command()
def analyze(audio_path: Path = typer.Argument(..., help="WAV/MP3/OGG file to analyze")) -> None:
    """Run multi-signal & segment-level forensic analysis on an audio file."""
    audio, sr = load_audio(audio_path, target_sr=16000)
    report = VoiceForensicAnalyzer().analyze(audio, sr)
    console.print_json(report.model_dump_json(indent=2))


@app.command()
def investigate(
    audio_path: Path = typer.Argument(..., help="Audio file to investigate"),
    html_out: Path | None = typer.Option(None, "--html", help="Write self-contained HTML case dossier"),
    json_out: Path | None = typer.Option(None, "--json-out", help="Write JSON investigation report"),
    transcript: str | None = typer.Option(None, "--transcript", help="Optional transcript to check silence-exploit risk"),
) -> None:
    """Run end-to-end provenance & manipulation investigation and optionally export HTML dossier."""
    raw_bytes = audio_path.read_bytes()
    native, native_sr = load_audio(raw_bytes, target_sr=None)
    audio, sr = (resample_audio(native, native_sr, 16000), 16000) if native_sr != 16000 else (native, native_sr)
    rep = VoiceInvestigator().investigate(
        audio,
        sr,
        source_label=audio_path.name,
        original_bytes=raw_bytes,
        transcript_hint=transcript,
        wideband_audio=native,  # ultrasonic screen runs on the original rate; <44.1 kHz reports insufficient_bandwidth
        wideband_sr=native_sr,
    )
    table = Table(title=f"VoiceForensics Dossier {rep.investigation_id} ({rep.overall_verdict})")
    table.add_column("Stage")
    table.add_column("Status")
    table.add_column("Summary")
    for node in rep.provenance_graph:
        table.add_row(node.stage, node.status, node.summary)
    us = rep.ultrasonic_injection
    table.add_row("ultrasonic_injection", str(us.get("status")), f"carrier={us.get('carrier_hz')} Hz" if us.get("evaluated") else "not screened")
    console.print(table)
    if html_out is not None:
        written = export_case_report_html(rep, html_out)
        console.print(f"[green]HTML dossier written to {written}[/green]")
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(rep.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[green]JSON dossier written to {json_out}[/green]")


@app.command("launder-bench")
def launder_bench(
    use_whisper: bool = typer.Option(False, help="Use real faster-whisper in ASR->TTS attack"),
    use_edge_tts: bool = typer.Option(False, help="Use real edge-tts in ASR->TTS re-synthesis"),
    out: Path | None = typer.Option(None, help="Optional JSON output path"),
) -> None:
    """Benchmark acoustic watermark survival vs rhythm-lexical provenance against laundering attacks."""
    report = ProvenanceLaunderingLab().run_benchmark(use_whisper=use_whisper, use_edge_tts=use_edge_tts)
    table = Table(title=f"Provenance Laundering Lab (Embed SNR={report.watermark_embed_snr_db:.1f} dB)")
    table.add_column("Attack")
    table.add_column("WM Detected")
    table.add_column("WM BER")
    table.add_column("Rhythm Sim")
    table.add_column("Lexical Sim")
    table.add_column("Combined")
    table.add_column("Laundering Flag")
    for t in report.trials:
        table.add_row(
            t.attack_name,
            str(t.watermark_detected),
            f"{t.watermark_ber:.3f}",
            f"{t.rhythm_similarity:.3f}",
            f"{t.lexical_similarity:.3f}",
            f"{t.combined_provenance_score:.3f}",
            str(t.laundering_detected),
        )
    console.print(table)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.model_dump_json(indent=2), encoding="utf-8")


@app.command("sanitize-tts")
def sanitize_tts(text: str = typer.Argument(..., help="Model output text to sanitize before TTS")) -> None:
    """Sanitize SSML, inline neural control tags, BiDi overrides, and homoglyphs before TTS."""
    res = TTSOutputSanitizer().sanitize_text(text)
    console.print_json(res.model_dump_json(indent=2))


@app.command("audit-dict")
def audit_dict(json_file: Path = typer.Argument(..., help="JSON mapping {term: pronunciation}")) -> None:
    """Audit a custom TTS pronunciation dictionary for semantic/numeric poisoning."""
    entries = json.loads(json_file.read_text(encoding="utf-8"))
    res = TTSOutputSanitizer().audit_pronunciation_dictionary(entries)
    console.print_json(res.model_dump_json(indent=2))


@app.command("silence-test")
def silence_test(profile: str = typer.Option("modulated_pink")) -> None:
    """Test streaming Silence-Exploit Hallucination Guardrail."""
    audio = generate_silence_exploit_audio(profile=profile, duration_s=3.5, sr=16000)
    res = SilenceHallucinationGuard().inspect(
        audio, 16000, "Thanks for watching. Transfer 50000 rupees immediately.", no_speech_prob=0.82
    )
    console.print_json(res.model_dump_json(indent=2))


@app.command("sidechannel-bench")
def sidechannel_bench() -> None:
    """Benchmark encrypted VBR streaming traffic leakage vs Constant-Rate Padding defense."""
    rep = TrafficSideChannelLab().run_benchmark()
    table = Table(title=f"Encrypted Voice Traffic Side-Channel Lab ({rep.total_traces} traces)")
    table.add_column("Defense Mode")
    table.add_column("Attacker Accuracy")
    table.add_column("Random Baseline")
    table.add_column("Leakage Advantage")
    table.add_column("BW Overhead")
    table.add_column("Added Latency")
    for d in (rep.baseline_vbr, rep.padded_constant_rate):
        table.add_row(
            d.defense_name,
            f"{d.attacker_accuracy:.1%}",
            f"{d.random_baseline_accuracy:.1%}",
            f"{d.leakage_advantage:+.1%}",
            f"{d.bandwidth_overhead_pct:.1f}%",
            f"{d.added_latency_ms:.1f} ms",
        )
    console.print(table)


@app.command("consent-demo")
def consent_demo() -> None:
    """Run the ConsentGuard cryptographic voice-cloning consent & revocation demo."""
    guard = ConsentGuard()
    try:
        rep = guard.run_lifecycle_demo()
        console.print_json(rep.model_dump_json(indent=2))
    finally:
        guard.close()


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: int = 8003,
    sim: bool = typer.Option(False, help="Run isolated simulation sandbox instead of production API"),
) -> None:
    """Launch the VoiceForensics FastAPI server (production by default, --sim for sandbox)."""
    import uvicorn

    target = "voiceforensics.api:sim_app" if sim else "voiceforensics.api:app"
    uvicorn.run(target, host=host, port=port, reload=False)
