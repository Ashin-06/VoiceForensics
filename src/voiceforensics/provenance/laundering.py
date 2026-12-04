"""Provenance Laundering Lab: empirically tests Acoustic Watermark vs ASR->TTS Round-Trip."""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging

import av
import numpy as np

from voiceforensics.audio_io import generate_natural_like_speech, resample_audio
from voiceforensics.forensics.degradation import (
    apply_g711_ulaw_8khz,
    apply_lossy_compression,
    apply_noise,
    apply_speed_pitch,
)
from voiceforensics.models import LaunderingBenchmarkReport, LaunderingTrialResult
from voiceforensics.provenance.rhythm_provenance import RhythmProvenanceEngine
from voiceforensics.provenance.watermark import SpreadSpectrumWatermarker


def _decode_mp3(mp3_bytes: bytes, target_sr: int = 16000) -> np.ndarray:
    chunks: list[np.ndarray] = []
    sr = target_sr
    with av.open(io.BytesIO(mp3_bytes), format="mp3") as c:
        st = next(s for s in c.streams if s.type == "audio")
        sr = int(st.rate or 24000)
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
        for frame in c.decode(st):
            res = resampler.resample(frame)
            if not isinstance(res, list):
                res = [res]
            for rf in res:
                chunks.append(rf.to_ndarray().reshape(-1).astype(np.float32))
    arr = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    return resample_audio(arr, sr, target_sr)


def _resynthesize_tts(
    transcript: str,
    voice: str = "en-US-GuyNeural",
    allow_network: bool = False,
    target_sr: int = 16000,
) -> np.ndarray:
    """Re-synthesize transcript via edge-tts (different speaker) or clean offline TTS fallback."""
    if allow_network and transcript.strip():
        try:
            import edge_tts

            async def _run() -> bytes:
                comm = edge_tts.Communicate(text=transcript, voice=voice)
                parts: list[bytes] = []
                async for item in comm.stream():
                    if item["type"] == "audio":
                        parts.append(item["data"])
                return b"".join(parts)

            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop and loop.is_running():
                import concurrent.futures

                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    mp3 = pool.submit(lambda: asyncio.run(_run())).result(timeout=30)
            else:
                mp3 = asyncio.run(_run())
            if mp3:
                return _decode_mp3(mp3, target_sr=target_sr)
        except (RuntimeError, OSError, TimeoutError, ValueError) as exc:
            logging.getLogger(__name__).debug("edge-tts re-synthesis failed, using offline fallback: %s", exc)

    # Deterministic re-synthesis with a completely different speaker timbre & phase
    seed = int(hashlib.sha256(f"resynth:{voice}:{transcript}".encode()).hexdigest()[:8], 16)
    return generate_natural_like_speech(3.0, sr=target_sr, seed=seed)


class ProvenanceLaunderingLab:
    """Benchmarks acoustic watermark survival vs rhythm-lexical provenance against laundering attacks."""

    def __init__(self, secret_key: str | None = None) -> None:
        self.wm = SpreadSpectrumWatermarker(secret_key=secret_key)
        self.rhythm = RhythmProvenanceEngine()

    def run_benchmark(
        self,
        source_audio: np.ndarray | None = None,
        sr: int = 16000,
        source_transcript: str = "Please verify the invoice amount of fifteen thousand rupees before approval.",
        use_whisper: bool = False,
        use_edge_tts: bool = False,
    ) -> LaunderingBenchmarkReport:
        if source_audio is None:
            source_audio = generate_natural_like_speech(3.2, sr=sr, seed=42)

        payload = "10110011101001011100101001101001"
        wm_audio, embed_res = self.wm.embed(source_audio, sr=sr, payload_bits=payload)
        orig_sig = self.rhythm.extract_signature(wm_audio, sr=sr, transcript=source_transcript)

        # Define physical + codec + semantic laundering attacks
        attacks: list[tuple[str, np.ndarray, str]] = [
            ("clean_watermarked", wm_audio, source_transcript),
            ("pstn_g711_8khz", apply_g711_ulaw_8khz(wm_audio, sr), source_transcript),
            ("mp3_32kbps_lossy", apply_lossy_compression(wm_audio, sr, codec="mp3", bitrate=32000), source_transcript),
            ("additive_noise_15db", apply_noise(wm_audio, snr_db=15.0, seed=7), source_transcript),
            ("speed_pitch_shift", apply_speed_pitch(wm_audio, sr, rate=1.06, semitones=0.8), source_transcript),
        ]

        # Semantic ASR -> TTS round-trip laundering attack
        laundered_transcript = source_transcript
        if use_whisper:
            try:
                from faster_whisper import WhisperModel

                model = WhisperModel("tiny", device="cpu", compute_type="int8")
                segs, _ = model.transcribe(wm_audio.astype(np.float32), beam_size=2)
                t_out = " ".join((s.text or "").strip() for s in segs).strip()
                if t_out:
                    laundered_transcript = t_out
            except (ImportError, RuntimeError, OSError, ValueError) as exc:
                logging.getLogger(__name__).debug("Whisper laundering pass failed, keeping source transcript: %s", exc)

        resynth_audio = _resynthesize_tts(
            laundered_transcript,
            voice="en-US-GuyNeural",
            allow_network=use_edge_tts,
            target_sr=sr,
        )
        attacks.append(("asr_tts_semantic_laundering", resynth_audio, laundered_transcript))

        trials: list[LaunderingTrialResult] = []
        for atk_name, atk_audio, cand_text in attacks:
            det = self.wm.detect(atk_audio, sr=sr, expected_bits=payload)
            cand_sig = self.rhythm.extract_signature(atk_audio, sr=sr, transcript=cand_text)
            comp = self.rhythm.compare(orig_sig, cand_sig, watermark_detected=det.watermark_detected)
            trials.append(
                LaunderingTrialResult(
                    attack_name=atk_name,
                    watermark_detected=det.watermark_detected,
                    watermark_ber=det.bit_error_rate,
                    watermark_p_value=det.p_value,
                    rhythm_similarity=float(comp["rhythm_similarity"]),
                    prosody_similarity=float(comp["prosody_similarity"]),
                    lexical_similarity=float(comp["lexical_similarity"]),
                    content_similarity_score=float(comp["content_similarity_score"]),
                    combined_provenance_score=float(comp["combined_provenance_score"]),
                    origin_laundering_evidence=str(comp["origin_laundering_evidence"]),
                    laundering_detected=bool(comp["laundering_detected"]),
                    asr_transcript=cand_text if "laundering" in atk_name else "",
                )
            )

        return LaunderingBenchmarkReport(
            source_transcript=source_transcript,
            watermark_embed_snr_db=embed_res.snr_db,
            trials=trials,
        )
