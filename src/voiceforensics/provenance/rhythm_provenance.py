"""Sequence-aware Rhythm-Prosody-Lexical Similarity Engine (separates content match from origin proof)."""

from __future__ import annotations

import hashlib
import itertools
import re
from difflib import SequenceMatcher

import librosa
import numpy as np
from scipy import signal

from voiceforensics.models import ProvenanceSignature

_STOPWORDS = {"the", "a", "an", "is", "are", "to", "of", "and", "in", "on", "for", "that", "this"}


def _canonical_tokens(transcript: str) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9\u0900-\u0D7F]+", transcript.lower())
    return [w for w in words if w not in _STOPWORDS and len(w) > 1]


def _simhash(tokens: list[str], n_bits: int = 64) -> str:
    if not tokens:
        return "0" * (n_bits // 4)
    v = np.zeros(n_bits, dtype=np.int32)
    for tok in tokens:
        h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:16], 16)
        for b in range(n_bits):
            v[b] += 1 if (h >> b) & 1 else -1
    bits = 0
    for b in range(n_bits):
        if v[b] > 0:
            bits |= 1 << b
    return f"{bits:016x}"


def _sequence_aware_lexical_similarity(tokens_a: list[str], tokens_b: list[str]) -> float:
    """Compare ordered token sequences + bigrams rather than orderless set Jaccard (VF-16)."""
    if not tokens_a or not tokens_b:
        return 0.0
    seq_ratio = SequenceMatcher(None, tokens_a, tokens_b).ratio()
    bigrams_a = set(itertools.pairwise(tokens_a))
    bigrams_b = set(itertools.pairwise(tokens_b))
    if bigrams_a or bigrams_b:
        bg_jac = len(bigrams_a & bigrams_b) / max(len(bigrams_a | bigrams_b), 1)
    else:
        bg_jac = seq_ratio
    return 0.55 * seq_ratio + 0.45 * bg_jac


class RhythmProvenanceEngine:
    """Extracts and compares sequence-aware content + rhythm + prosody signals across re-synthesis."""

    def extract_signature(
        self, audio: np.ndarray, sr: int = 16000, transcript: str = ""
    ) -> ProvenanceSignature:
        y = audio.astype(np.float64, copy=False)
        dur_s = max(len(y) / max(sr, 1), 0.1)

        env = np.abs(signal.hilbert(y)) if len(y) > 32 else np.zeros(1)
        sos = signal.butter(2, 10.0, btype="lowpass", fs=sr, output="sos")
        smooth = signal.sosfilt(sos, env)
        ds = max(1, sr // 100)
        env100 = smooth[::ds]
        peaks, _ = signal.find_peaks(
            env100, distance=10, prominence=max(float(np.std(env100)) * 0.35, 1e-4)
        )
        if len(peaks) >= 2:
            iois = np.diff(peaks) / 100.0
            hist, _ = np.histogram(iois, bins=np.linspace(0.08, 0.80, 9))
            hist_norm = (hist / max(float(np.sum(hist)), 1.0)).tolist()
        else:
            hist_norm = [0.0] * 8

        f0 = librosa.yin(y.astype(np.float32), fmin=65.0, fmax=400.0, sr=sr, frame_length=1024, hop_length=256)
        valid = f0[(f0 > 70.0) & (f0 < 380.0)]
        contour_bins: list[int] = []
        if len(valid) >= 8:
            chunks = np.array_split(valid, 8)
            means = [float(np.mean(c)) for c in chunks]
            med = float(np.median(means))
            for m in means:
                if m > med * 1.04:
                    contour_bins.append(1)
                elif m < med * 0.96:
                    contour_bins.append(-1)
                else:
                    contour_bins.append(0)
        else:
            contour_bins = [0] * 8

        tokens = _canonical_tokens(transcript)
        simhash = _simhash(tokens)

        return ProvenanceSignature(
            ioi_histogram=[round(float(x), 4) for x in hist_norm],
            pitch_contour_bins=contour_bins,
            lexical_tokens=tokens,
            lexical_simhash=simhash,
            speech_rate_hz=round(len(peaks) / dur_s, 2),
        )

    def compare(
        self,
        orig: ProvenanceSignature,
        cand: ProvenanceSignature,
        watermark_detected: bool,
    ) -> dict[str, float | bool | str]:
        a = np.array(orig.ioi_histogram, dtype=np.float64)
        b = np.array(cand.ioi_histogram, dtype=np.float64)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        rhythm_sim = float(np.dot(a, b) / denom) if denom > 1e-8 else 0.0

        matches = sum(1 for x, y in zip(orig.pitch_contour_bins, cand.pitch_contour_bins) if x == y)
        prosody_sim = matches / max(len(orig.pitch_contour_bins), 1)
        lex_sim = _sequence_aware_lexical_similarity(orig.lexical_tokens, cand.lexical_tokens)

        content_score = lex_sim
        if orig.lexical_tokens and cand.lexical_tokens:
            combined = 0.55 * lex_sim + 0.30 * rhythm_sim + 0.15 * prosody_sim
        else:
            combined = 0.70 * rhythm_sim + 0.30 * prosody_sim

        # VF-16: Clearly distinguish content similarity from common-origin laundering proof
        if watermark_detected:
            evidence = "acoustic_watermark_intact"
            laundering_suspected = False
        elif combined >= 0.55:
            evidence = "high_content_and_cadence_similarity_without_watermark (circumstantial_laundering_indicator)"
            laundering_suspected = True
        else:
            evidence = "no_provenance_link"
            laundering_suspected = False

        return {
            "rhythm_similarity": round(rhythm_sim, 4),
            "prosody_similarity": round(prosody_sim, 4),
            "lexical_similarity": round(lex_sim, 4),
            "content_similarity_score": round(content_score, 4),
            "combined_provenance_score": round(combined, 4),
            "origin_laundering_evidence": evidence,
            "laundering_detected": laundering_suspected,
        }
