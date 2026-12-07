"""Inaudible (ultrasonic) voice-command injection detection, DolphinAttack style.

The attack amplitude-modulates a spoken command onto a >20 kHz carrier; microphone non-linearity
demodulates it into the speech band, so the assistant hears a command the people in the room do not.
A recording made at >= 48 kHz still holds the carrier, and its envelope carries speech-band content.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

DETECTOR_VERSION = "inaudible-am-1.1"


@dataclass
class InaudibleInjectionReport:
    # injection_suspected | no_injection_detected | insufficient_bandwidth | insufficient_audio | invalid_input
    # Only "no_injection_detected" is a negative result; the others mean the audio could not be screened.
    status: str
    suspected: bool
    ultrasonic_energy_ratio: float
    carrier_hz: float | None
    envelope_speech_ratio: float
    demodulated_16k: np.ndarray | None  # candidate recovered command; confirm with ASR before calling it speech
    carrier_prominence_db: float = 0.0
    detector_version: str = DETECTOR_VERSION

    @property
    def evaluated(self) -> bool:
        return self.status in ("injection_suspected", "no_injection_detected")

    def summary(self) -> dict[str, object]:
        """JSON-safe view; the recovered audio is referenced by hash, not inlined."""
        import hashlib

        demod_sha = (
            hashlib.sha256(self.demodulated_16k.tobytes()).hexdigest() if self.demodulated_16k is not None else None
        )
        return {
            "status": self.status, "evaluated": self.evaluated, "suspected": self.suspected,
            "carrier_hz": self.carrier_hz, "carrier_prominence_db": self.carrier_prominence_db,
            "ultrasonic_energy_ratio": self.ultrasonic_energy_ratio,
            "envelope_speech_ratio": self.envelope_speech_ratio,
            "demodulated_candidate_sha256": demod_sha, "detector_version": self.detector_version,
            "limitations": "Needs the original >=44.1 kHz capture; validated on synthetic AM signals only.",
        }


def detect_inaudible_injection(
    audio: np.ndarray,
    sr: int,
    carrier_min_hz: float = 20000.0,
    min_energy_ratio: float = 0.005,
    min_speech_ratio: float = 0.3,
    min_carrier_prominence_db: float = 20.0,
) -> InaudibleInjectionReport:
    """Flag speech-band amplitude modulation riding on a narrow ultrasonic carrier; needs sr >= ~44.1 kHz."""
    x = np.asarray(audio, dtype=np.float64).ravel()
    if not isinstance(sr, (int, np.integer)) or sr <= 0 or not np.all(np.isfinite(x)):
        return InaudibleInjectionReport("invalid_input", False, 0.0, None, 0.0, None)
    if sr < 2 * carrier_min_hz + 2000:
        return InaudibleInjectionReport("insufficient_bandwidth", False, 0.0, None, 0.0, None)
    x = x - x.mean() if len(x) else x
    total = float(np.sum(x**2))
    if total <= 0.0 or len(x) < sr // 4:
        return InaudibleInjectionReport("insufficient_audio", False, 0.0, None, 0.0, None)

    ultra = signal.sosfiltfilt(signal.butter(8, carrier_min_hz, "highpass", fs=sr, output="sos"), x)
    ratio = float(np.sum(ultra**2) / total)
    freqs, pxx = signal.welch(ultra, fs=sr, nperseg=min(4096, len(ultra)))
    carrier = float(freqs[int(np.argmax(pxx))])
    band = pxx[freqs >= carrier_min_hz]
    # A real AM attack has one narrow carrier; broadband ultrasonic noise does not.
    prominence_db = float(10 * np.log10(float(np.max(band)) / max(float(np.median(band)), 1e-30))) if band.size else 0.0

    env = np.abs(signal.hilbert(ultra))
    env = env - env.mean()
    speech = signal.sosfiltfilt(signal.butter(4, [100.0, 4000.0], "bandpass", fs=sr, output="sos"), env)
    env_energy = float(np.sum(env**2))
    speech_ratio = float(np.sum(speech**2) / env_energy) if env_energy > 0 else 0.0

    suspected = (
        ratio >= min_energy_ratio and speech_ratio >= min_speech_ratio and prominence_db >= min_carrier_prominence_db
    )
    demod = None
    if suspected:
        demod = signal.resample_poly(speech, 16000, sr).astype(np.float32)
        demod /= max(float(np.max(np.abs(demod))), 1e-9)
    return InaudibleInjectionReport(
        "injection_suspected" if suspected else "no_injection_detected", suspected, round(ratio, 6),
        round(carrier, 1), round(speech_ratio, 4), demod, round(prominence_db, 1),
    )
