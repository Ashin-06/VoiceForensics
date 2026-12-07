"""Inaudible (ultrasonic) voice-command injection detection, DolphinAttack style.

The attack amplitude-modulates a spoken command onto a >20 kHz carrier; microphone non-linearity
demodulates it into the speech band, so the assistant hears a command the people in the room do not.
A recording made at >= 48 kHz still holds the carrier, and its envelope carries speech-band content.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal


@dataclass
class InaudibleInjectionReport:
    status: str  # clean | injection_suspected | insufficient_bandwidth
    suspected: bool
    ultrasonic_energy_ratio: float
    carrier_hz: float | None
    envelope_speech_ratio: float
    demodulated_16k: np.ndarray | None  # recovered hidden command, ready for ASR / evidence


def detect_inaudible_injection(
    audio: np.ndarray,
    sr: int,
    carrier_min_hz: float = 20000.0,
    min_energy_ratio: float = 0.005,
    min_speech_ratio: float = 0.3,
) -> InaudibleInjectionReport:
    """Flag speech-band amplitude modulation riding on an ultrasonic carrier; needs sr >= ~44.1 kHz."""
    if sr < 2 * carrier_min_hz + 2000:
        return InaudibleInjectionReport("insufficient_bandwidth", False, 0.0, None, 0.0, None)
    x = np.asarray(audio, dtype=np.float64).ravel()
    x = x - x.mean()
    total = float(np.sum(x**2))
    if total <= 0.0 or len(x) < sr // 4:
        return InaudibleInjectionReport("clean", False, 0.0, None, 0.0, None)

    ultra = signal.sosfiltfilt(signal.butter(8, carrier_min_hz, "highpass", fs=sr, output="sos"), x)
    ratio = float(np.sum(ultra**2) / total)
    freqs, pxx = signal.welch(ultra, fs=sr, nperseg=min(4096, len(ultra)))
    carrier = float(freqs[int(np.argmax(pxx))])

    env = np.abs(signal.hilbert(ultra))
    env = env - env.mean()
    speech = signal.sosfiltfilt(signal.butter(4, [100.0, 4000.0], "bandpass", fs=sr, output="sos"), env)
    env_energy = float(np.sum(env**2))
    speech_ratio = float(np.sum(speech**2) / env_energy) if env_energy > 0 else 0.0

    suspected = ratio >= min_energy_ratio and speech_ratio >= min_speech_ratio
    demod = None
    if suspected:
        demod = signal.resample_poly(speech, 16000, sr).astype(np.float32)
        demod /= max(float(np.max(np.abs(demod))), 1e-9)
    return InaudibleInjectionReport(
        "injection_suspected" if suspected else "clean", suspected, round(ratio, 6),
        round(carrier, 1), round(speech_ratio, 4), demod,
    )
