import numpy as np

from voiceforensics.forensics.inaudible import detect_inaudible_injection

SR = 96000


def _command(sr: int, secs: float = 1.5) -> np.ndarray:
    t = np.arange(int(sr * secs)) / sr
    syllables = 0.5 * (1 + np.sign(np.sin(2 * np.pi * 4 * t)))
    voice = sum(np.sin(2 * np.pi * 180 * k * t) / k for k in range(1, 8))
    return syllables * voice / 3


def test_flags_ultrasonic_am_command_and_recovers_it():
    t = np.arange(int(SR * 1.5)) / SR
    m = _command(SR)
    attack = 0.5 * (1 + 0.8 * m) * np.cos(2 * np.pi * 25000 * t)
    rep = detect_inaudible_injection(attack, SR)
    assert rep.suspected and rep.status == "injection_suspected", rep
    assert abs(rep.carrier_hz - 25000) < 200
    ref = _command(16000)
    n = min(len(ref), len(rep.demodulated_16k))
    assert np.corrcoef(ref[:n], rep.demodulated_16k[:n])[0, 1] > 0.8


def test_ordinary_speech_and_low_sample_rates_are_not_flagged():
    clean = _command(SR) + 0.001 * np.random.default_rng(0).standard_normal(int(SR * 1.5))
    assert not detect_inaudible_injection(clean, SR).suspected
    assert detect_inaudible_injection(_command(16000), 16000).status == "insufficient_bandwidth"
