import io

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from voiceforensics.api import create_app
from voiceforensics.forensics.inaudible import detect_inaudible_injection

SR = 96000


def _command(sr: int, secs: float = 1.5) -> np.ndarray:
    t = np.arange(int(sr * secs)) / sr
    syllables = 0.5 * (1 + np.sign(np.sin(2 * np.pi * 4 * t)))
    voice = sum(np.sin(2 * np.pi * 180 * k * t) / k for k in range(1, 8))
    return syllables * voice / 3


def _attack(sr: int = SR) -> np.ndarray:
    t = np.arange(int(sr * 1.5)) / sr
    return 0.5 * (1 + 0.8 * _command(sr)) * np.cos(2 * np.pi * 25000 * t)


def test_flags_ultrasonic_am_command_and_recovers_it():
    rep = detect_inaudible_injection(_attack(), SR)
    assert rep.suspected and rep.status == "injection_suspected", rep
    assert abs(rep.carrier_hz - 25000) < 200 and rep.carrier_prominence_db >= 20
    ref = _command(16000)
    n = min(len(ref), len(rep.demodulated_16k))
    assert np.corrcoef(ref[:n], rep.demodulated_16k[:n])[0, 1] > 0.8


def test_negatives_and_abstentions_are_distinct():
    rng = np.random.default_rng(0)
    clean = _command(SR) + 0.001 * rng.standard_normal(int(SR * 1.5))
    assert detect_inaudible_injection(clean, SR).status == "no_injection_detected"
    # Broadband ultrasonic noise (no narrow carrier) is not an AM injection.
    hiss = np.convolve(rng.standard_normal(SR), [1, -1], mode="same")
    assert not detect_inaudible_injection(hiss, SR).suspected
    assert detect_inaudible_injection(_command(16000), 16000).status == "insufficient_bandwidth"
    assert detect_inaudible_injection(np.zeros(SR), SR).status == "insufficient_audio"
    assert detect_inaudible_injection(_attack()[: SR // 10], SR).status == "insufficient_audio"
    assert detect_inaudible_injection(np.array([0.1, np.nan] * SR), SR).status == "invalid_input"
    assert not detect_inaudible_injection(np.zeros(SR), SR).evaluated


def test_api_screens_the_original_upload_rate():
    buf = io.BytesIO()
    sf.write(buf, _attack().astype("float32"), SR, format="WAV")
    client = TestClient(create_app(api_token="tok"))
    r = client.post("/api/forensics/inaudible", headers={"X-API-Token": "tok"},
                    files={"file": ("a.wav", buf.getvalue(), "audio/wav")})
    body = r.json()
    assert r.status_code == 200 and body["sample_rate"] == SR and body["status"] == "injection_suspected", body


def test_investigation_report_always_states_ultrasonic_coverage():
    from voiceforensics import VoiceInvestigator

    narrow = VoiceInvestigator().investigate(_command(16000).astype("float32"), 16000)
    assert narrow.ultrasonic_injection["evaluated"] is False
    wide = VoiceInvestigator().investigate(
        _command(16000).astype("float32"), 16000, wideband_audio=_attack(), wideband_sr=SR
    )
    assert wide.ultrasonic_injection["status"] == "injection_suspected"
