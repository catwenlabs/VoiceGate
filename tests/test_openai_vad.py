import io
import wave

import numpy as np

from voicegate.providers.openai_compat import compute_rms, pcm16_to_wav_bytes


def test_pcm16_to_wav_bytes_produces_valid_mono_16k_wav():
    samples = np.zeros(1600, dtype=np.int16)
    wav_data = pcm16_to_wav_bytes(samples.tobytes(), sample_rate=16000)

    with wave.open(io.BytesIO(wav_data), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 1600


def test_compute_rms_distinguishes_silence_and_speech():
    silence = np.zeros(1600, dtype=np.int16).tobytes()
    loud = np.full(1600, 10000, dtype=np.int16).tobytes()
    assert compute_rms(silence) == 0.0
    assert compute_rms(loud) > 0.25
