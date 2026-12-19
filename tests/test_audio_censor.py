"""Tests for DelayRingBuffer and click-free audio censoring DSP."""

import numpy as np

from auto_censor.audio_censor import DelayRingBuffer, censor_audio_array
from auto_censor.config import CensorConfig


def test_ring_buffer_delay_offset():
    sr = 16000
    ring = DelayRingBuffer(sample_rate=sr, channels=1, delay_ms=500, audio_mode="mute")
    hop = 1600  # 100 ms

    # First 4 hops (400 ms < 500 ms delay) should output silence
    for i in range(4):
        ring.write(np.full(hop, 0.5, dtype=np.float32))
        out = ring.read_output(hop)
        assert np.allclose(out, 0.0)

    # 5th hop fills the 500 ms delay and starts emitting input samples
    ring.write(np.full(hop, 0.5, dtype=np.float32))
    out = ring.read_output(hop)
    assert np.allclose(out, 0.5)


def test_ring_buffer_on_time_partial_late_and_mute():
    sr = 16000
    ring = DelayRingBuffer(sample_rate=sr, channels=1, delay_ms=1000, audio_mode="mute", fade_ms=5)

    # Write 1.2s of audio so read_pos stays at 0 while delay fills
    ring.write(np.full(int(1.2 * sr), 0.4, dtype=np.float32))
    # Advance read_pos by 0.2s (now read_pos == 3200 samples == 0.2s)
    _ = ring.read_output(int(0.2 * sr))
    assert ring.read_pos == int(0.2 * sr)

    rep_on_time = ring.mark_censor_seconds(0.5, 0.8)
    assert rep_on_time.status == "ON_TIME"
    assert rep_on_time.covered_ratio == 1.0
    assert rep_on_time.headroom_ms > 290

    rep_partial = ring.mark_censor_seconds(0.1, 0.3)
    assert rep_partial.status == "PARTIAL"
    assert 0.0 < rep_partial.covered_ratio < 1.0

    rep_late = ring.mark_censor_seconds(0.0, 0.15)
    assert rep_late.status == "LATE"
    assert rep_late.covered_ratio == 0.0

    # Read through the marked ON_TIME interval and confirm interior is muted
    flushed = ring.read_output(int(0.7 * sr), force_flush=True)[:, 0]
    interior = flushed[int(0.38 * sr) : int(0.52 * sr)]
    assert np.max(np.abs(interior)) < 1e-4


def test_beep_frequency_and_click_free_transition():
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    clean = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    cfg = CensorConfig(audio_mode="beep", beep_freq_hz=1000.0, beep_volume=0.25, fade_ms=12)

    censored = censor_audio_array(clean, sr, [(0.6, 1.1)], cfg)
    # Check dominant frequency inside censored interior is 1000 Hz
    segment = censored[int(0.7 * sr) : int(1.0 * sr)]
    spectrum = np.abs(np.fft.rfft(segment))
    freqs = np.fft.rfftfreq(segment.size, d=1.0 / sr)
    peak_freq = freqs[int(np.argmax(spectrum))]
    assert abs(peak_freq - 1000.0) < 10.0

    # Check transition boundary has no sharp click/discontinuity
    boundary = censored[int(0.55 * sr) : int(0.65 * sr)]
    max_step = float(np.max(np.abs(np.diff(boundary))))
    assert max_step < 0.08, f"Unexpected discontinuity step: {max_step}"
