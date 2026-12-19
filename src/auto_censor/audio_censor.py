"""Broadcast delay ring buffer and click-free beep/mute audio censoring DSP."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .config import CensorConfig


@dataclass(frozen=True)
class CensorMarkReport:
    """Outcome of retroactively flagging a detected word in DelayRingBuffer."""

    status: str  # "ON_TIME" | "PARTIAL" | "LATE"
    start_sample: int
    end_sample: int
    covered_ratio: float
    headroom_ms: float


def _build_envelope(flags: np.ndarray, fade_samples: int) -> np.ndarray:
    """Convert binary censor flags (0/1) to a smooth [0, 1] envelope.

    Uses a raised-cosine (Hann half-window) ramp to prevent clicks on transitions.
    """
    env = flags.astype(np.float32)
    if fade_samples <= 1 or env.size == 0:
        return env
    k = max(2, int(fade_samples))
    window = np.hanning(k * 2).astype(np.float32)
    window_sum = float(window.sum())
    if window_sum > 0:
        window /= window_sum
    smoothed = np.convolve(env, window, mode="same")
    # Ensure interior of censored intervals hits full 1.0
    return np.clip(smoothed, 0.0, 1.0)


class DelayRingBuffer:
    """Circular audio delay buffer with retroactive censor flagging and click-free DSP."""

    def __init__(
        self,
        sample_rate: int = 48000,
        channels: int = 1,
        delay_ms: int = 1500,
        capacity_sec: float = 12.0,
        audio_mode: str = "beep",
        beep_freq_hz: float = 1000.0,
        beep_volume: float = 0.25,
        fade_ms: int = 12,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.delay_samples = int(round(self.sample_rate * delay_ms / 1000.0))
        min_capacity = max(self.delay_samples * 3, self.sample_rate * 4)
        self.capacity = max(int(round(self.sample_rate * capacity_sec)), min_capacity)
        self.audio_mode = audio_mode
        self.beep_freq_hz = float(beep_freq_hz)
        self.beep_volume = float(beep_volume)
        self.fade_samples = max(1, int(round(self.sample_rate * fade_ms / 1000.0)))

        self._audio = np.zeros((self.capacity, self.channels), dtype=np.float32)
        self._flags = np.zeros(self.capacity, dtype=np.uint8)
        self.write_pos: int = 0
        self.read_pos: int = 0
        self._phase: float = 0.0
        self._last_env: float = 0.0

    @property
    def buffered_samples(self) -> int:
        return max(0, self.write_pos - self.read_pos)

    @property
    def buffered_ms(self) -> float:
        return (self.buffered_samples / self.sample_rate) * 1000.0

    def _to_2d(self, frames: np.ndarray) -> np.ndarray:
        arr = np.asarray(frames, dtype=np.float32)
        if arr.ndim == 1:
            if self.channels == 1:
                return arr[:, np.newaxis]
            return np.repeat(arr[:, np.newaxis], self.channels, axis=1)
        if arr.shape[1] != self.channels:
            if arr.shape[1] == 1:
                return np.repeat(arr, self.channels, axis=1)
            return arr[:, : self.channels]
        return arr

    def write(self, frames: np.ndarray) -> tuple[int, int]:
        """Append frames into the circular buffer and return (start_sample, end_sample)."""
        data = self._to_2d(frames)
        n = data.shape[0]
        if n == 0:
            return self.write_pos, self.write_pos
        if n > self.capacity:
            data = data[-self.capacity :]
            n = data.shape[0]

        start = self.write_pos
        idx = start % self.capacity
        first = min(n, self.capacity - idx)
        self._audio[idx : idx + first] = data[:first]
        self._flags[idx : idx + first] = 0
        rem = n - first
        if rem > 0:
            self._audio[:rem] = data[first:]
            self._flags[:rem] = 0

        self.write_pos += n
        # If writer laps reader, advance reader to preserve valid data
        if self.write_pos - self.read_pos > self.capacity:
            self.read_pos = self.write_pos - self.capacity
        return start, self.write_pos

    def mark_censor(self, start_sample: int, end_sample: int) -> CensorMarkReport:
        """Retroactively flag samples in [start_sample, end_sample) for censoring."""
        s = int(start_sample)
        e = int(max(s, end_sample))
        total = max(1, e - s)
        headroom_ms = ((s - self.read_pos) / self.sample_rate) * 1000.0

        eff_start = max(s, self.read_pos)
        eff_end = min(e, self.write_pos)

        if eff_end <= eff_start:
            return CensorMarkReport(
                status="LATE",
                start_sample=s,
                end_sample=e,
                covered_ratio=0.0,
                headroom_ms=round(headroom_ms, 1),
            )

        count = eff_end - eff_start
        idx = eff_start % self.capacity
        first = min(count, self.capacity - idx)
        self._flags[idx : idx + first] = 1
        rem = count - first
        if rem > 0:
            self._flags[:rem] = 1

        covered_ratio = min(1.0, count / total)
        if s >= self.read_pos:
            status = "ON_TIME"
        else:
            status = "PARTIAL"

        return CensorMarkReport(
            status=status,
            start_sample=s,
            end_sample=e,
            covered_ratio=round(covered_ratio, 3),
            headroom_ms=round(headroom_ms, 1),
        )

    def mark_censor_seconds(self, start_sec: float, end_sec: float) -> CensorMarkReport:
        return self.mark_censor(
            int(round(start_sec * self.sample_rate)),
            int(round(end_sec * self.sample_rate)),
        )

    def dump_buffered(self) -> CensorMarkReport:
        """Panic helper: flag all currently buffered unplayed audio for censoring."""
        return self.mark_censor(self.read_pos, self.write_pos)

    def _generate_beep(self, n: int) -> np.ndarray:
        if self.audio_mode == "mute" or n == 0:
            return np.zeros((n, self.channels), dtype=np.float32)
        freq = 440.0 if self.audio_mode == "low_tone" else self.beep_freq_hz
        phase_inc = 2.0 * math.pi * freq / self.sample_rate
        phases = self._phase + phase_inc * np.arange(n, dtype=np.float64)
        self._phase = float((self._phase + phase_inc * n) % (2.0 * math.pi))
        tone = (np.sin(phases) * self.beep_volume).astype(np.float32)
        return np.repeat(tone[:, np.newaxis], self.channels, axis=1)

    def read_output(self, num_frames: int, force_flush: bool = False) -> np.ndarray:
        """Read delayed output frames with smooth click-free beep/mute transitions."""
        n = int(num_frames)
        if n <= 0:
            return np.zeros((0, self.channels), dtype=np.float32)

        out = np.zeros((n, self.channels), dtype=np.float32)
        available = self.buffered_samples
        if not force_flush and available < self.delay_samples:
            # Wait until initial broadcast delay fills before playing out
            return out

        max_readable = available if force_flush else max(0, available - self.delay_samples + n)
        to_read = min(n, available, max_readable)
        if to_read <= 0:
            return out

        raw = np.empty((to_read, self.channels), dtype=np.float32)
        flags = np.empty(to_read, dtype=np.uint8)
        idx = self.read_pos % self.capacity
        first = min(to_read, self.capacity - idx)
        raw[:first] = self._audio[idx : idx + first]
        flags[:first] = self._flags[idx : idx + first]
        rem = to_read - first
        if rem > 0:
            raw[first:] = self._audio[:rem]
            flags[first:] = self._flags[:rem]
        self.read_pos += to_read

        # Per-sample smooth slew envelope avoids discontinuities across chunk edges
        env = np.empty(to_read, dtype=np.float32)
        step = 1.0 / float(self.fade_samples)
        cur = self._last_env
        target = flags.astype(np.float32)
        for i in range(to_read):
            t = float(target[i])
            if cur < t:
                cur = min(t, cur + step)
            elif cur > t:
                cur = max(t, cur - step)
            env[i] = cur
        self._last_env = cur

        replacement = self._generate_beep(to_read)
        env_col = env[:, np.newaxis]
        mixed = raw * (1.0 - env_col) + replacement * env_col
        out[:to_read] = np.clip(mixed, -1.0, 1.0)
        return out


def censor_audio_array(
    audio: np.ndarray,
    sample_rate: int,
    intervals: Sequence[tuple[float, float]],
    config: CensorConfig,
) -> np.ndarray:
    """Offline batch censoring using continuous-phase beep/mute and raised-cosine fade."""
    arr = np.asarray(audio, dtype=np.float32)
    squeeze_mono = arr.ndim == 1
    if squeeze_mono:
        arr = arr[:, np.newaxis]

    n_samples, n_channels = arr.shape
    if n_samples == 0 or not intervals:
        return arr[:, 0].copy() if squeeze_mono else arr.copy()

    flags = np.zeros(n_samples, dtype=np.float32)
    for start_sec, end_sec in intervals:
        s = max(0, int(round(start_sec * sample_rate)))
        e = min(n_samples, int(round(end_sec * sample_rate)))
        if e > s:
            flags[s:e] = 1.0

    fade_samples = max(1, int(round(sample_rate * config.fade_ms / 1000.0)))
    env = _build_envelope(flags, fade_samples)

    if config.audio_mode == "mute":
        replacement = np.zeros_like(arr)
    else:
        freq = config.effective_beep_freq_hz()
        phases = (2.0 * math.pi * freq / sample_rate) * np.arange(n_samples, dtype=np.float64)
        tone = (np.sin(phases) * config.beep_volume).astype(np.float32)
        replacement = np.repeat(tone[:, np.newaxis], n_channels, axis=1)

    env_col = env[:, np.newaxis]
    censored = np.clip(arr * (1.0 - env_col) + replacement * env_col, -1.0, 1.0)
    return censored[:, 0] if squeeze_mono else censored
