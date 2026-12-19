"""faster-whisper ASR wrapper with CUDA auto-detection and energy VAD gate."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .config import ASR_MODEL_PRESETS
from .cuda_env import bootstrap_cuda_dlls
from .matcher import WordToken


def has_speech_energy(audio_16k: np.ndarray, rms_threshold: float = 0.008) -> bool:
    """Fast RMS energy gate to skip silence and avoid unnecessary GPU inference."""
    if audio_16k.size == 0:
        return False
    arr = np.asarray(audio_16k, dtype=np.float32)
    rms = float(np.sqrt(np.mean(arr * arr)))
    return rms >= rms_threshold


class FasterWhisperASR:
    """Thin wrapper over CTranslate2 faster-whisper tuned for low-latency streaming."""

    def __init__(
        self,
        model_id: str = "deepdml/faster-whisper-large-v3-turbo-ct2",
        language: str | None = None,
        compute_type: str = "auto",
        device: str = "auto",
        warmup_on_init: bool = True,
    ) -> None:
        bootstrap_cuda_dlls()
        import ctranslate2
        from faster_whisper import WhisperModel

        self.model_id = ASR_MODEL_PRESETS.get(model_id, model_id)
        self.language = language

        if device == "auto":
            has_cuda = False
            try:
                has_cuda = ctranslate2.get_cuda_device_count() > 0
            except Exception:
                has_cuda = False
            self.device = "cuda" if has_cuda else "cpu"
        else:
            self.device = device

        if compute_type == "auto":
            self.compute_type = "int8_float16" if self.device == "cuda" else "int8"
        else:
            self.compute_type = compute_type

        self.model: Any = WhisperModel(
            self.model_id,
            device=self.device,
            compute_type=self.compute_type,
        )

        if warmup_on_init:
            self.warmup()

    def warmup(self) -> float:
        """Run a short silent inference to eliminate first-call CUDA initialization lag."""
        silent = np.zeros(8000, dtype=np.float32)
        t0 = time.perf_counter()
        segments, _ = self.model.transcribe(
            silent,
            language=self.language,
            beam_size=1,
            word_timestamps=True,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        # Consume generator so computation executes
        for _ in segments:
            pass
        return (time.perf_counter() - t0) * 1000.0

    def transcribe_audio(
        self,
        audio_16k: np.ndarray,
        offset_sec: float = 0.0,
        beam_size: int = 1,
        vad_filter: bool = False,
    ) -> tuple[list[WordToken], float]:
        """Transcribe 16 kHz mono float32 audio and return word tokens + inference ms."""
        arr = np.asarray(audio_16k, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if arr.size == 0:
            return [], 0.0

        t0 = time.perf_counter()
        segments, _ = self.model.transcribe(
            arr,
            language=self.language,
            beam_size=beam_size,
            word_timestamps=True,
            vad_filter=vad_filter,
            condition_on_previous_text=False,
        )

        tokens: list[WordToken] = []
        for seg in segments:
            words = getattr(seg, "words", None) or []
            if words:
                for w in words:
                    tokens.append(
                        WordToken(
                            text=w.word,
                            start=float(offset_sec) + float(w.start),
                            end=float(offset_sec) + float(w.end),
                            probability=float(getattr(w, "probability", 1.0)),
                        )
                    )
            elif seg.text.strip():
                # Fallback if model omits word timestamps
                parts = seg.text.strip().split()
                dur = max(0.01, float(seg.end) - float(seg.start))
                step = dur / len(parts)
                for idx, part in enumerate(parts):
                    tokens.append(
                        WordToken(
                            text=part,
                            start=float(offset_sec) + float(seg.start) + idx * step,
                            end=float(offset_sec) + float(seg.start) + (idx + 1) * step,
                            probability=1.0,
                        )
                    )

        inference_ms = (time.perf_counter() - t0) * 1000.0
        return tokens, inference_ms
