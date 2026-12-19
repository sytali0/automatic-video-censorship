"""Configuration dataclasses for Automatic Video Censorship."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


DEFAULT_WORDLIST_PATH = Path(__file__).resolve().parents[2] / "config" / "wordlist.json"

ASR_MODEL_PRESETS: dict[str, str] = {
    "large-v3-turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
    "medium": "Systran/faster-whisper-medium",
    "small": "Systran/faster-whisper-small",
    "base": "Systran/faster-whisper-base",
}


@dataclass
class CensorConfig:
    """Runtime settings shared across offline video processing and live simulation."""

    # Broadcast delay / rolling window parameters
    delay_ms: int = 1500
    hop_ms: int = 250
    window_ms: int = 3200

    # Audio censoring envelope and tone
    pad_before_ms: int = 70
    pad_after_ms: int = 80
    fade_ms: int = 12
    audio_mode: str = "beep"  # "beep" | "mute" | "low_tone"
    beep_freq_hz: float = 1000.0
    beep_volume: float = 0.25

    # Visual mouth blurring
    blur_mode: str = "gaussian"  # "gaussian" | "pixelate" | "box"
    blur_strength: int = 35
    mouth_margin_ratio: float = 0.45
    blur_all_faces: bool = False
    hold_frames: int = 5
    enable_mouth_blur: bool = True

    # Speech recognition
    asr_model: str = "deepdml/faster-whisper-large-v3-turbo-ct2"
    language: str | None = None  # None = auto TR+EN, or "tr", "en"
    compute_type: str = "auto"  # "auto" | "int8_float16" | "float16" | "int8"
    beam_size: int = 1
    vad_rms_threshold: float = 0.008

    # Matcher
    wordlist_path: str | None = None
    fuzzy_threshold: float = 86.0
    fuzzy_min_length: int = 5

    def resolved_model_id(self) -> str:
        return ASR_MODEL_PRESETS.get(self.asr_model, self.asr_model)

    def resolved_wordlist_path(self) -> Path:
        if self.wordlist_path:
            return Path(self.wordlist_path)
        return DEFAULT_WORDLIST_PATH

    def effective_beep_freq_hz(self) -> float:
        if self.audio_mode == "low_tone":
            return 440.0
        return float(self.beep_freq_hz)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
