"""End-to-end offline video censorship and rolling-window broadcast stream simulator."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from scipy.signal import resample_poly

from .asr import FasterWhisperASR, has_speech_energy
from .audio_censor import DelayRingBuffer, censor_audio_array
from .config import CensorConfig
from .matcher import MatchResult, ProfanityMatcher, WordToken, merge_intervals
from .mouth_blur import MouthBlurrer


@dataclass
class PipelineReport:
    input_path: str
    output_path: str
    duration_sec: float
    total_frames: int
    censored_frames: int
    mouth_detected_frames: int
    matches: list[MatchResult] = field(default_factory=list)
    merged_intervals: list[tuple[float, float]] = field(default_factory=list)
    asr_inference_ms: float = 0.0
    transcript_tokens: list[WordToken] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"Duration: {self.duration_sec:.2f}s | Matches: {len(self.matches)} | "
            f"Intervals: {len(self.merged_intervals)} | "
            f"Censored frames: {self.censored_frames}/{self.total_frames} | "
            f"Mouth tracked: {self.mouth_detected_frames} | "
            f"ASR inference: {self.asr_inference_ms:.1f} ms"
        )


@dataclass
class StreamEvent:
    word: str
    matched_rule: str
    rule_type: str
    word_start_sec: float
    word_end_sec: float
    detected_at_sec: float
    detection_latency_ms: float
    inference_ms: float
    status: str  # "ON_TIME" | "PARTIAL" | "LATE"
    headroom_ms: float


@dataclass
class StreamSimulationReport:
    input_path: str
    output_path: str
    delay_ms: int
    hop_ms: int
    window_ms: int
    duration_sec: float
    windows_processed: int
    windows_skipped_silence: int
    avg_inference_ms: float
    p95_inference_ms: float
    on_time_rate: float
    events: list[StreamEvent] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"Delay: {self.delay_ms} ms | Hop: {self.hop_ms} ms | "
            f"Events: {len(self.events)} | On-time rate: {self.on_time_rate * 100:.1f}% | "
            f"Avg ASR: {self.avg_inference_ms:.1f} ms | P95 ASR: {self.p95_inference_ms:.1f} ms"
        )


def _require_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg executable not found on PATH.")
    return ffmpeg


def extract_audio_wav(video_path: str | Path, wav_path: str | Path, sample_rate: int | None = 16000, mono: bool = True) -> Path:
    ffmpeg = _require_ffmpeg()
    cmd = [ffmpeg, "-y", "-i", str(video_path), "-vn"]
    if mono:
        cmd += ["-ac", "1"]
    if sample_rate is not None:
        cmd += ["-ar", str(sample_rate)]
    cmd += ["-acodec", "pcm_s16le", str(wav_path)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return Path(wav_path)


def read_wav_float32(wav_path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        data = data.reshape(-1, ch)
    return data, sr


def write_wav_float32(wav_path: str | Path, audio: np.ndarray, sample_rate: int) -> Path:
    arr = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    if arr.ndim == 1:
        channels = 1
        pcm = (arr * 32767.0).astype(np.int16)
    else:
        channels = arr.shape[1]
        pcm = (arr * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return Path(wav_path)


def mux_video_audio(video_only: str | Path, audio_wav: str | Path, output_mp4: str | Path) -> Path:
    ffmpeg = _require_ffmpeg()
    out = Path(output_mp4)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_only),
        "-i",
        str(audio_wav),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-shortest",
        str(out),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out


def _to_16k_mono(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    if sample_rate == 16000:
        return mono.astype(np.float32)
    from math import gcd

    g = gcd(16000, sample_rate)
    return resample_poly(mono, 16000 // g, sample_rate // g).astype(np.float32)


def _in_intervals(t: float, intervals: list[tuple[float, float]]) -> bool:
    for s, e in intervals:
        if s <= t <= e:
            return True
    return False


class VideoCensorPipeline:
    """Coordinates ASR, bilingual matching, audio censoring, and mouth blurring."""

    def __init__(
        self,
        config: CensorConfig | None = None,
        matcher: ProfanityMatcher | None = None,
        asr_engine: FasterWhisperASR | None = None,
        mouth_blurrer: MouthBlurrer | None = None,
    ) -> None:
        self.config = config or CensorConfig()
        self.matcher = matcher or ProfanityMatcher.from_json(
            path=self.config.resolved_wordlist_path(),
            fuzzy_threshold=self.config.fuzzy_threshold,
            fuzzy_min_length=self.config.fuzzy_min_length,
        )
        self._asr = asr_engine
        self._blurrer = mouth_blurrer

    def get_asr(self) -> FasterWhisperASR:
        if self._asr is None:
            self._asr = FasterWhisperASR(
                model_id=self.config.resolved_model_id(),
                language=self.config.language,
                compute_type=self.config.compute_type,
            )
        return self._asr

    def get_blurrer(self) -> MouthBlurrer:
        if self._blurrer is None:
            self._blurrer = MouthBlurrer(
                blur_mode=self.config.blur_mode,
                blur_strength=self.config.blur_strength,
                mouth_margin_ratio=self.config.mouth_margin_ratio,
                blur_all_faces=self.config.blur_all_faces,
                hold_frames=self.config.hold_frames,
            )
        return self._blurrer

    def censor_video_file(
        self,
        input_video: str | Path,
        output_video: str | Path,
        config: CensorConfig | None = None,
        preset_tokens: list[WordToken] | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
    ) -> PipelineReport:
        """Offline video censorship: audio beep/mute + mouth blur only on censored spans."""
        cfg = config or self.config
        in_path = Path(input_video)
        out_path = Path(output_video)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            orig_wav = tmp / "orig.wav"
            censored_wav = tmp / "censored.wav"
            temp_video = tmp / "video_only.mp4"

            if progress_callback:
                progress_callback(0.1, "Extracting audio track...")
            extract_audio_wav(in_path, orig_wav, sample_rate=None, mono=False)
            audio, sr = read_wav_float32(orig_wav)
            duration_sec = (audio.shape[0] / sr) if sr > 0 else 0.0

            if preset_tokens is not None:
                tokens = preset_tokens
                asr_ms = 0.0
            else:
                if progress_callback:
                    progress_callback(0.25, "Running speech recognition...")
                audio_16k = _to_16k_mono(audio, sr)
                tokens, asr_ms = self.get_asr().transcribe_audio(
                    audio_16k,
                    offset_sec=0.0,
                    beam_size=cfg.beam_size,
                    vad_filter=True,
                )

            if progress_callback:
                progress_callback(0.5, "Matching restricted words and censoring audio...")
            matches = self.matcher.find_matches(tokens)
            intervals = merge_intervals(
                [(m.start, m.end) for m in matches],
                pad_before=cfg.pad_before_ms / 1000.0,
                pad_after=cfg.pad_after_ms / 1000.0,
                max_duration=duration_sec,
            )

            censored_audio = censor_audio_array(audio, sr, intervals, cfg)
            write_wav_float32(censored_wav, censored_audio, sr)

            if progress_callback:
                progress_callback(0.65, "Processing video frames and mouth blur...")
            cap = cv2.VideoCapture(str(in_path))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(temp_video), fourcc, fps, (width, height))

            blurrer = self.get_blurrer() if (cfg.enable_mouth_blur and intervals) else None
            total_frames = 0
            censored_frames = 0
            mouth_detected = 0

            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t_sec = total_frames / fps
                if blurrer is not None and _in_intervals(t_sec, intervals):
                    censored_frames += 1
                    frame, detected = blurrer.blur_mouth_in_frame(frame)
                    if detected:
                        mouth_detected += 1
                writer.write(frame)
                total_frames += 1

            cap.release()
            writer.release()

            if progress_callback:
                progress_callback(0.9, "Muxing H.264/AAC output...")
            mux_video_audio(temp_video, censored_wav, out_path)

            if progress_callback:
                progress_callback(1.0, "Completed.")

        return PipelineReport(
            input_path=str(in_path),
            output_path=str(out_path),
            duration_sec=round(duration_sec, 3),
            total_frames=total_frames,
            censored_frames=censored_frames,
            mouth_detected_frames=mouth_detected,
            matches=matches,
            merged_intervals=intervals,
            asr_inference_ms=round(asr_ms, 1),
            transcript_tokens=tokens,
        )

    def simulate_realtime_stream(
        self,
        input_video: str | Path,
        output_video: str | Path,
        config: CensorConfig | None = None,
        transcribe_fn: Callable[[np.ndarray, float], tuple[list[WordToken], float]] | None = None,
    ) -> StreamSimulationReport:
        """Simulate a live broadcast rolling-window delay buffer over a video file."""
        cfg = config or self.config
        in_path = Path(input_video)
        out_path = Path(output_video)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            orig_wav = tmp / "orig.wav"
            out_wav = tmp / "stream_out.wav"
            temp_video = tmp / "video_only.mp4"

            extract_audio_wav(in_path, orig_wav, sample_rate=None, mono=True)
            audio, sr = read_wav_float32(orig_wav)
            audio_16k = _to_16k_mono(audio, sr)
            duration_sec = audio.shape[0] / sr

            hop_samples = max(1, int(round(sr * cfg.hop_ms / 1000.0)))
            ring = DelayRingBuffer(
                sample_rate=sr,
                channels=1,
                delay_ms=cfg.delay_ms,
                capacity_sec=max(10.0, (cfg.delay_ms + cfg.window_ms) / 1000.0 + 4.0),
                audio_mode=cfg.audio_mode,
                beep_freq_hz=cfg.effective_beep_freq_hz(),
                beep_volume=cfg.beep_volume,
                fade_ms=cfg.fade_ms,
            )

            infer = transcribe_fn or (
                lambda chunk, offset: self.get_asr().transcribe_audio(
                    chunk, offset_sec=offset, beam_size=cfg.beam_size, vad_filter=False
                )
            )

            events: list[StreamEvent] = []
            seen_spans: list[tuple[float, float, str]] = []
            video_intervals: list[tuple[float, float]] = []
            inference_times: list[float] = []
            windows_processed = 0
            windows_skipped = 0
            out_chunks: list[np.ndarray] = []

            pos = 0
            while pos < audio.shape[0]:
                end_pos = min(audio.shape[0], pos + hop_samples)
                chunk = audio[pos:end_pos]
                ring.write(chunk)
                now_sec = end_pos / sr

                win_start_16k = max(0, int(round((now_sec - cfg.window_ms / 1000.0) * 16000)))
                win_end_16k = min(audio_16k.shape[0], int(round(now_sec * 16000)))
                win_16k = audio_16k[win_start_16k:win_end_16k]
                win_offset = win_start_16k / 16000.0

                if has_speech_energy(win_16k, rms_threshold=cfg.vad_rms_threshold):
                    tokens, inf_ms = infer(win_16k, win_offset)
                    windows_processed += 1
                    inference_times.append(inf_ms)
                    matches = self.matcher.find_matches(tokens)
                    for m in matches:
                        # Deduplicate matches already caught in an overlapping rolling window
                        is_dup = False
                        for ps, pe, prule in seen_spans:
                            if prule == m.matched_rule and not (m.end < ps - 0.15 or m.start > pe + 0.15):
                                is_dup = True
                                break
                        if is_dup:
                            continue
                        seen_spans.append((m.start, m.end, m.matched_rule))

                        c_start = max(0.0, m.start - cfg.pad_before_ms / 1000.0)
                        c_end = min(duration_sec, m.end + cfg.pad_after_ms / 1000.0)
                        # Account for inference time shifting the playout pointer
                        inf_samples = int(round(sr * inf_ms / 1000.0))
                        saved_read = ring.read_pos
                        if inf_samples > 0:
                            ring.read_pos = min(ring.write_pos, saved_read + inf_samples)
                        report = ring.mark_censor_seconds(c_start, c_end)
                        ring.read_pos = saved_read

                        # Also mark with real pointer so output WAV matches the decision
                        if report.status != "LATE":
                            ring.mark_censor_seconds(c_start, c_end)
                            video_intervals.append((c_start, c_end))

                        det_sec = now_sec + (inf_ms / 1000.0)
                        events.append(
                            StreamEvent(
                                word=m.text,
                                matched_rule=m.matched_rule,
                                rule_type=m.rule_type,
                                word_start_sec=round(m.start, 3),
                                word_end_sec=round(m.end, 3),
                                detected_at_sec=round(det_sec, 3),
                                detection_latency_ms=round((det_sec - m.start) * 1000.0, 1),
                                inference_ms=round(inf_ms, 1),
                                status=report.status,
                                headroom_ms=report.headroom_ms,
                            )
                        )
                else:
                    windows_skipped += 1

                out_chunks.append(ring.read_output(chunk.shape[0]))
                pos = end_pos

            # Flush remaining delayed audio
            while ring.buffered_samples > 0:
                out_chunks.append(ring.read_output(min(hop_samples, ring.buffered_samples), force_flush=True))

            full_out = np.concatenate(out_chunks, axis=0) if out_chunks else np.zeros((0, 1), dtype=np.float32)
            # Align output timeline back by initial delay silence so A/V matches input
            if ring.delay_samples < full_out.shape[0]:
                full_out = full_out[ring.delay_samples :]
            write_wav_float32(out_wav, full_out, sr)

            merged_vid = merge_intervals(video_intervals, pad_before=0.0, pad_after=0.0)
            cap = cv2.VideoCapture(str(in_path))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = cv2.VideoWriter(str(temp_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            blurrer = self.get_blurrer() if (cfg.enable_mouth_blur and merged_vid) else None

            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if blurrer is not None and _in_intervals(idx / fps, merged_vid):
                    frame, _ = blurrer.blur_mouth_in_frame(frame)
                writer.write(frame)
                idx += 1
            cap.release()
            writer.release()

            mux_video_audio(temp_video, out_wav, out_path)

        avg_inf = float(np.mean(inference_times)) if inference_times else 0.0
        p95_inf = float(np.percentile(inference_times, 95)) if inference_times else 0.0
        on_time_count = sum(1 for ev in events if ev.status == "ON_TIME")
        on_time_rate = (on_time_count / len(events)) if events else 1.0

        return StreamSimulationReport(
            input_path=str(in_path),
            output_path=str(out_path),
            delay_ms=cfg.delay_ms,
            hop_ms=cfg.hop_ms,
            window_ms=cfg.window_ms,
            duration_sec=round(duration_sec, 3),
            windows_processed=windows_processed,
            windows_skipped_silence=windows_skipped,
            avg_inference_ms=round(avg_inf, 1),
            p95_inference_ms=round(p95_inf, 1),
            on_time_rate=round(on_time_rate, 3),
            events=events,
        )
