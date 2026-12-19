"""Tests for deliverables (PDF, notebooks, docs) and end-to-end video pipeline."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np
from pypdf import PdfReader

from auto_censor.config import CensorConfig
from auto_censor.matcher import ProfanityMatcher, WordToken
from auto_censor.pipeline import VideoCensorPipeline, write_wav_float32

ROOT = Path(__file__).resolve().parents[1]
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")


def _assert_no_emoji(text: str, label: str) -> None:
    found = EMOJI_RE.findall(text)
    assert not found, f"Found unexpected emoji(s) in {label}: {found}"


def test_markdown_and_notebooks_valid_and_no_emojis():
    for md_name in ("README.md", "PROPOSAL.md"):
        content = (ROOT / md_name).read_text(encoding="utf-8")
        _assert_no_emoji(content, md_name)

    notebooks_dir = ROOT / "notebooks"
    nb_files = sorted(notebooks_dir.glob("*.ipynb"))
    assert len(nb_files) == 3

    for nb_path in nb_files:
        raw = nb_path.read_text(encoding="utf-8")
        _assert_no_emoji(raw, nb_path.name)
        data = json.loads(raw)
        assert data["nbformat"] == 4
        assert len(data["cells"]) >= 3


def test_proposal_pdf_exists_with_turkish_characters_and_no_emojis():
    pdf_path = ROOT / "docs" / "Project_Proposal.pdf"
    assert pdf_path.exists()
    assert pdf_path.stat().st_size > 15_000

    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) >= 4
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)

    _assert_no_emoji(full_text, "docs/Project_Proposal.pdf")
    assert "\ufffd" not in full_text
    assert "Automatic Video Censorship" in full_text
    assert "Otomatik Video Sansürleme" in full_text
    for ch in ("ğ", "ü", "ş", "ı", "İ", "ö", "ç"):
        assert ch in full_text, f"Missing Turkish character '{ch}' in extracted PDF text"


def _make_synthetic_video(path: Path, tmp_dir: Path, duration_sec: float = 3.0) -> Path:
    sr = 16000
    t = np.arange(int(duration_sec * sr), dtype=np.float32) / sr
    tone = 0.2 * np.sin(2.0 * np.pi * 300.0 * t)
    wav_path = tmp_dir / "synth.wav"
    write_wav_float32(wav_path, tone, sr)

    fps = 25
    w, h = 320, 240
    silent_mp4 = tmp_dir / "silent.mp4"
    writer = cv2.VideoWriter(str(silent_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(int(duration_sec * fps)):
        frame = np.full((h, w, 3), (40, 48, 60), dtype=np.uint8)
        cv2.putText(frame, f"F{i}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2)
        writer.write(frame)
    writer.release()

    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(silent_mp4), "-i", str(wav_path),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return path


def test_offline_and_stream_pipeline_end_to_end(tmp_path: Path):
    in_mp4 = _make_synthetic_video(tmp_path / "in.mp4", tmp_path, duration_sec=3.0)
    out_offline = tmp_path / "out_offline.mp4"
    out_stream = tmp_path / "out_stream.mp4"

    matcher = ProfanityMatcher.from_json()
    cfg = CensorConfig(
        delay_ms=1200,
        hop_ms=250,
        window_ms=3000,
        audio_mode="beep",
        enable_mouth_blur=True,
    )
    pipeline = VideoCensorPipeline(config=cfg, matcher=matcher)

    preset_tokens = [
        WordToken("merhaba", 0.1, 0.4),
        WordToken("siktir", 1.1, 1.5),
        WordToken("tamam", 2.0, 2.3),
    ]
    offline_rep = pipeline.censor_video_file(in_mp4, out_offline, config=cfg, preset_tokens=preset_tokens)
    assert out_offline.exists() and out_offline.stat().st_size > 1000
    assert len(offline_rep.matches) == 1
    assert offline_rep.censored_frames > 0

    def mock_transcribe(_chunk: np.ndarray, offset: float):
        # Emit the restricted word once the window reaches 1.5s
        if offset + (len(_chunk) / 16000.0) >= 1.5:
            return preset_tokens, 95.0
        return [preset_tokens[0]], 60.0

    stream_rep = pipeline.simulate_realtime_stream(
        in_mp4, out_stream, config=cfg, transcribe_fn=mock_transcribe
    )
    assert out_stream.exists() and out_stream.stat().st_size > 1000
    assert len(stream_rep.events) == 1
    assert stream_rep.events[0].status == "ON_TIME"
    assert stream_rep.on_time_rate == 1.0
