"""Bilingual (EN/TR) Gradio web interface for Google Colab and local runs."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from .config import CensorConfig
from .matcher import ProfanityMatcher
from .pipeline import VideoCensorPipeline


def _build_matcher(custom_words: str, custom_allowlist: str) -> ProfanityMatcher:
    matcher = ProfanityMatcher.from_json()
    for line in (custom_words or "").replace(",", "\n").splitlines():
        word = line.strip()
        if word:
            matcher.add_word(word, category="phrase" if " " in word else "exact")
    for line in (custom_allowlist or "").replace(",", "\n").splitlines():
        word = line.strip()
        if word:
            matcher.add_word(word, category="allowlist")
    return matcher


def _parse_language(label: str) -> str | None:
    if label == "Turkish (tr)":
        return "tr"
    if label == "English (en)":
        return "en"
    return None


def build_demo() -> Any:
    """Create the Gradio Blocks application."""
    import gradio as gr

    def run_video_censor(
        video_path: str | None,
        audio_mode: str,
        blur_mode: str,
        blur_strength: int,
        enable_mouth_blur: bool,
        pad_before_ms: int,
        pad_after_ms: int,
        model_preset: str,
        language_choice: str,
        custom_words: str,
        custom_allowlist: str,
    ):
        if not video_path:
            return None, "Please upload or record a video first / Lütfen önce bir video yükleyin.", []

        cfg = CensorConfig(
            audio_mode=audio_mode,
            blur_mode=blur_mode,
            blur_strength=int(blur_strength),
            enable_mouth_blur=bool(enable_mouth_blur),
            pad_before_ms=int(pad_before_ms),
            pad_after_ms=int(pad_after_ms),
            asr_model=model_preset,
            language=_parse_language(language_choice),
        )
        matcher = _build_matcher(custom_words, custom_allowlist)
        pipeline = VideoCensorPipeline(config=cfg, matcher=matcher)

        out_dir = Path(tempfile.mkdtemp(prefix="auto_censor_"))
        out_file = out_dir / "censored_output.mp4"
        report = pipeline.censor_video_file(video_path, out_file, config=cfg)

        rows = [
            [
                round(m.start, 2),
                round(m.end, 2),
                m.text,
                m.matched_rule,
                m.rule_type,
                m.score,
            ]
            for m in report.matches
        ]
        return str(out_file), report.summary(), rows

    def run_stream_sim(
        video_path: str | None,
        delay_ms: int,
        hop_ms: int,
        audio_mode: str,
        blur_mode: str,
        model_preset: str,
        language_choice: str,
        custom_words: str,
        custom_allowlist: str,
    ):
        if not video_path:
            return None, "Please upload or record a video first / Lütfen önce bir video yükleyin.", []

        cfg = CensorConfig(
            delay_ms=int(delay_ms),
            hop_ms=int(hop_ms),
            audio_mode=audio_mode,
            blur_mode=blur_mode,
            asr_model=model_preset,
            language=_parse_language(language_choice),
        )
        matcher = _build_matcher(custom_words, custom_allowlist)
        pipeline = VideoCensorPipeline(config=cfg, matcher=matcher)

        out_dir = Path(tempfile.mkdtemp(prefix="auto_censor_sim_"))
        out_file = out_dir / "stream_simulated.mp4"
        report = pipeline.simulate_realtime_stream(video_path, out_file, config=cfg)

        rows = [
            [
                ev.word,
                ev.matched_rule,
                ev.word_start_sec,
                ev.detected_at_sec,
                ev.detection_latency_ms,
                ev.inference_ms,
                ev.status,
                ev.headroom_ms,
            ]
            for ev in report.events
        ]
        return str(out_file), report.summary(), rows

    with gr.Blocks(title="Automatic Video Censorship") as demo:
        gr.Markdown(
            "# Automatic Video Censorship / Otomatik Video Sansürleme\n"
            "Bilingual (Turkish + English) profanity detection with click-free audio "
            "censoring and MediaPipe mouth blurring."
        )

        with gr.Tab("Video Censorship / Video Sansürleme"):
            with gr.Row():
                with gr.Column():
                    in_video = gr.Video(label="Input Video / Giriş Videosu")
                    with gr.Row():
                        audio_mode = gr.Dropdown(
                            choices=["beep", "mute", "low_tone"],
                            value="beep",
                            label="Audio Mode / Ses Modu",
                        )
                        blur_mode = gr.Dropdown(
                            choices=["gaussian", "pixelate", "box"],
                            value="gaussian",
                            label="Blur Mode / Bulanıklaştırma",
                        )
                    with gr.Row():
                        enable_blur = gr.Checkbox(value=True, label="Blur Mouth / Ağız Bulanıklaştır")
                        blur_strength = gr.Slider(15, 75, value=35, step=2, label="Blur Strength / Şiddet")
                    with gr.Row():
                        pad_before = gr.Slider(0, 200, value=70, step=10, label="Pad Before (ms)")
                        pad_after = gr.Slider(0, 250, value=80, step=10, label="Pad After (ms)")
                    with gr.Row():
                        model_preset = gr.Dropdown(
                            choices=["large-v3-turbo", "medium", "small", "base"],
                            value="large-v3-turbo",
                            label="Whisper Model",
                        )
                        lang_choice = gr.Dropdown(
                            choices=["Auto (TR+EN)", "Turkish (tr)", "English (en)"],
                            value="Auto (TR+EN)",
                            label="Language / Dil",
                        )
                    custom_words = gr.Textbox(
                        label="Extra Restricted Words (comma or newline) / Ek Yasaklı Kelimeler",
                        placeholder="example, ornek kelime",
                    )
                    custom_allow = gr.Textbox(
                        label="Extra Allowlist Words / Ek İzinli Kelimeler",
                        placeholder="safe word",
                    )
                    run_btn = gr.Button("Censor Video / Videoyu Sansürle", variant="primary")
                with gr.Column():
                    out_video = gr.Video(label="Censored Video / Sansürlü Çıktı")
                    summary_box = gr.Textbox(label="Summary / Özet", interactive=False)
                    events_table = gr.Dataframe(
                        headers=["Start (s)", "End (s)", "Word", "Rule", "Type", "Score"],
                        label="Detected Matches / Tespitler",
                    )

            run_btn.click(
                fn=run_video_censor,
                inputs=[
                    in_video,
                    audio_mode,
                    blur_mode,
                    blur_strength,
                    enable_blur,
                    pad_before,
                    pad_after,
                    model_preset,
                    lang_choice,
                    custom_words,
                    custom_allow,
                ],
                outputs=[out_video, summary_box, events_table],
            )

        with gr.Tab("Real-Time Delay Simulation / Gecikme Simülasyonu"):
            with gr.Row():
                with gr.Column():
                    sim_video = gr.Video(label="Input Video / Giriş Videosu")
                    sim_delay = gr.Slider(800, 3500, value=1500, step=50, label="Broadcast Delay Buffer (ms)")
                    sim_hop = gr.Slider(150, 500, value=250, step=25, label="Analysis Hop (ms)")
                    with gr.Row():
                        sim_audio = gr.Dropdown(
                            choices=["beep", "mute", "low_tone"],
                            value="beep",
                            label="Audio Mode / Ses Modu",
                        )
                        sim_blur = gr.Dropdown(
                            choices=["gaussian", "pixelate", "box"],
                            value="gaussian",
                            label="Blur Mode / Bulanıklaştırma",
                        )
                    with gr.Row():
                        sim_model = gr.Dropdown(
                            choices=["large-v3-turbo", "medium", "small", "base"],
                            value="small",
                            label="Whisper Model",
                        )
                        sim_lang = gr.Dropdown(
                            choices=["Auto (TR+EN)", "Turkish (tr)", "English (en)"],
                            value="Auto (TR+EN)",
                            label="Language / Dil",
                        )
                    sim_words = gr.Textbox(
                        label="Extra Restricted Words / Ek Yasaklı Kelimeler",
                        placeholder="example",
                    )
                    sim_allow = gr.Textbox(
                        label="Extra Allowlist Words / Ek İzinli Kelimeler",
                    )
                    sim_btn = gr.Button("Run Simulation / Simülasyonu Çalıştır", variant="primary")
                with gr.Column():
                    sim_out = gr.Video(label="Simulated Stream Output / Simülasyon Çıktısı")
                    sim_summary = gr.Textbox(label="Latency Summary / Gecikme Özeti", interactive=False)
                    sim_table = gr.Dataframe(
                        headers=[
                            "Word",
                            "Rule",
                            "Start (s)",
                            "Detected (s)",
                            "Latency (ms)",
                            "ASR (ms)",
                            "Status",
                            "Headroom (ms)",
                        ],
                        label="Event Timing / Olay Gecikmeleri",
                    )

            sim_btn.click(
                fn=run_stream_sim,
                inputs=[
                    sim_video,
                    sim_delay,
                    sim_hop,
                    sim_audio,
                    sim_blur,
                    sim_model,
                    sim_lang,
                    sim_words,
                    sim_allow,
                ],
                outputs=[sim_out, sim_summary, sim_table],
            )

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(share=False)
