# Automatic Video Censorship

Automatic Video Censorship detects profanity in Turkish and English speech and censors both the audio track (beep tone or mute with smooth crossfades) and the video track (blurring the active speaker's mouth to reduce lip-reading). It is designed around a short broadcast delay buffer (1200 to 1500 ms) so words can be caught before they leave the stream.

Otomatik Video Sansürleme sistemi, Türkçe ve İngilizce konuşmalardaki yasaklı kelimeleri tespit edip hem ses kanalını (yumuşak geçişli biip veya sessize alma) hem de görüntü kanalını (konuşmacının ağzını bulanıklaştırma) otomatik olarak sansürler. Kelimelerin yayına çıkmadan yakalanması için 1200–1500 ms aralığında ayarlanabilir kısa bir yayın gecikme tamponu kullanır.

## Proposal / Proje Önerisi

- Markdown: [PROPOSAL.md](PROPOSAL.md)
- PDF (English + Turkish): [docs/Project_Proposal.pdf](docs/Project_Proposal.pdf)

## Run in Google Colab / Google Colab'de Çalıştır

Select a GPU runtime (`Runtime -> Change runtime type -> T4 GPU`) before running the cells.

| Notebook | Description (EN) | Açıklama (TR) | Link |
| --- | --- | --- | --- |
| `01_setup_and_latency_benchmark.ipynb` | GPU setup, Turkish/English matcher tests, and `faster-whisper` latency benchmark | GPU kurulumu, Türkçe/İngilizce eşleştirici testleri ve `faster-whisper` gecikme ölçümü | [Open in Colab](https://colab.research.google.com/github/sytali0/automatic-video-censorship/blob/main/notebooks/01_setup_and_latency_benchmark.ipynb) |
| `02_automatic_video_censorship_demo.ipynb` | End-to-end video censorship demo (audio beep/mute + mouth blur) with upload or built-in sample | Yüklenen veya örnek video üzerinde uçtan uca ses ve ağız bulanıklaştırma demosu | [Open in Colab](https://colab.research.google.com/github/sytali0/automatic-video-censorship/blob/main/notebooks/02_automatic_video_censorship_demo.ipynb) |
| `03_realtime_stream_and_gradio_app.ipynb` | Broadcast delay-buffer simulation and interactive Gradio web interface | Canlı yayın gecikme tamponu simülasyonu ve etkileşimli Gradio arayüzü | [Open in Colab](https://colab.research.google.com/github/sytali0/automatic-video-censorship/blob/main/notebooks/03_realtime_stream_and_gradio_app.ipynb) |

## Repository Structure / Depo Yapısı

```text
automatic-video-censorship/
  PROPOSAL.md                 Bilingual project proposal (EN + TR)
  docs/Project_Proposal.pdf   Formatted A4 PDF proposal
  config/wordlist.json        Turkish/English exact, stem, phrase, and allowlist rules
  src/auto_censor/
    config.py                 CensorConfig dataclass and presets
    cuda_env.py               Windows CUDA DLL helper (no-op on Linux/Colab)
    matcher.py                Turkish-aware multi-layer profanity matcher
    audio_censor.py           DelayRingBuffer and click-free beep/mute DSP
    asr.py                    faster-whisper CUDA wrapper and energy VAD gate
    mouth_blur.py             MediaPipe Tasks FaceLandmarker mouth blurrer
    pipeline.py               Offline video censorship and rolling-window stream simulator
    gradio_app.py             Bilingual Gradio web interface
  notebooks/                  Google Colab notebooks (01, 02, 03)
  scripts/                    PDF builder script
  tests/                      Automated unit and integration tests
```

## Quick Start (Google Colab)

```bash
git clone https://github.com/sytali0/automatic-video-censorship.git
cd automatic-video-censorship
pip install -q -r requirements.txt
```

```python
from src.auto_censor import CensorConfig, VideoCensorPipeline

config = CensorConfig(
    audio_mode="beep",
    blur_mode="gaussian",
    delay_ms=1500,
    language=None,  # auto TR + EN
)
pipeline = VideoCensorPipeline(config=config)
report = pipeline.censor_video_file("input.mp4", "output_censored.mp4")
print(report.summary())
```

## Quick Start (Local Python 3.12 + CUDA)

Requires `ffmpeg` on `PATH`.

```bash
uv venv --python 3.12
uv pip install -r requirements.txt pytest pypdf
uv run pytest -v
```

To regenerate the proposal PDF from `PROPOSAL.md`:

```bash
uv run python scripts/build_proposal_pdf.py
```

## Design Notes / Tasarım Notları

- **Why a delay buffer?** A word must be spoken before it can be recognized. Using a 1200–1500 ms buffer with speculative first-hit detection (instead of waiting 2–3 seconds for subtitle stabilization) catches words before they play out while keeping live latency low.
- **Why mouth blurring?** Audio censorship alone can still leak short words through lip-reading. The visual module uses the modern MediaPipe Tasks `FaceLandmarker` API (compatible with Python 3.12 and Colab) and prioritizes the active speaker via the `jawOpen` blendshape when multiple faces appear.
- **Turkish normalization:** Dotted and dotless `I` (`İ`/`I`), diacritics, elongated characters, suffixes, and safe allowlist words are handled explicitly to keep false positives low.
