<a id="top"></a>

# Automatic Video Censorship

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Speech](https://img.shields.io/badge/ASR-faster--whisper-00ADD8)
![Vision](https://img.shields.io/badge/Vision-MediaPipe%20Tasks-0F9D58)
![UI](https://img.shields.io/badge/Interface-Gradio-FF7C00)
![Languages](https://img.shields.io/badge/Languages-EN%20%7C%20TR-blue)

> 🇬🇧 **English** | [🇹🇷 Türkçe](#-türkçe)

Automatic Video Censorship is an AI-based system that detects profanity in **Turkish and English** speech and censors both the **audio track** (click-free beep tone or mute with smooth crossfades) and the **video track** (blurring the active speaker's mouth to reduce lip-reading). It is built around a short broadcast delay buffer (**1200–1500 ms**) so prohibited words can be intercepted before leaving the stream.

## Project Proposal

- Markdown: [PROPOSAL.md](PROPOSAL.md)
- PDF (English + Turkish): [docs/Project_Proposal.pdf](docs/Project_Proposal.pdf)

## Run in Google Colab

Select a GPU runtime (`Runtime -> Change runtime type -> T4 GPU`) before running the cells:

| Notebook | Description | Link |
| :--- | :--- | :---: |
| `01_setup_and_latency_benchmark.ipynb` | GPU setup, Turkish/English matcher tests, and `faster-whisper` latency benchmark | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sytali0/automatic-video-censorship/blob/main/notebooks/01_setup_and_latency_benchmark.ipynb) |
| `02_automatic_video_censorship_demo.ipynb` | End-to-end video censorship demo (audio beep/mute + mouth blur) with upload or built-in sample | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sytali0/automatic-video-censorship/blob/main/notebooks/02_automatic_video_censorship_demo.ipynb) |
| `03_realtime_stream_and_gradio_app.ipynb` | Broadcast delay-buffer simulation and interactive Gradio web interface | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sytali0/automatic-video-censorship/blob/main/notebooks/03_realtime_stream_and_gradio_app.ipynb) |

## Repository Structure

```text
automatic-video-censorship/
├── PROPOSAL.md                 # Bilingual project proposal (EN + TR)
├── docs/Project_Proposal.pdf   # Formatted A4 PDF proposal
├── config/wordlist.json        # Turkish/English exact, stem, phrase, and allowlist rules
├── src/auto_censor/
│   ├── config.py               # CensorConfig dataclass and presets
│   ├── cuda_env.py             # Windows CUDA DLL helper (no-op on Linux/Colab)
│   ├── matcher.py              # Turkish-aware multi-layer profanity matcher
│   ├── audio_censor.py         # DelayRingBuffer and click-free beep/mute DSP
│   ├── asr.py                  # faster-whisper CUDA wrapper and energy VAD gate
│   ├── mouth_blur.py           # MediaPipe Tasks FaceLandmarker mouth blurrer
│   ├── pipeline.py             # Offline video censorship and rolling-window stream simulator
│   └── gradio_app.py           # Bilingual Gradio web interface
├── notebooks/                  # Google Colab notebooks (01, 02, 03)
├── scripts/                    # PDF builder script
└── tests/                      # Automated unit and integration tests
```

## Quick Start

### Google Colab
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
    language=None,  # auto-detect TR + EN
)
pipeline = VideoCensorPipeline(config=config)
report = pipeline.censor_video_file("input.mp4", "output_censored.mp4")
print(report.summary())
```

### Local Python 3.12 + CUDA
Requires `ffmpeg` on `PATH`:

```bash
uv venv --python 3.12
uv pip install -r requirements.txt pytest pypdf
uv run pytest -v
```

To regenerate the proposal PDF from `PROPOSAL.md`:
```bash
uv run python scripts/build_proposal_pdf.py
```

## Design Notes

- **Why a delay buffer?** A word must be spoken before ASR can transcribe it. Using a 1200–1500 ms delay ring buffer with speculative first-hit detection (rather than waiting 2–3 seconds for final stabilization) catches words before output while keeping broadcast latency low.
- **Why mouth blurring?** Audio censorship alone can leak short words through lip-reading. The vision module uses the modern **MediaPipe Tasks `FaceLandmarker`** API (compatible with Python 3.12 & Colab) and prioritizes the active speaker via the `jawOpen` blendshape when multiple faces appear.
- **Turkish normalization:** Dotted/dotless `I` (`İ`/`I`), diacritics, elongated characters, morphological stems, phrases, and safe allowlist terms are explicitly handled to minimize false positives.

---

## 🇹🇷 Türkçe

[⬆️ Back to English / İngilizce'ye Dön](#top)

Otomatik Video Sansürleme sistemi, **Türkçe ve İngilizce** konuşmalardaki yasaklı kelimeleri tespit edip hem **ses kanalını** (yumuşak geçişli biip veya sessize alma) hem de **görüntü kanalını** (dudak okumayı zorlaştırmak için aktif konuşmacının ağzını bulanıklaştırma) otomatik olarak sansürler. Kelimelerin yayına çıkmadan yakalanması için **1200–1500 ms** aralığında ayarlanabilir kısa bir yayın gecikme tamponu kullanır.

### Proje Önerisi
- Markdown: [PROPOSAL.md](PROPOSAL.md)
- PDF (İngilizce + Türkçe): [docs/Project_Proposal.pdf](docs/Project_Proposal.pdf)

### Google Colab'de Çalıştır
Hücreleri çalıştırmadan önce GPU çalışma zamanı seçin (`Runtime -> Change runtime type -> T4 GPU`):

| Not Defteri | Açıklama | Bağlantı |
| :--- | :--- | :---: |
| `01_setup_and_latency_benchmark.ipynb` | GPU kurulumu, Türkçe/İngilizce eşleştirici testleri ve `faster-whisper` gecikme ölçümü | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sytali0/automatic-video-censorship/blob/main/notebooks/01_setup_and_latency_benchmark.ipynb) |
| `02_automatic_video_censorship_demo.ipynb` | Yüklenen veya örnek video üzerinde uçtan uca ses ve ağız bulanıklaştırma demosu | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sytali0/automatic-video-censorship/blob/main/notebooks/02_automatic_video_censorship_demo.ipynb) |
| `03_realtime_stream_and_gradio_app.ipynb` | Canlı yayın gecikme tamponu simülasyonu ve etkileşimli Gradio arayüzü | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sytali0/automatic-video-censorship/blob/main/notebooks/03_realtime_stream_and_gradio_app.ipynb) |

### Hızlı Kurulum ve Test

```bash
git clone https://github.com/sytali0/automatic-video-censorship.git
cd automatic-video-censorship
uv venv --python 3.12
uv pip install -r requirements.txt pytest pypdf
uv run pytest -v
```

*(Yerel kullanım için sistem `PATH` ortam değişkeninde `ffmpeg` kurulu olmalıdır. Örnek Python API kullanımı yukarıdaki İngilizce bölümde verilmiştir.)*

### Tasarım Notları
- **Gecikme Tamponu:** Bir kelimenin tanınabilmesi için söylenmesi gerekir. 1200–1500 ms'lik gecikme tamponu ve spekülatif ilk-eşleşme algılaması sayesinde kelimeler yayına çıkmadan yakalanır.
- **Ağız Bulanıklaştırma:** Sadece ses sansürü kısa kelimelerin dudak okuma ile anlaşılmasını engellemez. Görsel modül, Python 3.12 uyumlu **MediaPipe Tasks `FaceLandmarker`** kullanır ve birden fazla yüz olduğunda `jawOpen` blendshape değeriyle aktif konuşmacıyı hedefler.
- **Türkçe Normalizasyon:** `İ`/`I` ayrımı, aksanlar, uzatılmış harfler, kök/kalıp kuralları ve güvenli kelime listesi (allowlist) yanlış pozitifleri azaltmak için özel olarak işlenir.
