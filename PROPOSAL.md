# Automatic Video Censorship / Otomatik Video Sansürleme Sistemi

**Project Proposal / Proje Önerisi**

- **Repository / Depo:** https://github.com/sytali0/automatic-video-censorship
- **Author / Yazar:** sytali0
- **Languages Supported / Desteklenen Diller:** Turkish (TR) and English (EN) / Türkçe ve İngilizce
- **Target Platform / Hedef Platform:** Google Colab (T4 / L4 GPU) and local CUDA GPUs (Python 3.12)
- **Date / Tarih:** December 2026 / Aralık 2026

---

## Part I: English

### 1. Abstract

Live streams, podcasts, interviews, and short-form videos frequently suffer from unplanned profanity or restricted words spoken on camera. When content is censored manually after recording, editors spend substantial time scrubbing through audio tracks and tracking lip movements frame by frame. On live broadcasts, manual reaction buttons ("dump" switches) are too slow and often miss the first syllable of a word.

This project presents **Automatic Video Censorship**, an open-source pipeline designed to detect profanity in Turkish and English speech and censor both the **audio track** (beep tone or mute with smooth crossfade transitions) and the **video track** (blurring the active speaker's mouth to prevent lip-reading). The system is built around a short broadcast delay buffer (1200 to 1500 ms) combined with speculative rolling-window speech recognition using `faster-whisper`, a Turkish-aware multi-layer lexical matcher, and `MediaPipe FaceLandmarker` for mouth region segmentation. All experiments, benchmarks, and interactive demos are packaged to run directly on Google Colab GPUs while remaining compatible with local CUDA setups.

### 2. Problem Statement and Motivation

Automated moderation tools usually focus on text chat or post-hoc video review. That leaves two practical gaps for live creators and broadcasters:

1. **Latency vs. Accuracy in Live Audio:** A word cannot be censored before it has been pronounced and recognized. Standard subtitle streaming pipelines wait for multiple agreeing hypotheses (commonly 2 to 3 seconds) to avoid flickering text. For censorship, flickering does not matter—only catching the word before it exits the broadcast buffer does. Keeping that buffer as short as possible (around 1.2 to 1.5 seconds) requires fast GPU inference and an immediate first-hit trigger policy.
2. **Lip-Reading Leakage:** Simply muting or beeping a word leaves the speaker's mouth visible. In interviews, TV broadcasts, and close-up streams, viewers can often read short profanities from lip shapes. Synchronizing the audio censor interval with targeted mouth blurring closes this gap without obscuring the rest of the speaker's face or expressions.
3. **Turkish Morphology and Case Rules:** Turkish is agglutinative—a single root can appear with dozens of suffixes. In addition, standard lowercasing rules in many programming libraries break dotted and dotless `I` (`İ -> i\u0307`, `I -> i`), causing missed matches or unexpected regex behavior. Naive substring filters also trigger frequent false positives on ordinary words.

### 3. Objectives and Scope

The goals of this project are:

- Detect profanity in **Turkish and English** speech with word-level timestamps using local/Colab GPU inference (no paid external APIs required).
- Keep the live **broadcast delay buffer as low as practical** (target: 1200–1500 ms configurable range between 800 ms and 3500 ms) while capturing words before they reach the output stream.
- Apply **click-free audio censorship** using either a continuous-phase 1000 Hz beep, low-tone beep, or silence (mute) with 12 ms crossfade envelopes and configurable pre/post safety padding.
- Apply **mouth-region blurring** (Gaussian, pixelate, or box blur) only during censored intervals, prioritizing the active speaker via jaw-opening blendshapes when multiple faces are present.
- Deliver the entire workflow through **reproducible Google Colab notebooks** covering setup/latency benchmarking, offline video censorship, real-time delay-buffer simulation, and an interactive Gradio web interface.

Out of scope for the initial release: RTMP server hosting, semantic hate-speech classification requiring large language models, and multi-channel studio hardware routing drivers inside Colab (though the audio ring buffer module is already decoupled so it can be attached to local virtual cables such as VB-Cable and OBS Studio).

### 4. System Architecture

The pipeline uses a synchronized **Broadcast Delay Buffer** architecture inspired by television and radio profanity delays. Incoming audio stays at its original sample rate (e.g., 48 kHz) on the main path while a resampled 16 kHz mono copy feeds the speech recognition worker. Video frames sit in a matching time-indexed delay queue.

```text
  Microphone / Video Input (48 kHz Audio + Video Frames)
         |
         +------------------------------+------------------------------+
         |                              |                              |
         v                              v                              v
  [Audio Delay Ring Buffer]     [16 kHz Mono Fork]            [Video Frame Queue]
    (e.g., 1500 ms buffer)              |                      (Matched 1500 ms)
         |                              v                              |
         |                      [Energy VAD Gate]                      |
         |                     (Skip silence; 0% GPU)                  |
         |                              |                              |
         |                              v                              |
         |                  [Rolling-Window ASR]                       |
         |               faster-whisper (CUDA, 250 ms hop)             |
         |                  Word-level [start, end] ms                 |
         |                              |                              |
         |                              v                              |
         |             [TR/EN Multi-Layer Matcher]                     |
         |           (Allowlist + Phrases + Exact +                    |
         |            Stems + Fuzzy Ratio >= 86%)                      |
         |                              |                              |
         |<--- Mark [start-70ms, end+80ms] --->|---------------------->|
         v                                                             v
  [12 ms Crossfade DSP]                                 [MediaPipe FaceLandmarker]
  (1000 Hz Beep / Mute)                                 (Lip contour + jawOpen,
         |                                               feathered blur mask)
         +------------------------------+------------------------------+
                                        |
                                        v
                          [Muxed Output / Live Stream]
                        (H.264 / AAC MP4 or Gradio UI)
```

### 5. Delay Budget and Real-Time Constraints

Minimum end-to-end censorship delay is bounded by physics (pronunciation time) and compute (ASR inference time). Table 1 outlines the expected budget per rolling window on a modern GPU such as Google Colab T4 or a laptop RTX 4060.

| Pipeline Stage | Typical Time | Notes |
| --- | --- | --- |
| Word pronunciation duration | 300 - 500 ms | Time from first phoneme until the word is recognizable |
| Analysis stride (hop size) | 250 ms | Rolling 3.2 s window evaluated four times per second |
| GPU ASR inference (`beam_size=1`) | 80 - 180 ms | `large-v3-turbo` (`int8_float16` / `float16`); lower on `small` |
| Normalization and rule matching | < 2 ms | Dictionary, prefix stem, phrase span, and `rapidfuzz` |
| Ring buffer flag marking | < 1 ms | Vectorized NumPy slice update |
| **Total Detection Delay** | **~650 - 930 ms** | **Fits inside a 1200 - 1500 ms delay buffer** |

If inference runs slower than the hop interval on constrained hardware, the system can switch from `large-v3-turbo` to `medium` or `small`, trading a small accuracy margin for lower latency and VRAM consumption. In broadcast simulation mode, every detected event reports whether it was caught `ON_TIME` (full word censored before playback), `PARTIAL` (buffer pointer overlapped start of word), or `LATE` (buffer delay was too short).

### 6. Technical Methodology

#### 6.1 Speech Recognition (`faster-whisper`)
We use `faster-whisper` built on CTranslate2 with greedy decoding (`beam_size=1`), `word_timestamps=True`, and `condition_on_previous_text=False`. Disabling previous-text conditioning reduces hallucination loops in rolling windows. On Colab GPUs and local CUDA devices, `int8_float16` or `float16` quantization keeps memory usage around 1.5 to 2.5 GB for `large-v3-turbo`. A short silent warm-up pass runs at startup to avoid cold-start spikes on the first spoken word. Unlike captioning systems that use LocalAgreement-2 to stabilize screen text, this pipeline applies **speculative first-hit censoring**: as soon as a restricted word appears in any rolling hypothesis, its time span is immediately flagged.

#### 6.2 Bilingual Turkish/English Matching
`ProfanityMatcher` processes tokens through a structured normalization and five-step matching pipeline:

1. **Turkish-aware normalization:** Explicit conversion of `İ -> i` and `I -> ı` prior to lowercasing, punctuation stripping, diacritic folding (`ç->c, ğ->g, ı->i, ö->o, ş->s, ü->u`), and collapsing three or more repeated characters (`siiiiktir -> siktir`) while preserving normal double letters.
2. **Multi-word phrase matching:** Sliding spans detect compound expressions and return the full interval from the first word's start timestamp to the last word's end timestamp.
3. **Allowlist filtering:** Common benign words that share roots or substrings with restricted entries (e.g., `ama`, `tamam`, `zaman`, `götürmek`, `paket`, `classic`, `assistant`) are explicitly exempted before stem checks.
4. **Exact and stem matching:** Short terms require exact word-boundary matches, whereas Turkish roots use prefix matching to cover inflected forms.
5. **Bounded fuzzy matching:** Tokens of length five or more are compared against longer dictionary entries using `rapidfuzz` ratio (`>= 86%`) to tolerate minor ASR spelling shifts (such as voiced/unvoiced consonant flips).

#### 6.3 Click-Free Audio Signal Processing
Cutting directly to silence or inserting a raw sine wave creates audible clicks caused by waveform discontinuities. Both the real-time `DelayRingBuffer` and the offline batch processor use a continuous-phase sine oscillator (1000 Hz standard beep or 440 Hz low tone) and a 12 ms linear crossfade envelope between clean audio and the censor signal. Each match is expanded by default safety margins (`70 ms` before, `80 ms` after) and overlapping intervals are merged to avoid rapid beep-chatter.

#### 6.4 Active-Speaker Mouth Blurring
Because recent Python 3.12 releases of MediaPipe deprecate `mp.solutions.face_mesh`, visual tracking uses the modern **MediaPipe Tasks `FaceLandmarker` API** (`mediapipe.tasks.python.vision.FaceLandmarker`). For each frame inside a censored interval:

- The landmarker extracts 478 facial points and ARKit-style blendshapes.
- When multiple faces appear in the frame and `blur_all_faces` is disabled, the speaker with the highest `jawOpen` blendshape score is selected (breaking ties by bounding-box area).
- Twenty outer lip landmarks define a polygon expanded by a configurable margin ratio (default `0.45`) and feathered with a Gaussian alpha mask so the censored region blends smoothly without harsh edges.
- Gaussian blur, pixelation, or box blur is applied only inside that mask.
- A short tracking hold (`hold_frames = 5`) maintains the previous mask briefly if detection drops during rapid head turns. An OpenCV Haar cascade lower-face fallback is included in case the MediaPipe task asset cannot be downloaded.

### 7. Evaluation Plan and Metrics

System performance will be evaluated across four quantitative dimensions:

| Metric | Measurement Method | Target |
| --- | --- | --- |
| Profanity Recall / Precision | Annotated TR + EN test clips with known word timestamps | Recall >= 90%, Precision >= 85% |
| False Positive Rate (FPR) | Clean Turkish and English conversational speech | < 2% of spoken words |
| Detection Latency & On-Time Rate | Rolling-window simulation at `hop=250 ms`, `delay=1500 ms` | >= 90% `ON_TIME` capture |
| Mouth Blur Coverage | Ratio of censored frames where active speaker's mouth is masked | >= 95% on frontal/semi-frontal faces |

Automated unit tests will also verify Turkish casing/normalization edge cases, allowlist protection, ring buffer delay accuracy, click-free waveform continuity, blur mask localization, and notebook/PDF integrity.

### 8. Project Timeline

| Week | Deliverable |
| --- | --- |
| Week 1 | Proposal, repository setup, bilingual documentation, and dependency verification |
| Week 2 | Turkish/English multi-layer matcher and unit tests for morphology and allowlist edge cases |
| Week 3 | Click-free audio ring buffer, `faster-whisper` CUDA wrapper, and rolling-window simulation |
| Week 4 | `MediaPipe FaceLandmarker` active-speaker mouth blurring and `ffmpeg` video muxing |
| Week 5 | Google Colab notebooks (benchmark, video demo, live stream simulation) and Gradio UI |
| Week 6 | End-to-end latency testing, parameter tuning, documentation review, and final release |

### 9. Limitations and Ethics

- **Physical Delay Floor:** No causal system can censor a word before it is spoken. Pushing the buffer below roughly 900 to 1000 ms increases the risk of partial syllable leakage on long or slurred words.
- **Noisy Audio and Overlap:** Background music, cross-talk, and heavy clipping degrade ASR word timestamps. In crowded scenes without clean microphone isolation, recall drops and wider safety padding is needed.
- **Head Pose and Occlusion:** Extreme side profiles, hands over the mouth, or very low resolution can cause landmark tracking dropouts despite the short hold buffer.
- **Responsible Use:** This tool is intended for broadcast compliance, age-appropriate content moderation, and creator-controlled filtering. Censored output should not be misrepresented as unaltered original recordings, and automated word lists should be reviewed regularly to avoid unintended suppression of legitimate speech or dialect expressions.

### 10. References

1. Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision*. OpenAI Whisper.
2. Klein, G., Hernandez, F., Nguyen, V., & Senellart, J. (2017–2026). *CTranslate2 and faster-whisper: Fast inference engine for Transformer speech models*. SYSTRAN.
3. Kartynnik, Y., Ablavatski, A., Grishchenko, I., & Grundmann, M. (2019). *Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs*. Google Research / MediaPipe Face Landmarker.
4. Macháček, D., Dabre, R., & Bojar, O. (2023). *Turning Whisper into Real-Time Transcription System*. IJCNLP-AACL (baseline context for rolling-window latency trade-offs).
5. RapidFuzz Developers. *RapidFuzz: Rapid fuzzy string matching in Python and C++*.

---

## Bölüm II: Türkçe

### 1. Özet

Canlı yayınlarda, podcast kayıtlarında, röportajlarda ve kısa videolarda planlanmayan küfür veya yasaklı ifadeler sıkça ortaya çıkar. Kayıt sonrasında yapılan elle sansürleme, hem ses kanalının taranması hem de dudak hareketlerinin kare kare gizlenmesi açısından ciddi zaman kaybına yol açar. Canlı yayınlarda ise operatörün elle bastığı sansür butonları insan tepki süresi nedeniyle çoğu zaman kelimenin ilk hecesini kaçırır.

Bu proje, Türkçe ve İngilizce konuşmalardaki yasaklı kelimeleri otomatik olarak tespit edip hem **ses kanalını** (pürüzsüz geçişli biip veya sessize alma) hem de **görüntü kanalını** (dudak okumayı engellemek için konuşmacının ağzını bulanıklaştırma) sansürleyen açık kaynaklı **Otomatik Video Sansürleme Sistemi**ni önermektedir. Sistem, 1200–1500 ms aralığında ayarlanabilir kısa bir yayın gecikme tamponu, `faster-whisper` ile kayan pencereli hızlı konuşma tanıma, Türkçe dil yapısına uygun çok katmanlı kelime eşleştirici ve `MediaPipe FaceLandmarker` tabanlı ağız bölgesi bulanıklaştırma bileşenlerini bir araya getirir. Tüm geliştirme, hız ölçümleri ve etkileşimli arayüz doğrudan Google Colab GPU ortamında çalışacak şekilde paketlenecek, ayrıca yerel CUDA destekli bilgisayarlarla da uyumlu olacaktır.

### 2. Problem Tanımı ve Motivasyon

Mevcut otomatik denetim araçlarının büyük bölümü metin sohbetlerine veya yayın sonrası incelemeye odaklanmaktadır. Canlı içerik üreticileri için üç temel teknik sorun öne çıkar:

1. **Canlı Seste Gecikme ve Doğruluk Dengesi:** Bir kelime söylenmeden önce sansürlenemez. Standart canlı altyazı sistemleri ekranda metin titreşmesini önlemek için ardışık hipotezlerin uyuşmasını (LocalAgreement, genellikle 2–3 saniye) bekler. Sansürleme probleminde ise ekrandaki metin değil, kelimenin yayına çıkmadan yakalanması önemlidir. Bu nedenle tampon süresini minimumda (1.2–1.5 saniye) tutmak için hızlı GPU çıkarımı ve ilk tespitte anında sansürleme yaklaşımı gerekir.
2. **Dudak Okuma ile Bilgi Sızıntısı:** Yalnızca sesi kapatmak veya biip eklemek, konuşmacının dudak hareketlerini açıkta bırakır. Özellikle yakın plan röportajlarda ve yayınlarda izleyiciler kısa küfürleri dudak şeklinden kolayca anlayabilir. Ses sansür aralığıyla birebir senkronize edilmiş ağız bulanıklaştırma, yüz ifadesinin tamamını kapatmadan bu sorunu çözer.
3. **Türkçenin Eklemeli Yapısı ve Büyük/Küçük Harf Sorunu:** Türkçe sondan eklemeli bir dildir; tek bir kök onlarca farklı ekle görünebilir. Ayrıca standart programlama kütüphanelerindeki küçük harfe çevirme işlemleri `İ` ve `I` harflerini hatalı dönüştürür (`İ -> i\u0307`, `I -> i`). Öte yandan yalnızca alt-dize (substring) kontrolü yapmak, günlük Türkçe kelimelerde yüksek yanlış pozitif oranına yol açar.

### 3. Hedefler ve Kapsam

Projenin temel hedefleri şunlardır:

- Ücretli bulut API'lerine bağımlı kalmadan, Colab veya yerel GPU üzerinde **Türkçe ve İngilizce** konuşmalardan kelime düzeyinde zaman damgalı yasaklı kelime tespiti yapmak.
- Kelime çıkış tamponundan çıkmadan yakalanacak şekilde **minimum yayın gecikmesi** (800–3500 ms aralığında ayarlanabilir, varsayılan 1200–1500 ms) sunmak.
- Çıtlama ve patlama sesi oluşturmayan **12 ms geçiş zarflı (crossfade)** sürekli fazlı 1000 Hz biip, düşük tonlu biip veya sessize alma (mute) sansürü uygulamak.
- Yalnızca sansürlenen zaman aralıklarında, birden fazla yüz varsa çene açıklığı (`jawOpen`) skoruyla aktif konuşmacıyı önceliklendirerek **ağız bulanıklaştırma** (Gaussian, pikselleştirme veya kutu bulanıklaştırma) gerçekleştirmek.
- Kurulum, gecikme ölçümü, çevrimdışı video sansürleme, canlı gecikme tamponu simülasyonu ve etkileşimli Gradio arayüzünü doğrudan **Google Colab notebook'ları** üzerinden yeniden üretilebilir biçimde sunmak.

İlk sürümün kapsamı dışında bırakılan konular: barındırılan RTMP yayın sunucusu, büyük dil modeli gerektiren anlamsal nefret söylemi sınıflandırması ve Colab ortamında yerel sanal ses kablosu sürücüleri (ancak dairesel ses tamponu modülü bağımsız tasarlandığından yerel ortamda VB-Cable ve OBS Studio ile kolayca entegre edilebilir).

### 4. Sistem Mimarisi

Sistem, televizyon ve radyo yayıncılığında kullanılan gecikmeli sansür (*profanity delay*) mimarisini ses ve görüntü için senkronize biçimde uygular. Ana ses hattı orijinal örnekleme hızında (ör. 48 kHz) korunurken, analiz kolu 16 kHz mono kopyayı yapay zeka motoruna iletir. Video kareleri de aynı gecikme süresine sahip zaman damgalı bir kuyrukta bekletilir.

```text
  Mikrofon / Video Girişi (48 kHz Ses + Video Kareleri)
         |
         +------------------------------+------------------------------+
         |                              |                              |
         v                              v                              v
  [Ses Gecikme Halkası]         [16 kHz Mono Kopya]           [Video Kare Kuyruğu]
   (Örn. 1500 ms tampon)                |                     (Eşzamanlı 1500 ms)
         |                              v                              |
         |                      [Enerji VAD Kapısı]                    |
         |                    (Sessizlikte GPU boşta)                  |
         |                              |                              |
         |                              v                              |
         |                 [Kayan Pencereli ASR Motoru]                |
         |               faster-whisper (CUDA, 250 ms adım)            |
         |                 Kelime [başlangıç, bitiş] ms                |
         |                              |                              |
         |                              v                              |
         |             [TR/EN Çok Katmanlı Eşleştirici]                |
         |           (İzinli Liste + Öbekler + Tam +                   |
         |            Kökler + Bulanık Eşleşme >= %86)                 |
         |                              |                              |
         |<-- [başlangıç-70ms, bitiş+80ms] işaretle ->|--------------->|
         v                                                             v
  [12 ms Crossfade DSP]                                 [MediaPipe FaceLandmarker]
  (1000 Hz Biip / Mute)                                 (Dudak konturu + jawOpen,
         |                                               yumuşak kenarlı maske)
         +------------------------------+------------------------------+
                                        |
                                        v
                        [Birleştirilmiş Çıktı / Yayın]
                       (H.264 / AAC MP4 veya Gradio UI)
```

### 5. Gecikme Bütçesi ve Gerçek Zamanlı Kısıtlar

Uçtan uca sansür gecikmesinin alt sınırını fiziksel telaffuz süresi ve GPU çıkarım süresi belirler. Tablo 1, Google Colab T4 veya RTX 4060 sınıfı bir GPU için beklenen gecikme dağılımını göstermektedir.

| İşlem Aşaması | Tahmini Süre | Açıklama |
| --- | --- | --- |
| Kelime telaffuz süresi | 300 - 500 ms | İlk heceden kelimenin tanınabilir hale gelmesine kadar |
| Analiz adım aralığı (hop) | 250 ms | 3.2 sn kayan pencere saniyede 4 kez işlenir |
| GPU ASR çıkarımı (`beam_size=1`) | 80 - 180 ms | `large-v3-turbo` (`int8_float16` / `float16`); `small` ile daha düşük |
| Normalizasyon ve eşleştirme | < 2 ms | Sözlük, kök öneki, öbek ve `rapidfuzz` kontrolü |
| Tampon bayrak işaretleme | < 1 ms | Vektörel NumPy aralık güncellemesi |
| **Toplam Tespit Gecikmesi** | **~650 - 930 ms** | **1200 - 1500 ms tampon içinde güvenli yakalama** |

Daha sınırlı donanımda çıkarım süresi adım aralığına yaklaşırsa model `large-v3-turbo` yerine `medium` veya `small` olarak seçilebilir. Yayın simülasyon modunda her tespit için kelimenin tam zamanında mı (`ON_TIME`), kısmen mi (`PARTIAL`), yoksa geç mi (`LATE`) yakalandığı raporlanır.

### 6. Teknik Yöntem

#### 6.1 Konuşma Tanıma (`faster-whisper`)
CTranslate2 tabanlı `faster-whisper` motoru `beam_size=1`, `word_timestamps=True` ve `condition_on_previous_text=False` ayarlarıyla çalıştırılır. Önceki metne bağımlılığın kapatılması, kayan pencerelerde tekrar ve halüsinasyon riskini azaltır. GPU üzerinde `int8_float16` / `float16` kullanımı `large-v3-turbo` için yaklaşık 1.5–2.5 GB VRAM gerektirir. İlk kelimede soğuk başlatma gecikmesi yaşanmaması için açılışta kısa bir sessiz ısınma (warm-up) çıkarımı yapılır. Altyazı sistemlerinin aksine **ilk tespitte spekülatif sansürleme** uygulanır: yasaklı kelime herhangi bir hipotezde göründüğü anda ilgili zaman aralığı hemen işaretlenir.

#### 6.2 Türkçe ve İngilizce Çok Katmanlı Eşleştirme
`ProfanityMatcher`, kelimeleri beş adımlı bir filtreden geçirir:

1. **Türkçeye duyarlı normalizasyon:** Küçük harfe çevirmeden önce `İ -> i` ve `I -> ı` dönüşümü açıkça yapılır; noktalama işaretleri temizlenir, Türkçe karakterler sadeleştirilir (`ç->c, ğ->g, ı->i, ö->o, ş->s, ü->u`) ve üç veya daha fazla tekrar eden harfler tekile indirilir (`siiiiktir -> siktir`).
2. **Çok kelimeli öbek kontrolü:** Kayan pencereyle bitişik kelimeler birlikte incelenir ve eşleşen tüm öbeğin başlangıç-bitiş zaman aralığı döndürülür.
3. **İzinli kelime (allowlist) koruması:** Kök benzerliği nedeniyle yanlış pozitif üretebilecek günlük kelimeler (`ama`, `tamam`, `zaman`, `götürmek`, `paket`, `classic`, `assistant` gibi) kök kontrolünden önce elenir.
4. **Tam kelime ve kök eşleştirmesi:** Kısa ifadeler yalnızca tam kelime sınırında eşleşirken, Türkçe eklemeli kelimeler kök önekiyle yakalanır.
5. **Sınırlı bulanık (fuzzy) eşleştirme:** ASR kaynaklı küçük harf kaymalarını yakalamak amacıyla beş karakter ve üzeri kelimelerde `rapidfuzz` benzerlik oranı (`>= %86`) uygulanır.

#### 6.3 Çıtlamasız Ses İşleme (DSP)
Ses sinyalini aniden sıfırlamak veya doğrudan sinüs dalgasına atlamak duyulabilir çıtlama (click) üretir. Hem canlı `DelayRingBuffer` hem de çevrimdışı işleyici, sürekli fazlı osilatör (1000 Hz standart biip veya 440 Hz düşük ton) ile `12 ms` doğrusal crossfade zarfı kullanır. Her eşleşme varsayılan `70 ms` öncesi ve `80 ms` sonrası güvenlik payıyla genişletilir ve çakışan aralıklar birleştirilir.

#### 6.4 Aktif Konuşmacı Ağız Bulanıklaştırma
Güncel Python 3.12 / Colab ortamlarında `mp.solutions.face_mesh` kaldırıldığı için modern **MediaPipe Tasks `FaceLandmarker` API** (`mediapipe.tasks.python.vision.FaceLandmarker`) kullanılır. Sansürlenen karelerde:

- 478 yüz referans noktası ve yüz ifade katsayıları (blendshapes) çıkarılır.
- Birden fazla yüz varsa ve `blur_all_faces` kapalıysa, `jawOpen` (çene açıklığı) değeri en yüksek olan aktif konuşmacı seçilir (eşitlikte en büyük yüz alanı tercih edilir).
- Dış dudak konturunu oluşturan 20 nokta, ayarlanabilir kenar payıyla (`0.45`) genişletilir ve yumuşak kenarlı (Gaussian alpha) maske oluşturulur.
- Gaussian, pikselleştirme veya kutu bulanıklaştırma yalnızca bu maske içinde uygulanır.
- Ani kafa hareketlerinde kısa süreli tespit kaybını yumuşatmak için son maske 5 kare boyunca korunur (`hold_frames = 5`). MediaPipe model dosyasına erişilemezse OpenCV Haar cascade tabanlı alt-yüz yedeği devreye girer.

### 7. Değerlendirme Planı ve Metrikler

Sistem dört temel ölçüt üzerinden test edilecektir:

| Metrik | Ölçüm Yöntemi | Hedef |
| --- | --- | --- |
| Küfür Yakalama (Recall) / Kesinlik (Precision) | Zaman damgaları etiketli TR + EN test klipleri | Recall >= %90, Precision >= %85 |
| Yanlış Pozitif Oranı (FPR) | Temiz Türkçe ve İngilizce günlük konuşma kayıtları | Konuşulan kelimelerin < %2'si |
| Tespit Gecikmesi ve Zamanında Yakalama | `hop=250 ms`, `delay=1500 ms` simülasyonu | >= %90 `ON_TIME` |
| Ağız Bulanıklaştırma Kapsamı | Sansürlenen karelerde aktif ağız bölgesinin örtülme oranı | Ön/yarı-ön açılarda >= %95 |

Buna ek olarak otomatik birim testleriyle Türkçe harf dönüşümleri, izinli kelime koruması, halka tampon gecikme doğruluğu, crossfade sürekliliği, maske yerleşimi, PDF Türkçe karakter bütünlüğü ve Colab notebook JSON geçerliliği doğrulanacaktır.

### 8. Proje Takvimi

| Hafta | Çıktı |
| --- | --- |
| 1. Hafta | Proje önerisi, depo kurulumu, iki dilli dokümantasyon ve bağımlılık doğrulaması |
| 2. Hafta | Türkçe/İngilizce çok katmanlı eşleştirici ve yanlış pozitif birim testleri |
| 3. Hafta | Çıtlamasız ses tamponu, `faster-whisper` CUDA sarmalayıcısı ve akış simülasyonu |
| 4. Hafta | `MediaPipe FaceLandmarker` aktif konuşmacı ağız bulanıklaştırma ve `ffmpeg` birleştirme |
| 5. Hafta | Google Colab notebook'ları (benchmark, video demo, canlı simülasyon) ve Gradio arayüzü |
| 6. Hafta | Uçtan uca gecikme testleri, parametre iyileştirmeleri ve son sürüm doğrulaması |

### 9. Sınırlamalar ve Etik İlkeler

- **Fiziksel Gecikme Sınırı:** Hiçbir nedensel sistem bir kelime söylenmeden önce sansür uygulayamaz. Tampon süresini 900–1000 ms altına indirmek özellikle uzun veya yutulmuş kelimelerde ilk hece sızıntısı riskini artırır.
- **Gürültülü Ortam ve Üst Üste Konuşma:** Yüksek arka plan müziği veya aynı anda birden fazla kişinin konuşması kelime zaman damgalarının doğruluğunu düşürür; bu durumda daha geniş güvenlik payı gerekir.
- **Kafa Açısı ve Kapanma:** Aşırı yan profil, ağzın elle kapatılması veya çok düşük çözünürlük, koruma tamponuna (hold frames) rağmen yüz noktası kaybına yol açabilir.
- **Sorumlu Kullanım:** Araç, yayın kurallarına uyum ve içerik üreticisinin kendi kontrolündeki filtreleme için tasarlanmıştır. Sansürlenmiş çıktılar orijinal değiştirilmemiş kayıt gibi sunulmamalı ve kelime listeleri meşru ifadelerin veya yerel ağız özelliklerinin yanlışlıkla bastırılmaması için düzenli gözden geçirilmelidir.

### 10. Kaynakça

1. Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision*. OpenAI Whisper.
2. Klein, G., Hernandez, F., Nguyen, V., & Senellart, J. (2017–2026). *CTranslate2 and faster-whisper: Fast inference engine for Transformer speech models*. SYSTRAN.
3. Kartynnik, Y., Ablavatski, A., Grishchenko, I., & Grundmann, M. (2019). *Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs*. Google Research / MediaPipe Face Landmarker.
4. Macháček, D., Dabre, R., & Bojar, O. (2023). *Turning Whisper into Real-Time Transcription System*. IJCNLP-AACL.
5. RapidFuzz Developers. *RapidFuzz: Rapid fuzzy string matching in Python and C++*.
