# Model Selection

Audire does not define "best ASR" as one permanent model. Backends are compared
on the same local corpus and selected for a workload.

## Selection Criteria

1. Mandarin, Chinese dialect, and Chinese-English code-switch accuracy.
2. Character error rate on clean, noisy, long-form, and synthesized speech.
3. Warm and cold real-time factor on an RTX 4060 Ti and CPU-only machines.
4. Streaming, timestamps, language identification, and long-audio behavior.
5. Memory use, model license, and feasibility of a native Candle implementation.

## Initial Order

### 1. Candle Whisper

Whisper is the baseline because Candle already provides native model, audio,
and quantized implementations. It gives Audire a working end-to-end path and a
known reference before newer architectures are ported.

### 2. Qwen3-ASR 0.6B

Qwen3-ASR is the first quality-focused backend. The official family supports
30 languages, 22 Chinese dialects, offline and streaming inference, and long
audio. The 0.6B model is the practical starting point for a 16 GB GPU.

The implementation will use Candle directly. Existing Rust ports based on
libtorch or MLX are useful architecture references but are not runtime
dependencies.

### 3. SenseVoice Small

SenseVoice is a strong latency candidate because its small model uses a
non-autoregressive architecture. It also exposes language, emotion, and audio
event information that can extend Audire beyond plain transcription.

### 4. MiMo-V2.5-ASR

MiMo is retained as a research candidate for Chinese dialects, code-switching,
noise, songs, and multi-speaker audio. Its architecture and resource cost must
be measured before a native backend is committed.

## Acceptance Gate

A new default backend must beat the current default on the private Chinese test
set without materially regressing real-time factor, memory use, or deployment
complexity. Vendor-reported benchmark results are not sufficient.

