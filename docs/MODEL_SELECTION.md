# Model Selection

Audire does not define "best ASR" as one permanent model. Backends are compared
on the same local corpus and selected for a workload.

## Selection Criteria

1. Mandarin, English, and Chinese-English code-switch accuracy. A backend that
   cannot handle both priority languages is not eligible as a default.
2. Character error rate on clean, noisy, long-form, and synthesized speech.
3. Warm and cold real-time factor on an RTX 4060 Ti and CPU-only machines.
4. Streaming, timestamps, language identification, and long-audio behavior.
5. Memory use, model license, and feasibility of a native Candle implementation.

## Initial Order

### 1. Candle Whisper

Whisper is the baseline because Candle already provides native model, audio,
and quantized implementations. It gives Audire a working end-to-end path and a
known reference before newer architectures are ported.

The baseline is implemented as an `AsrBackend` adapter using Candle safetensor
weights. It supports local or Hugging Face model resources, CPU/CUDA/Metal
device selection, language selection or detection, prompt context, and
long-audio chunking. WAV decoding and resampling are native Rust. Segment times
currently describe 30-second decode chunks; token-level timestamp refinement
and quantized GGUF loading remain follow-up work.

### 2. Qwen3-ASR 0.6B

Qwen3-ASR is the first quality-focused backend. The official family supports
30 languages, 22 Chinese dialects, offline and streaming inference, and long
audio. The 0.6B model is the practical starting point for a 16 GB GPU.

The implementation will use Candle directly. Existing Rust ports based on
libtorch or MLX are useful architecture references but are not runtime
dependencies.

Qwen3-ASR should implement the existing `AsrBackend` contract and reuse the
shared `AudioBuffer`, `DevicePreference`, `TranscribeOptions`, and `Transcript`
types. Qwen-specific chat templates, feature extraction, and generation state
belong in its adapter rather than the CLI or the core contract.

The first implementation gate covers forced Chinese (`zh`), forced English
(`en`), automatic language detection, and mixed Chinese-English utterances.
These cases must run through the same model and result schema.

The native audio path now implements the official 128-bin dynamic log-Mel
features, independent 100-frame convolution chunks, 8x downsampling, 18
windowed transformer layers, and projection to the decoder's 1024 dimensions.
Its tensor names and shapes are checked against the published 0.6B Safetensors
header without loading PyTorch or Fairseq.

The decoder path implements the published Qwen3 attention stack, audio
placeholder embedding replacement, prompt/context construction, greedy
generation with a KV cache, and native Qwen2 byte-level BPE. The CLI selects it
with `--backend qwen3-asr`; timestamps remain gated on a later native forced
aligner.

### Qwen3-ASR CUDA profiling baseline

`audire benchmark` provides synchronized stage timings through the common
`AsrBackend::transcribe_profiled` contract. On an RTX 4060 Ti 16 GB, a 19.72 s
Chinese sample (one warm-up and five measured iterations) averaged about 0.64 s
of inference, or RTF 0.032. The autoregressive decoder accounted for roughly
0.56–0.59 s, while the audio encoder was about 0.026–0.029 s. Cached FFT,
Hann-window, and sparse non-zero Mel filters reduced CPU feature extraction
from about 0.025 s to 0.003 s. Model residency added approximately 1.7 GB to device memory in
the observed process. These are local regression numbers rather than portable
hardware claims.

Nsight Systems shows that small BF16 GEMV kernels, tensor copies, kernel-launch
volume, and repeated allocations dominate the decoder path. Greedy selection
therefore performs argmax on the accelerator and transfers only the chosen
token ID. The reusable KV cache is allocated per layer for the prompt plus a
bounded 128-token decode reserve; subsequent requests reset its logical length
without releasing the buffers, and generation beyond the reserve grows it in
128-token chunks. This avoids both per-token `Tensor::cat` copies and a
multi-gigabyte allocation at the model's 65,536-token theoretical context size.
The selected GPU token tensor is also reused directly by the next embedding
step instead of being rebuilt from its host ID. On the profiled 63-token sample,
the cache and token changes removed about 3,415 device allocations per request.
The next target beyond graph replay is reducing per-token device work through
fused kernels without changing the model-independent backend contract.

The optional CUDA Graph path now caches the audio encoder by frame shape and
single-token decoder execution by absolute KV offset. It deliberately uses one
eager decoder request followed by one capture request; later fixed-shape
requests replay the graphs. On the same RTX 4060 Ti, the 2.68 s short sample
dropped from roughly 96 ms to 56 ms. After combining the decoder's Q, K, and V
projections into one GEMV per layer, the 19.72 s / 63-token sample dropped from
roughly 611 ms to 397 ms. The latter retained about 2.4 GB of additional
graph state, so decoder capture defaults to 64 token offsets and falls back to
eager execution beyond the configured limit. These graph numbers describe the
steady-state replay path and exclude first-use capture cost.

`AUDIRE_DECODER_BREAKDOWN=1` enables a diagnostic synchronized breakdown. On
the 19.72 s / 63-token sample, attention accounted for roughly 64% of measured
decoder device time, MLP for 28%, and the tied-vocabulary LM head for 8%.
Per-layer synchronization inflates absolute latency, so these values are used
for hotspot ranking rather than steady-state performance claims. Nsight then
showed that GEMV kernels, especially the separate Q/K/V projections, dominated
the aggregate attention time. Combining those weights preserved the attention
formula and transcript while reducing graph nodes and improving replay latency.

The official Chinese and English samples pass end-to-end on CUDA. Qwen3-ASR
remains a candidate rather than the default until the private bilingual and
code-switch evaluation gate is complete. The model family supports streaming,
but Audire's current backend contract remains whole-buffer only, so streaming
is not advertised as an implemented backend capability yet.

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
