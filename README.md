# Audire

Audire is a model-independent, local speech recognition engine written in Rust.
It provides one stable API for transcription models without making the project
an implementation-specific wrapper around Whisper, Qwen, or another model.

## Direction

- Pure Rust inference on CPU, CUDA, and Metal where the backend permits it.
- A small CLI and an OpenAI-compatible HTTP service.
- Offline files, long audio, and streaming through the same result types.
- Reproducible CER/WER, latency, memory, and real-time-factor benchmarks.
- Model selection based on measured quality rather than permanent defaults.

## Planned Backends

| Backend | Role |
| --- | --- |
| Candle Whisper | Portable baseline and regression oracle |
| Qwen3-ASR 0.6B | First high-quality Chinese and multilingual backend |
| SenseVoice Small | Fast non-autoregressive backend candidate |
| MiMo-V2.5-ASR | Chinese, dialect, noise, and multi-speaker research candidate |

The initial repository contains the backend contract and model registry. See
[Model selection](docs/MODEL_SELECTION.md) for the implementation order and
selection criteria.

## Development

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --locked
cargo run -- models
```

Model weights, evaluation datasets, and generated audio are intentionally not
stored in the repository.

