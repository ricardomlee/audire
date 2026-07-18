use audire::{
    available_models, decode_audio_file, evaluate_manifest,
    qwen3_asr::{
        Qwen3AsrBackend, Qwen3AsrBackendConfig, Qwen3AsrModelSource,
        DEFAULT_MODEL_ID as DEFAULT_QWEN_MODEL,
    },
    whisper::{WhisperBackend, WhisperBackendConfig, WhisperModelSource},
    AsrBackend, DevicePreference, EvaluationReport, TranscribeOptions,
};
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use std::{collections::BTreeMap, path::PathBuf, time::Instant};

#[cfg(feature = "http-api")]
use audire::server::ServerConfig;

#[derive(Debug, Parser)]
#[command(name = "audire", version, about = "Local speech recognition")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// List supported and planned model backends.
    Models {
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Transcribe a WAV file with a native Candle backend.
    Transcribe {
        /// WAV input; channels and sample rate are normalized automatically.
        input: PathBuf,
        /// Inference backend.
        #[arg(long, value_enum, default_value_t)]
        backend: BackendChoice,
        /// Directory containing the selected backend's model files.
        #[arg(long, conflicts_with = "model_id")]
        model_dir: Option<PathBuf>,
        /// Hugging Face model repository used when --model-dir is omitted.
        #[arg(long)]
        model_id: Option<String>,
        /// Hugging Face branch, tag, or commit.
        #[arg(long, default_value = "main")]
        revision: String,
        /// Execution device. Auto uses an available compiled GPU backend, then CPU.
        #[arg(long, value_enum, default_value_t)]
        device: DevicePreference,
        /// ISO 639 language code; omit to auto-detect with multilingual models.
        #[arg(long)]
        language: Option<String>,
        /// Text carried into Whisper as prior context.
        #[arg(long)]
        prompt: Option<String>,
        /// Include coarse per-chunk timestamps in the result.
        #[arg(long)]
        timestamps: bool,
        /// Emit the complete Transcript as JSON.
        #[arg(long)]
        json: bool,
        /// Maximum autoregressive tokens for Qwen3-ASR.
        #[arg(long, default_value_t = 512)]
        max_new_tokens: usize,
        /// Capture and replay CUDA graphs for repeated audio encoder shapes.
        #[arg(long)]
        cuda_graph: bool,
        /// Maximum generated-token offsets cached as decoder CUDA graphs.
        #[arg(long, default_value_t = 64)]
        cuda_graph_max_tokens: usize,
    },
    /// Evaluate a backend against a labeled JSONL audio manifest.
    Evaluate {
        /// JSONL manifest; relative audio paths resolve from its directory.
        manifest: PathBuf,
        /// Inference backend.
        #[arg(long, value_enum, default_value = "qwen3-asr")]
        backend: BackendChoice,
        /// Directory containing the selected backend's model files.
        #[arg(long, conflicts_with = "model_id")]
        model_dir: Option<PathBuf>,
        /// Hugging Face model repository used when --model-dir is omitted.
        #[arg(long)]
        model_id: Option<String>,
        /// Hugging Face branch, tag, or commit.
        #[arg(long, default_value = "main")]
        revision: String,
        /// Execution device.
        #[arg(long, value_enum, default_value_t)]
        device: DevicePreference,
        /// Maximum autoregressive tokens for Qwen3-ASR.
        #[arg(long, default_value_t = 512)]
        max_new_tokens: usize,
        /// Emit the full report, including every sample, as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Start a model-resident OpenAI-compatible HTTP transcription service.
    #[cfg(feature = "http-api")]
    Serve {
        /// Inference backend loaded before the server becomes ready.
        #[arg(long, value_enum, default_value = "qwen3-asr")]
        backend: BackendChoice,
        /// Directory containing the selected backend's model files.
        #[arg(long, conflicts_with = "model_id")]
        model_dir: Option<PathBuf>,
        /// Hugging Face model repository used when --model-dir is omitted.
        #[arg(long)]
        model_id: Option<String>,
        /// Hugging Face branch, tag, or commit.
        #[arg(long, default_value = "main")]
        revision: String,
        /// Execution device.
        #[arg(long, value_enum, default_value_t)]
        device: DevicePreference,
        /// Maximum autoregressive tokens for Qwen3-ASR.
        #[arg(long, default_value_t = 512)]
        max_new_tokens: usize,
        /// Capture and replay CUDA graphs for repeated request shapes.
        #[arg(long)]
        cuda_graph: bool,
        /// Maximum generated-token offsets cached as decoder CUDA graphs.
        #[arg(long, default_value_t = 64)]
        cuda_graph_max_tokens: usize,
        /// Interface on which the HTTP service listens.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// HTTP service port.
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Maximum seconds a request may wait for the serialized inference worker.
        #[arg(long, default_value_t = 120)]
        queue_timeout_secs: u64,
        /// Maximum complete multipart request body size.
        #[arg(long, default_value_t = 25 * 1024 * 1024)]
        max_upload_bytes: usize,
    },
    /// Benchmark model loading, audio I/O, and synchronized inference stages.
    Benchmark {
        /// WAV input used for every warm-up and measured iteration.
        input: PathBuf,
        /// Inference backend.
        #[arg(long, value_enum, default_value = "qwen3-asr")]
        backend: BackendChoice,
        /// Directory containing the selected backend's model files.
        #[arg(long, conflicts_with = "model_id")]
        model_dir: Option<PathBuf>,
        /// Hugging Face model repository used when --model-dir is omitted.
        #[arg(long)]
        model_id: Option<String>,
        /// Hugging Face branch, tag, or commit.
        #[arg(long, default_value = "main")]
        revision: String,
        /// Execution device.
        #[arg(long, value_enum, default_value_t)]
        device: DevicePreference,
        /// ISO 639 language code; omit to include auto-detection.
        #[arg(long)]
        language: Option<String>,
        /// Optional prior context.
        #[arg(long)]
        prompt: Option<String>,
        /// Maximum autoregressive tokens for Qwen3-ASR.
        #[arg(long, default_value_t = 512)]
        max_new_tokens: usize,
        /// Unmeasured iterations used to warm kernels and allocator caches.
        #[arg(long, default_value_t = 1)]
        warmup: usize,
        /// Number of measured end-to-end iterations.
        #[arg(long, default_value_t = 5)]
        iterations: usize,
        /// Emit the complete benchmark report as JSON.
        #[arg(long)]
        json: bool,
        /// Capture and replay CUDA graphs for repeated audio encoder shapes.
        #[arg(long)]
        cuda_graph: bool,
        /// Maximum generated-token offsets cached as decoder CUDA graphs.
        #[arg(long, default_value_t = 64)]
        cuda_graph_max_tokens: usize,
    },
}

#[derive(Debug, Clone, Copy, Default, ValueEnum)]
enum BackendChoice {
    #[default]
    Whisper,
    #[value(name = "qwen3-asr")]
    Qwen3Asr,
}

#[derive(Debug, Clone, Copy)]
struct CudaGraphOptions {
    enabled: bool,
    max_tokens: usize,
}

#[derive(Debug, Serialize)]
struct BenchmarkReport {
    backend: String,
    input: String,
    audio_seconds: f64,
    warmup_iterations: usize,
    measured_iterations: usize,
    cuda_graph: bool,
    cuda_graph_max_tokens: usize,
    model_load_seconds: f64,
    audio_decode: TimingSummary,
    inference: TimingSummary,
    end_to_end: TimingSummary,
    real_time_factor_mean: f64,
    generated_tokens_mean: Option<f64>,
    stages: BTreeMap<String, TimingSummary>,
    transcript: String,
}

#[derive(Debug, Clone, Serialize)]
struct TimingSummary {
    mean_seconds: f64,
    min_seconds: f64,
    p50_seconds: f64,
    p95_seconds: f64,
    max_seconds: f64,
}

impl TimingSummary {
    fn from_samples(samples: &[f64]) -> Self {
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        let percentile = |fraction: f64| {
            let index = ((sorted.len() - 1) as f64 * fraction).ceil() as usize;
            sorted[index]
        };
        Self {
            mean_seconds: sorted.iter().sum::<f64>() / sorted.len() as f64,
            min_seconds: sorted[0],
            p50_seconds: percentile(0.50),
            p95_seconds: percentile(0.95),
            max_seconds: *sorted.last().expect("benchmark samples are non-empty"),
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Command::Models { json } => {
            if json {
                println!("{}", serde_json::to_string_pretty(available_models())?);
            } else {
                for model in available_models() {
                    println!("{:<18} {:<16} {:?}", model.id, model.family, model.status);
                }
            }
        }
        Command::Transcribe {
            input,
            backend,
            model_dir,
            model_id,
            revision,
            device,
            language,
            prompt,
            timestamps,
            json,
            max_new_tokens,
            cuda_graph,
            cuda_graph_max_tokens,
        } => {
            let mut backend = load_backend(
                backend,
                model_dir,
                model_id,
                revision,
                device,
                max_new_tokens,
                CudaGraphOptions {
                    enabled: cuda_graph,
                    max_tokens: cuda_graph_max_tokens,
                },
            )?;
            let audio = decode_audio_file(input, 16_000)?;
            let transcript = backend.transcribe(
                &audio,
                &TranscribeOptions {
                    language,
                    prompt,
                    timestamps,
                },
            )?;
            if json {
                println!("{}", serde_json::to_string_pretty(&transcript)?);
            } else {
                println!("{}", transcript.text);
            }
        }
        Command::Evaluate {
            manifest,
            backend,
            model_dir,
            model_id,
            revision,
            device,
            max_new_tokens,
            json,
        } => {
            let mut backend = load_backend(
                backend,
                model_dir,
                model_id,
                revision,
                device,
                max_new_tokens,
                CudaGraphOptions {
                    enabled: false,
                    max_tokens: 64,
                },
            )?;
            let report = evaluate_manifest(backend.as_mut(), &manifest)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_evaluation(&report);
            }
        }
        #[cfg(feature = "http-api")]
        Command::Serve {
            backend,
            model_dir,
            model_id,
            revision,
            device,
            max_new_tokens,
            cuda_graph,
            cuda_graph_max_tokens,
            host,
            port,
            queue_timeout_secs,
            max_upload_bytes,
        } => {
            let backend = load_backend(
                backend,
                model_dir,
                model_id,
                revision,
                device,
                max_new_tokens,
                CudaGraphOptions {
                    enabled: cuda_graph,
                    max_tokens: cuda_graph_max_tokens,
                },
            )?;
            audire::server::run(
                backend,
                ServerConfig {
                    host,
                    port,
                    queue_timeout: std::time::Duration::from_secs(queue_timeout_secs),
                    max_upload_bytes,
                },
            )?;
        }
        Command::Benchmark {
            input,
            backend,
            model_dir,
            model_id,
            revision,
            device,
            language,
            prompt,
            max_new_tokens,
            warmup,
            iterations,
            json,
            cuda_graph,
            cuda_graph_max_tokens,
        } => {
            if iterations == 0 {
                return Err("--iterations must be greater than zero".into());
            }
            let model_started = Instant::now();
            let mut loaded = load_backend(
                backend,
                model_dir,
                model_id,
                revision,
                device,
                max_new_tokens,
                CudaGraphOptions {
                    enabled: cuda_graph,
                    max_tokens: cuda_graph_max_tokens,
                },
            )?;
            let model_load_seconds = model_started.elapsed().as_secs_f64();
            let options = TranscribeOptions {
                language,
                prompt,
                timestamps: false,
            };
            for _ in 0..warmup {
                let audio = decode_audio_file(&input, 16_000)?;
                loaded.transcribe(&audio, &options)?;
            }

            let mut decode_samples = Vec::with_capacity(iterations);
            let mut inference_samples = Vec::with_capacity(iterations);
            let mut end_to_end_samples = Vec::with_capacity(iterations);
            let mut token_samples = Vec::new();
            let mut stage_samples: BTreeMap<String, Vec<f64>> = BTreeMap::new();
            let mut last_transcript = None;
            for _ in 0..iterations {
                let end_to_end_started = Instant::now();
                let decode_started = Instant::now();
                let audio = decode_audio_file(&input, 16_000)?;
                decode_samples.push(decode_started.elapsed().as_secs_f64());
                let (transcript, profile) = loaded.transcribe_profiled(&audio, &options)?;
                inference_samples.push(transcript.processing_seconds);
                end_to_end_samples.push(end_to_end_started.elapsed().as_secs_f64());
                if let Some(tokens) = profile.generated_tokens {
                    token_samples.push(tokens as f64);
                }
                for stage in profile.stages {
                    stage_samples
                        .entry(stage.name)
                        .or_default()
                        .push(stage.seconds);
                }
                last_transcript = Some(transcript);
            }
            let transcript = last_transcript.expect("at least one benchmark iteration");
            let stage_summaries = stage_samples
                .into_iter()
                .map(|(name, samples)| (name, TimingSummary::from_samples(&samples)))
                .collect();
            let inference = TimingSummary::from_samples(&inference_samples);
            let report = BenchmarkReport {
                backend: loaded.descriptor().id.into(),
                input: input.display().to_string(),
                audio_seconds: transcript.duration_seconds,
                warmup_iterations: warmup,
                measured_iterations: iterations,
                cuda_graph,
                cuda_graph_max_tokens,
                model_load_seconds,
                audio_decode: TimingSummary::from_samples(&decode_samples),
                real_time_factor_mean: inference.mean_seconds / transcript.duration_seconds,
                inference,
                end_to_end: TimingSummary::from_samples(&end_to_end_samples),
                generated_tokens_mean: (!token_samples.is_empty())
                    .then(|| token_samples.iter().sum::<f64>() / token_samples.len() as f64),
                stages: stage_summaries,
                transcript: transcript.text,
            };
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_benchmark(&report);
            }
        }
    }
    Ok(())
}

fn print_evaluation(report: &EvaluationReport) {
    println!("backend: {}", report.backend);
    println!("samples: {}", report.sample_count);
    println!("audio: {:.3}s", report.audio_seconds);
    println!(
        "inference: {:.3}s (RTF {:.4})",
        report.processing_seconds, report.real_time_factor
    );
    if let Some(language) = &report.language_detection {
        println!(
            "language detection: {:.2}% ({}/{})",
            language.accuracy * 100.0,
            language.correct,
            language.sample_count
        );
    }
    println!("metrics:");
    for (name, metric) in &report.metrics {
        println!(
            "  {name}: {:.2}% micro / {:.2}% macro ({} edits / {} units, {} samples)",
            metric.micro_error_rate * 100.0,
            metric.macro_error_rate * 100.0,
            metric.edits,
            metric.reference_units,
            metric.sample_count
        );
    }
}

fn load_backend(
    backend: BackendChoice,
    model_dir: Option<PathBuf>,
    model_id: Option<String>,
    revision: String,
    device: DevicePreference,
    max_new_tokens: usize,
    cuda_graph: CudaGraphOptions,
) -> Result<Box<dyn AsrBackend>, Box<dyn std::error::Error>> {
    Ok(match backend {
        BackendChoice::Whisper => {
            let source = model_dir.map_or_else(
                || WhisperModelSource::Hub {
                    model_id: model_id.unwrap_or_else(|| "openai/whisper-tiny".into()),
                    revision,
                },
                WhisperModelSource::Local,
            );
            Box::new(WhisperBackend::load(WhisperBackendConfig {
                source,
                device,
            })?)
        }
        BackendChoice::Qwen3Asr => {
            let source = model_dir.map_or_else(
                || Qwen3AsrModelSource::Hub {
                    model_id: model_id.unwrap_or_else(|| DEFAULT_QWEN_MODEL.into()),
                    revision,
                },
                Qwen3AsrModelSource::Local,
            );
            Box::new(Qwen3AsrBackend::load(Qwen3AsrBackendConfig {
                source,
                device,
                max_new_tokens,
                cuda_graph: cuda_graph.enabled,
                cuda_graph_max_tokens: cuda_graph.max_tokens,
            })?)
        }
    })
}

fn print_benchmark(report: &BenchmarkReport) {
    println!("backend: {}", report.backend);
    println!("audio: {:.3}s", report.audio_seconds);
    println!("model load: {:.3}s", report.model_load_seconds);
    println!(
        "cuda graph: {} (max decoder tokens {})",
        report.cuda_graph, report.cuda_graph_max_tokens
    );
    println!(
        "audio decode mean: {:.3} ms",
        report.audio_decode.mean_seconds * 1_000.0
    );
    println!(
        "inference mean/p50/p95: {:.3}/{:.3}/{:.3} ms (RTF {:.4})",
        report.inference.mean_seconds * 1_000.0,
        report.inference.p50_seconds * 1_000.0,
        report.inference.p95_seconds * 1_000.0,
        report.real_time_factor_mean
    );
    println!(
        "end-to-end mean/p50/p95: {:.3}/{:.3}/{:.3} ms",
        report.end_to_end.mean_seconds * 1_000.0,
        report.end_to_end.p50_seconds * 1_000.0,
        report.end_to_end.p95_seconds * 1_000.0
    );
    if let Some(tokens) = report.generated_tokens_mean {
        println!("generated tokens mean: {tokens:.1}");
    }
    println!("stages (synchronized mean):");
    for (name, timing) in &report.stages {
        println!("  {name:<24} {:>9.3} ms", timing.mean_seconds * 1_000.0);
    }
    println!("transcript: {}", report.transcript);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timing_summary_reports_distribution() {
        let summary = TimingSummary::from_samples(&[4.0, 1.0, 3.0, 2.0]);
        assert_eq!(summary.mean_seconds, 2.5);
        assert_eq!(summary.min_seconds, 1.0);
        assert_eq!(summary.p50_seconds, 3.0);
        assert_eq!(summary.p95_seconds, 4.0);
        assert_eq!(summary.max_seconds, 4.0);
    }
}
