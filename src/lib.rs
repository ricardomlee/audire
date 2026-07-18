//! Model-independent speech recognition contracts.

mod audio;
mod backend;
mod device;
mod evaluation;
mod model;
pub mod qwen3_asr;
mod transcript;
pub mod whisper;

#[cfg(feature = "http-api")]
pub mod server;

pub use audio::{decode_audio_file, decode_wav_bytes};
pub use backend::{AsrBackend, AudioBuffer, InferenceProfile, ProfileStage, TranscribeOptions};
pub use device::DevicePreference;
pub use evaluation::{
    evaluate_manifest, EvaluationMetric, EvaluationMetricSummary, EvaluationReport,
    EvaluationSample, EvaluationSampleResult, LanguageDetectionSummary,
};
pub use model::{available_models, BackendCapabilities, ModelDescriptor, ModelStatus};
pub use transcript::{Segment, Transcript};

use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum AudireError {
    #[error("audio sample rate must be greater than zero")]
    InvalidSampleRate,
    #[error("audio contains no samples")]
    EmptyAudio,
    #[error("backend error: {0}")]
    Backend(String),
    #[error("audio decoding error: {0}")]
    Audio(String),
    #[error("model resource error: {0}")]
    ModelResource(String),
    #[error("unsupported option: {0}")]
    UnsupportedOption(String),
    #[error("evaluation error: {0}")]
    Evaluation(String),
}

pub type Result<T> = std::result::Result<T, AudireError>;
