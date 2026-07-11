//! Model-independent speech recognition contracts.

mod audio;
mod backend;
mod device;
mod model;
pub mod qwen3_asr;
mod transcript;
pub mod whisper;

pub use audio::decode_audio_file;
pub use backend::{AsrBackend, AudioBuffer, InferenceProfile, ProfileStage, TranscribeOptions};
pub use device::DevicePreference;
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
}

pub type Result<T> = std::result::Result<T, AudireError>;
