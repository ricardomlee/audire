//! Model-independent speech recognition contracts.

mod backend;
mod model;
mod transcript;

pub use backend::{AsrBackend, AudioBuffer, TranscribeOptions};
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
}

pub type Result<T> = std::result::Result<T, AudireError>;
