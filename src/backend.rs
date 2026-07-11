use crate::{ModelDescriptor, Result, Transcript};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq)]
pub struct AudioBuffer {
    samples: Vec<f32>,
    sample_rate: u32,
}

impl AudioBuffer {
    pub fn new(samples: Vec<f32>, sample_rate: u32) -> Result<Self> {
        if sample_rate == 0 {
            return Err(crate::AudireError::InvalidSampleRate);
        }
        if samples.is_empty() {
            return Err(crate::AudireError::EmptyAudio);
        }
        Ok(Self {
            samples,
            sample_rate,
        })
    }

    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn duration_seconds(&self) -> f64 {
        self.samples.len() as f64 / self.sample_rate as f64
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TranscribeOptions {
    pub language: Option<String>,
    pub prompt: Option<String>,
    pub timestamps: bool,
}

/// One synchronized stage in a backend-specific inference profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileStage {
    pub name: String,
    pub seconds: f64,
}

/// Model-independent profiling data returned alongside a transcript.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct InferenceProfile {
    pub stages: Vec<ProfileStage>,
    pub generated_tokens: Option<usize>,
}

pub trait AsrBackend: Send {
    fn descriptor(&self) -> &ModelDescriptor;

    fn transcribe(
        &mut self,
        audio: &AudioBuffer,
        options: &TranscribeOptions,
    ) -> Result<Transcript>;

    /// Transcribe while exposing backend stages. Backends can override this to
    /// provide synchronized accelerator timings.
    fn transcribe_profiled(
        &mut self,
        audio: &AudioBuffer,
        options: &TranscribeOptions,
    ) -> Result<(Transcript, InferenceProfile)> {
        let transcript = self.transcribe(audio, options)?;
        let seconds = transcript.processing_seconds;
        Ok((
            transcript,
            InferenceProfile {
                stages: vec![ProfileStage {
                    name: "inference".into(),
                    seconds,
                }],
                generated_tokens: None,
            },
        ))
    }
}
