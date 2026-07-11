use crate::{ModelDescriptor, Result, Transcript};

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

pub trait AsrBackend: Send {
    fn descriptor(&self) -> &ModelDescriptor;

    fn transcribe(
        &mut self,
        audio: &AudioBuffer,
        options: &TranscribeOptions,
    ) -> Result<Transcript>;
}
