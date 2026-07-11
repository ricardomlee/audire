use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub text: String,
    pub start_seconds: Option<f64>,
    pub end_seconds: Option<f64>,
    pub confidence: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Transcript {
    pub text: String,
    pub language: Option<String>,
    pub duration_seconds: f64,
    pub processing_seconds: f64,
    pub segments: Vec<Segment>,
}

impl Transcript {
    pub fn real_time_factor(&self) -> Option<f64> {
        (self.duration_seconds > 0.0).then_some(self.processing_seconds / self.duration_seconds)
    }
}
