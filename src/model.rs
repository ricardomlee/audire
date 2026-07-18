use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelStatus {
    Baseline,
    Candidate,
    InProgress,
    Planned,
    Research,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendCapabilities {
    pub streaming: bool,
    pub timestamps: bool,
    pub language_detection: bool,
    pub long_audio: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelDescriptor {
    pub id: &'static str,
    pub family: &'static str,
    pub status: ModelStatus,
    /// Product-priority language codes covered by this backend.
    pub priority_languages: [&'static str; 2],
    pub capabilities: BackendCapabilities,
}

pub fn available_models() -> &'static [ModelDescriptor] {
    const MODELS: &[ModelDescriptor] = &[
        ModelDescriptor {
            id: "whisper",
            family: "Whisper",
            status: ModelStatus::Baseline,
            priority_languages: ["zh", "en"],
            capabilities: BackendCapabilities {
                streaming: false,
                timestamps: true,
                language_detection: true,
                long_audio: true,
            },
        },
        ModelDescriptor {
            id: "qwen3-asr-0.6b",
            family: "Qwen3-ASR",
            status: ModelStatus::Candidate,
            priority_languages: ["zh", "en"],
            capabilities: BackendCapabilities {
                streaming: false,
                timestamps: false,
                language_detection: true,
                long_audio: true,
            },
        },
        ModelDescriptor {
            id: "sensevoice-small",
            family: "SenseVoice",
            status: ModelStatus::Research,
            priority_languages: ["zh", "en"],
            capabilities: BackendCapabilities {
                streaming: false,
                timestamps: false,
                language_detection: true,
                long_audio: true,
            },
        },
        ModelDescriptor {
            id: "mimo-v2.5-asr",
            family: "MiMo-V2.5-ASR",
            status: ModelStatus::Research,
            priority_languages: ["zh", "en"],
            capabilities: BackendCapabilities {
                streaming: false,
                timestamps: false,
                language_detection: true,
                long_audio: true,
            },
        },
    ];
    MODELS
}
