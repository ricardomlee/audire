//! Native Candle Whisper backend.

use crate::{
    audio::mel_filter_bank, available_models, AsrBackend, AudioBuffer, AudireError,
    DevicePreference, ModelDescriptor, Result, Segment, TranscribeOptions, Transcript,
};
use candle_core::{Device, IndexOp, Tensor};
use candle_nn::{ops::softmax, VarBuilder};
use candle_transformers::models::whisper::{self as model, audio, Config};
use hf_hub::{api::sync::Api, Repo, RepoType};
use std::{path::PathBuf, time::Instant};
use tokenizers::Tokenizer;

const CONFIG_FILE: &str = "config.json";
const TOKENIZER_FILE: &str = "tokenizer.json";
const WEIGHTS_FILE: &str = "model.safetensors";

/// Where the three Hugging Face Whisper artifacts are obtained from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WhisperModelSource {
    /// A directory containing `config.json`, `tokenizer.json`, and `model.safetensors`.
    Local(PathBuf),
    /// A Hugging Face model repository, downloaded into the normal HF cache.
    Hub { model_id: String, revision: String },
}

impl Default for WhisperModelSource {
    fn default() -> Self {
        Self::Hub {
            model_id: "openai/whisper-tiny".into(),
            revision: "main".into(),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WhisperBackendConfig {
    pub source: WhisperModelSource,
    pub device: DevicePreference,
}

struct ModelFiles {
    config: PathBuf,
    tokenizer: PathBuf,
    weights: PathBuf,
}

impl WhisperModelSource {
    fn resolve(&self) -> Result<ModelFiles> {
        match self {
            Self::Local(directory) => {
                let files = ModelFiles {
                    config: directory.join(CONFIG_FILE),
                    tokenizer: directory.join(TOKENIZER_FILE),
                    weights: directory.join(WEIGHTS_FILE),
                };
                for path in [&files.config, &files.tokenizer, &files.weights] {
                    if !path.is_file() {
                        return Err(AudireError::ModelResource(format!(
                            "required model file does not exist: {}",
                            path.display()
                        )));
                    }
                }
                Ok(files)
            }
            Self::Hub { model_id, revision } => {
                let api = Api::new().map_err(resource_error)?;
                let repo = api.repo(Repo::with_revision(
                    model_id.clone(),
                    RepoType::Model,
                    revision.clone(),
                ));
                Ok(ModelFiles {
                    config: repo.get(CONFIG_FILE).map_err(resource_error)?,
                    tokenizer: repo.get(TOKENIZER_FILE).map_err(resource_error)?,
                    weights: repo.get(WEIGHTS_FILE).map_err(resource_error)?,
                })
            }
        }
    }
}

/// The portable Whisper baseline. Candle details stay inside this adapter.
pub struct WhisperBackend {
    model: model::model::Whisper,
    tokenizer: Tokenizer,
    device: Device,
    mel_filters: Vec<f32>,
    multilingual: bool,
}

impl WhisperBackend {
    pub fn load(config: WhisperBackendConfig) -> Result<Self> {
        let files = config.source.resolve()?;
        let device = config.device.resolve()?;
        let model_config: Config =
            serde_json::from_str(&std::fs::read_to_string(&files.config).map_err(resource_error)?)
                .map_err(resource_error)?;
        let tokenizer = Tokenizer::from_file(&files.tokenizer).map_err(resource_error)?;
        let multilingual = tokenizer.token_to_id("<|en|>").is_some();
        if !matches!(model_config.num_mel_bins, 80 | 128) {
            return Err(AudireError::Backend(format!(
                "unsupported Whisper mel-bin count: {}",
                model_config.num_mel_bins
            )));
        }
        let mel_filters = mel_filter_bank(
            model_config.num_mel_bins,
            model::N_FFT,
            model::SAMPLE_RATE as u32,
        );
        let var_builder =
            unsafe { VarBuilder::from_mmaped_safetensors(&[files.weights], model::DTYPE, &device) }
                .map_err(backend_error)?;
        let model =
            model::model::Whisper::load(&var_builder, model_config).map_err(backend_error)?;
        Ok(Self {
            model,
            tokenizer,
            device,
            mel_filters,
            multilingual,
        })
    }

    fn language(&mut self, mel: &Tensor, requested: Option<&str>) -> Result<Option<(u32, String)>> {
        match (self.multilingual, requested) {
            (false, Some(_)) => Err(AudireError::UnsupportedOption(
                "language cannot be selected for an English-only Whisper model".into(),
            )),
            (false, None) => Ok(None),
            (true, Some(language)) => {
                let token = format!("<|{}|>", language.to_ascii_lowercase());
                let id = token_id(&self.tokenizer, &token).map_err(|_| {
                    AudireError::UnsupportedOption(format!(
                        "language {language:?} is not supported by this model"
                    ))
                })?;
                Ok(Some((id, language.to_ascii_lowercase())))
            }
            (true, None) => self.detect_language(mel).map(Some),
        }
    }

    fn detect_language(&mut self, mel: &Tensor) -> Result<(u32, String)> {
        let (_, _, frames) = mel.dims3().map_err(backend_error)?;
        let mel = mel
            .narrow(
                2,
                0,
                usize::min(frames, self.model.config.max_source_positions),
            )
            .map_err(backend_error)?;
        let mut languages = self
            .tokenizer
            .get_vocab(true)
            .into_iter()
            .filter_map(|(token, id)| language_code(&token).map(|code| (id, code.to_owned())))
            .collect::<Vec<_>>();
        languages.sort_unstable_by_key(|(id, _)| *id);
        if languages.is_empty() {
            return Err(AudireError::Backend(
                "multilingual tokenizer contains no language tokens".into(),
            ));
        }

        let features = self
            .model
            .encoder
            .forward(&mel, true)
            .map_err(backend_error)?;
        let sot = token_id(&self.tokenizer, model::SOT_TOKEN)?;
        let tokens = Tensor::new(&[[sot]], &self.device).map_err(backend_error)?;
        let hidden = self
            .model
            .decoder
            .forward(&tokens, &features, true)
            .map_err(backend_error)?;
        let logits = self
            .model
            .decoder
            .final_linear(&hidden.i(..1).map_err(backend_error)?)
            .and_then(|value| value.i(0))
            .and_then(|value| value.i(0))
            .map_err(backend_error)?;
        let language_ids = languages.iter().map(|(id, _)| *id).collect::<Vec<_>>();
        let language_ids =
            Tensor::new(language_ids.as_slice(), &self.device).map_err(backend_error)?;
        let probabilities = softmax(
            &logits
                .index_select(&language_ids, 0)
                .map_err(backend_error)?,
            0,
        )
        .and_then(|value| value.to_vec1::<f32>())
        .map_err(backend_error)?;
        let best = probabilities
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| left.total_cmp(right))
            .map(|(index, _)| index)
            .ok_or_else(|| AudireError::Backend("language detection produced no scores".into()))?;
        Ok(languages.swap_remove(best))
    }

    fn decode_chunk(
        &mut self,
        mel: &Tensor,
        language_token: Option<u32>,
        prompt: Option<&str>,
    ) -> Result<DecodedChunk> {
        let audio_features = self
            .model
            .encoder
            .forward(mel, true)
            .map_err(backend_error)?;
        let sot = token_id(&self.tokenizer, model::SOT_TOKEN)?;
        let transcribe = token_id(&self.tokenizer, model::TRANSCRIBE_TOKEN)?;
        let no_timestamps = token_id(&self.tokenizer, model::NO_TIMESTAMPS_TOKEN)?;
        let eot = token_id(&self.tokenizer, model::EOT_TOKEN)?;
        let no_speech = model::NO_SPEECH_TOKENS
            .iter()
            .find_map(|token| self.tokenizer.token_to_id(token));

        let mut tokens = Vec::new();
        if let Some(prompt) = prompt.filter(|value| !value.is_empty()) {
            let previous = token_id(&self.tokenizer, "<|startofprev|>")?;
            tokens.push(previous);
            let encoding = self
                .tokenizer
                .encode(prompt, false)
                .map_err(resource_error)?;
            let limit = self.model.config.max_target_positions / 2;
            let prompt_tokens = encoding.get_ids();
            let start = prompt_tokens.len().saturating_sub(limit);
            tokens.extend_from_slice(&prompt_tokens[start..]);
        }
        tokens.push(sot);
        if let Some(language_token) = language_token {
            tokens.push(language_token);
        }
        tokens.extend([transcribe, no_timestamps]);
        let prefix_len = tokens.len();
        let sample_len = self.model.config.max_target_positions / 2;
        let suppress = (0..self.model.config.vocab_size as u32)
            .map(|id| {
                if self.model.config.suppress_tokens.contains(&id) {
                    f32::NEG_INFINITY
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        let suppress = Tensor::new(suppress.as_slice(), &self.device).map_err(backend_error)?;
        let mut log_probability = 0.0_f64;
        let mut generated = 0_usize;
        let mut no_speech_probability = 0.0_f64;

        for step in 0..sample_len {
            let input = Tensor::new(tokens.as_slice(), &self.device)
                .and_then(|value| value.unsqueeze(0))
                .map_err(backend_error)?;
            let hidden = self
                .model
                .decoder
                .forward(&input, &audio_features, step == 0)
                .map_err(backend_error)?;
            if step == 0 && prompt.is_none() {
                if let Some(id) = no_speech {
                    let first_logits = self
                        .model
                        .decoder
                        .final_linear(&hidden.i(..1).map_err(backend_error)?)
                        .and_then(|value| value.i(0))
                        .and_then(|value| value.i(0))
                        .map_err(backend_error)?;
                    no_speech_probability = softmax(&first_logits, 0)
                        .and_then(|value| value.i(id as usize))
                        .and_then(|value| value.to_scalar::<f32>())
                        .map_err(backend_error)? as f64;
                }
            }
            let (_, sequence, _) = hidden.dims3().map_err(backend_error)?;
            let logits = self
                .model
                .decoder
                .final_linear(&hidden.i((..1, sequence - 1..)).map_err(backend_error)?)
                .and_then(|value| value.i(0))
                .and_then(|value| value.i(0))
                .and_then(|value| value.broadcast_add(&suppress))
                .map_err(backend_error)?;
            let probabilities = softmax(&logits, 0).map_err(backend_error)?;
            let values = logits.to_vec1::<f32>().map_err(backend_error)?;
            let next = values
                .iter()
                .enumerate()
                .max_by(|(_, left), (_, right)| left.total_cmp(right))
                .map(|(index, _)| index as u32)
                .ok_or_else(|| AudireError::Backend("decoder produced no logits".into()))?;
            if next == eot {
                break;
            }
            let probability = probabilities
                .i(next as usize)
                .and_then(|value| value.to_scalar::<f32>())
                .map_err(backend_error)? as f64;
            log_probability += probability.max(f64::MIN_POSITIVE).ln();
            generated += 1;
            tokens.push(next);
        }
        let text = self
            .tokenizer
            .decode(&tokens[prefix_len..], true)
            .map_err(resource_error)?;
        let average_log_probability = if generated == 0 {
            f64::NEG_INFINITY
        } else {
            log_probability / generated as f64
        };
        Ok(DecodedChunk {
            text,
            confidence: average_log_probability.exp() as f32,
            average_log_probability,
            no_speech_probability,
        })
    }
}

impl AsrBackend for WhisperBackend {
    fn descriptor(&self) -> &ModelDescriptor {
        &available_models()[0]
    }

    fn transcribe(
        &mut self,
        audio_buffer: &AudioBuffer,
        options: &TranscribeOptions,
    ) -> Result<Transcript> {
        if audio_buffer.sample_rate() != model::SAMPLE_RATE as u32 {
            return Err(AudireError::UnsupportedOption(format!(
                "Whisper expects {} Hz audio; use decode_audio_file to resample",
                model::SAMPLE_RATE
            )));
        }
        let started = Instant::now();
        let mel = audio::pcm_to_mel(
            &self.model.config,
            audio_buffer.samples(),
            &self.mel_filters,
        );
        let frames = mel.len() / self.model.config.num_mel_bins;
        let mel = Tensor::from_vec(
            mel,
            (1, self.model.config.num_mel_bins, frames),
            &self.device,
        )
        .map_err(backend_error)?;
        let language = self.language(&mel, options.language.as_deref())?;
        let chunk_count = audio_buffer.samples().len().div_ceil(model::N_SAMPLES);
        let mut segments = Vec::with_capacity(chunk_count);
        for chunk in 0..chunk_count {
            let frame_offset = chunk * model::N_FRAMES;
            let available = frames.saturating_sub(frame_offset);
            let chunk_frames = usize::min(model::N_FRAMES, available);
            if chunk_frames == 0 {
                break;
            }
            let mel_chunk = mel
                .narrow(2, frame_offset, chunk_frames)
                .map_err(backend_error)?;
            let decoded = self.decode_chunk(
                &mel_chunk,
                language.as_ref().map(|(id, _)| *id),
                options.prompt.as_deref(),
            )?;
            if decoded.no_speech_probability > model::NO_SPEECH_THRESHOLD
                && decoded.average_log_probability < model::LOGPROB_THRESHOLD
            {
                continue;
            }
            let start = chunk as f64 * model::CHUNK_LENGTH as f64;
            let end = f64::min(
                start + model::CHUNK_LENGTH as f64,
                audio_buffer.duration_seconds(),
            );
            segments.push(Segment {
                text: decoded.text,
                start_seconds: options.timestamps.then_some(start),
                end_seconds: options.timestamps.then_some(end),
                confidence: Some(decoded.confidence),
            });
        }
        let text = segments
            .iter()
            .map(|segment| segment.text.as_str())
            .collect::<String>()
            .trim()
            .to_owned();
        Ok(Transcript {
            text,
            language: language.map(|(_, code)| code),
            duration_seconds: audio_buffer.duration_seconds(),
            processing_seconds: started.elapsed().as_secs_f64(),
            segments,
        })
    }
}

struct DecodedChunk {
    text: String,
    confidence: f32,
    average_log_probability: f64,
    no_speech_probability: f64,
}

fn token_id(tokenizer: &Tokenizer, token: &str) -> Result<u32> {
    tokenizer
        .token_to_id(token)
        .ok_or_else(|| AudireError::Backend(format!("tokenizer has no {token} token")))
}

fn language_code(token: &str) -> Option<&str> {
    let code = token.strip_prefix("<|")?.strip_suffix("|>")?;
    ((2..=3).contains(&code.len()) && code.bytes().all(|byte| byte.is_ascii_lowercase()))
        .then_some(code)
}

fn backend_error(error: candle_core::Error) -> AudireError {
    AudireError::Backend(error.to_string())
}

fn resource_error(error: impl std::fmt::Display) -> AudireError {
    AudireError::ModelResource(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_only_language_tokens() {
        assert_eq!(language_code("<|zh|>"), Some("zh"));
        assert_eq!(language_code("<|haw|>"), Some("haw"));
        assert_eq!(language_code("<|transcribe|>"), None);
    }

    #[test]
    fn builds_whisper_filter_banks() {
        assert_eq!(mel_filter_bank(80, 400, 16_000).len(), 80 * 201);
        assert_eq!(mel_filter_bank(128, 400, 16_000).len(), 128 * 201);
    }
}
