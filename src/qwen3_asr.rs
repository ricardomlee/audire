//! Qwen3-ASR protocol and configuration boundary.
//!
//! The Candle audio tower and decoder will live behind this module. Keeping the
//! wire protocol here makes its bilingual behavior testable before model
//! weights are loaded.

use crate::{
    available_models, AsrBackend, AudioBuffer, AudireError, DevicePreference, InferenceProfile,
    ModelDescriptor, ProfileStage, Result, Segment, TranscribeOptions, Transcript,
};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use hf_hub::{api::sync::Api, Repo, RepoType};
use serde::Deserialize;
use std::{collections::BTreeMap, path::PathBuf, time::Instant};
use tokenizers::{
    decoders::byte_level::ByteLevel as ByteLevelDecoder, models::bpe::BPE,
    pre_tokenizers::byte_level::ByteLevel, AddedToken, Tokenizer,
};

#[path = "qwen3_asr/audio.rs"]
pub mod audio;
#[path = "qwen3_asr/decoder.rs"]
mod decoder;

pub const DEFAULT_MODEL_ID: &str = "Qwen/Qwen3-ASR-0.6B";
pub const SAMPLE_RATE: u32 = 16_000;
pub const AUDIO_START_TOKEN_ID: u32 = 151_669;
pub const AUDIO_END_TOKEN_ID: u32 = 151_670;
pub const AUDIO_TOKEN_ID: u32 = 151_676;
pub const ASR_TEXT_TOKEN_ID: u32 = 151_704;
pub const EOS_TOKEN_IDS: [u32; 2] = [151_643, 151_645];

const ASR_TEXT_TAG: &str = "<asr_text>";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Qwen3AsrModelSource {
    Local(PathBuf),
    Hub { model_id: String, revision: String },
}

impl Default for Qwen3AsrModelSource {
    fn default() -> Self {
        Self::Hub {
            model_id: DEFAULT_MODEL_ID.into(),
            revision: "main".into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen3AsrBackendConfig {
    pub source: Qwen3AsrModelSource,
    pub device: DevicePreference,
    pub max_new_tokens: usize,
    pub cuda_graph: bool,
    pub cuda_graph_max_tokens: usize,
}

impl Default for Qwen3AsrBackendConfig {
    fn default() -> Self {
        Self {
            source: Qwen3AsrModelSource::default(),
            device: DevicePreference::default(),
            max_new_tokens: 512,
            cuda_graph: false,
            cuda_graph_max_tokens: 64,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen3AsrOutput {
    /// ISO-style code used by Audire (`zh`, `en`, `yue`, ...).
    pub language: Option<String>,
    pub text: String,
}

impl Qwen3AsrOutput {
    /// Parse the official `language X<asr_text>...` generation protocol.
    pub fn parse(raw: &str, forced_language: Option<&str>) -> Result<Self> {
        let raw = raw.trim();
        if raw.is_empty() {
            return Ok(Self {
                language: None,
                text: String::new(),
            });
        }
        if let Some(language) = forced_language {
            return Ok(Self {
                language: Some(normalize_language(language)?.code.to_owned()),
                text: raw.to_owned(),
            });
        }
        let Some((metadata, text)) = raw.split_once(ASR_TEXT_TAG) else {
            return Ok(Self {
                language: None,
                text: raw.to_owned(),
            });
        };
        let language_name = metadata.lines().find_map(|line| {
            let line = line.trim();
            let (prefix, value) = line.split_at_checked("language ".len())?;
            (prefix.eq_ignore_ascii_case("language ") && !value.trim().is_empty())
                .then(|| value.trim())
        });
        if language_name.is_some_and(|value| value.eq_ignore_ascii_case("none")) {
            return Ok(Self {
                language: None,
                text: text.trim().to_owned(),
            });
        }
        let language = language_name
            .map(normalize_language_list)
            .transpose()?
            .filter(|language| !language.is_empty());
        Ok(Self {
            language,
            text: text.trim().to_owned(),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SupportedLanguage {
    pub code: &'static str,
    pub name: &'static str,
}

pub const SUPPORTED_LANGUAGES: &[SupportedLanguage] = &[
    SupportedLanguage {
        code: "zh",
        name: "Chinese",
    },
    SupportedLanguage {
        code: "en",
        name: "English",
    },
    SupportedLanguage {
        code: "yue",
        name: "Cantonese",
    },
    SupportedLanguage {
        code: "ar",
        name: "Arabic",
    },
    SupportedLanguage {
        code: "de",
        name: "German",
    },
    SupportedLanguage {
        code: "fr",
        name: "French",
    },
    SupportedLanguage {
        code: "es",
        name: "Spanish",
    },
    SupportedLanguage {
        code: "pt",
        name: "Portuguese",
    },
    SupportedLanguage {
        code: "id",
        name: "Indonesian",
    },
    SupportedLanguage {
        code: "it",
        name: "Italian",
    },
    SupportedLanguage {
        code: "ko",
        name: "Korean",
    },
    SupportedLanguage {
        code: "ru",
        name: "Russian",
    },
    SupportedLanguage {
        code: "th",
        name: "Thai",
    },
    SupportedLanguage {
        code: "vi",
        name: "Vietnamese",
    },
    SupportedLanguage {
        code: "ja",
        name: "Japanese",
    },
    SupportedLanguage {
        code: "tr",
        name: "Turkish",
    },
    SupportedLanguage {
        code: "hi",
        name: "Hindi",
    },
    SupportedLanguage {
        code: "ms",
        name: "Malay",
    },
    SupportedLanguage {
        code: "nl",
        name: "Dutch",
    },
    SupportedLanguage {
        code: "sv",
        name: "Swedish",
    },
    SupportedLanguage {
        code: "da",
        name: "Danish",
    },
    SupportedLanguage {
        code: "fi",
        name: "Finnish",
    },
    SupportedLanguage {
        code: "pl",
        name: "Polish",
    },
    SupportedLanguage {
        code: "cs",
        name: "Czech",
    },
    SupportedLanguage {
        code: "fil",
        name: "Filipino",
    },
    SupportedLanguage {
        code: "fa",
        name: "Persian",
    },
    SupportedLanguage {
        code: "el",
        name: "Greek",
    },
    SupportedLanguage {
        code: "ro",
        name: "Romanian",
    },
    SupportedLanguage {
        code: "hu",
        name: "Hungarian",
    },
    SupportedLanguage {
        code: "mk",
        name: "Macedonian",
    },
];

pub fn normalize_language(value: &str) -> Result<SupportedLanguage> {
    let value = value.trim();
    SUPPORTED_LANGUAGES
        .iter()
        .copied()
        .find(|language| {
            language.code.eq_ignore_ascii_case(value) || language.name.eq_ignore_ascii_case(value)
        })
        .ok_or_else(|| {
            AudireError::UnsupportedOption(format!("unsupported Qwen3-ASR language: {value}"))
        })
}

fn normalize_language_list(value: &str) -> Result<String> {
    value
        .split(',')
        .map(normalize_language)
        .map(|result| result.map(|language| language.code))
        .collect::<Result<Vec<_>>>()
        .map(|languages| languages.join(","))
}

/// Number of audio placeholder tokens produced after the convolutional stem.
pub fn feature_output_length(input_frames: usize) -> usize {
    let remainder = input_frames % 100;
    let after_first = remainder.saturating_sub(1) / 2 + usize::from(remainder > 0);
    let after_third = after_first.div_ceil(2).div_ceil(2);
    after_third + (input_frames / 100) * 13
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Qwen3AsrConfig {
    pub model_type: String,
    pub support_languages: Vec<String>,
    pub thinker_config: ThinkerConfig,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct ThinkerConfig {
    pub audio_config: AudioConfig,
    pub text_config: TextConfig,
    pub audio_start_token_id: u32,
    pub audio_end_token_id: u32,
    pub audio_token_id: u32,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct AudioConfig {
    pub num_mel_bins: usize,
    pub d_model: usize,
    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub output_dim: usize,
    pub n_window: usize,
    pub n_window_infer: usize,
    pub downsample_hidden_size: usize,
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f64,
}

fn default_layer_norm_eps() -> f64 {
    1e-5
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
    pub tie_word_embeddings: bool,
}

impl Qwen3AsrConfig {
    pub fn validate_0_6b(&self) -> Result<()> {
        let audio = &self.thinker_config.audio_config;
        let text = &self.thinker_config.text_config;
        let valid = self.model_type == "qwen3_asr"
            && audio.num_mel_bins == 128
            && audio.d_model == 896
            && audio.encoder_layers == 18
            && audio.output_dim == 1024
            && text.hidden_size == 1024
            && text.num_hidden_layers == 28
            && text.vocab_size == 151_936
            && self.thinker_config.audio_start_token_id == AUDIO_START_TOKEN_ID
            && self.thinker_config.audio_end_token_id == AUDIO_END_TOKEN_ID
            && self.thinker_config.audio_token_id == AUDIO_TOKEN_ID;
        if valid {
            Ok(())
        } else {
            Err(AudireError::ModelResource(
                "model config is not compatible with Qwen3-ASR-0.6B".into(),
            ))
        }
    }
}

struct ModelFiles {
    config: PathBuf,
    weights: PathBuf,
    vocabulary: PathBuf,
    merges: PathBuf,
    tokenizer_config: PathBuf,
}

impl Qwen3AsrModelSource {
    fn resolve(&self) -> Result<ModelFiles> {
        const NAMES: [&str; 5] = [
            "config.json",
            "model.safetensors",
            "vocab.json",
            "merges.txt",
            "tokenizer_config.json",
        ];
        let paths = match self {
            Self::Local(directory) => NAMES.map(|name| directory.join(name)),
            Self::Hub { model_id, revision } => {
                let api = Api::new().map_err(resource_error)?;
                let repo = api.repo(Repo::with_revision(
                    model_id.clone(),
                    RepoType::Model,
                    revision.clone(),
                ));
                let mut paths = Vec::with_capacity(NAMES.len());
                for name in NAMES {
                    paths.push(repo.get(name).map_err(resource_error)?);
                }
                paths.try_into().map_err(|_| {
                    AudireError::ModelResource("failed to resolve Qwen3-ASR files".into())
                })?
            }
        };
        for path in &paths {
            if !path.is_file() {
                return Err(AudireError::ModelResource(format!(
                    "required model file does not exist: {}",
                    path.display()
                )));
            }
        }
        let [config, weights, vocabulary, merges, tokenizer_config] = paths;
        Ok(ModelFiles {
            config,
            weights,
            vocabulary,
            merges,
            tokenizer_config,
        })
    }
}

pub struct Qwen3AsrBackend {
    audio_encoder: audio::AudioEncoder,
    decoder: decoder::Decoder,
    tokenizer: Tokenizer,
    device: Device,
    max_new_tokens: usize,
}

impl Qwen3AsrBackend {
    pub fn load(backend_config: Qwen3AsrBackendConfig) -> Result<Self> {
        if backend_config.max_new_tokens == 0 {
            return Err(AudireError::ModelResource(
                "max_new_tokens must be greater than zero".into(),
            ));
        }
        if backend_config.cuda_graph && backend_config.cuda_graph_max_tokens == 0 {
            return Err(AudireError::ModelResource(
                "cuda_graph_max_tokens must be greater than zero".into(),
            ));
        }
        let files = backend_config.source.resolve()?;
        let config: Qwen3AsrConfig =
            serde_json::from_str(&std::fs::read_to_string(&files.config).map_err(resource_error)?)
                .map_err(resource_error)?;
        config.validate_0_6b()?;
        let tokenizer = build_tokenizer(&files)?;
        let device = backend_config.device.resolve()?;
        let dtype = if device.is_cuda() {
            DType::BF16
        } else {
            DType::F32
        };
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[files.weights], dtype, &device) }
            .map_err(backend_error)?;
        let audio_encoder = audio::AudioEncoder::load(
            config.thinker_config.audio_config,
            vb.pp("thinker.audio_tower"),
            backend_config.cuda_graph,
        )
        .map_err(backend_error)?;
        let decoder = decoder::Decoder::load(
            &config.thinker_config.text_config,
            vb.pp("thinker"),
            backend_config.cuda_graph,
            backend_config.cuda_graph_max_tokens,
        )
        .map_err(backend_error)?;
        Ok(Self {
            audio_encoder,
            decoder,
            tokenizer,
            device,
            max_new_tokens: backend_config.max_new_tokens,
        })
    }

    fn prompt_tokens(
        &self,
        context: Option<&str>,
        language: Option<&str>,
        audio_tokens: usize,
    ) -> Result<(Vec<u32>, Vec<u32>, Option<String>)> {
        let mut prefix = vec![151_644, 8_948, 198];
        if let Some(context) = context.filter(|value| !value.is_empty()) {
            prefix.extend(
                self.tokenizer
                    .encode(context, false)
                    .map_err(resource_error)?
                    .get_ids(),
            );
        }
        prefix.extend([151_645, 198, 151_644, 872, 198, AUDIO_START_TOKEN_ID]);
        let mut suffix = vec![AUDIO_END_TOKEN_ID, 151_645, 198, 151_644, 77_091, 198];
        let forced_language = language
            .map(normalize_language)
            .transpose()?
            .map(|language| language.name.to_owned());
        if let Some(language) = &forced_language {
            let forced = format!("language {language}{ASR_TEXT_TAG}");
            suffix.extend(
                self.tokenizer
                    .encode(forced, false)
                    .map_err(resource_error)?
                    .get_ids(),
            );
        }
        prefix.reserve(audio_tokens);
        Ok((prefix, suffix, forced_language))
    }

    fn generate_profiled(
        &mut self,
        audio_embeddings: &Tensor,
        context: Option<&str>,
        language: Option<&str>,
    ) -> Result<(Qwen3AsrOutput, Vec<ProfileStage>, usize)> {
        let mut stages = Vec::new();
        self.device.synchronize().map_err(backend_error)?;
        let prompt_started = Instant::now();
        let audio_tokens = audio_embeddings.dim(0).map_err(backend_error)?;
        let (prefix, suffix, forced_language) =
            self.prompt_tokens(context, language, audio_tokens)?;
        let prefix = Tensor::new(prefix.as_slice(), &self.device)
            .and_then(|value| value.unsqueeze(0))
            .map_err(backend_error)?;
        let suffix = Tensor::new(suffix.as_slice(), &self.device)
            .and_then(|value| value.unsqueeze(0))
            .map_err(backend_error)?;
        let prefix_embeddings = self.decoder.embed(&prefix).map_err(backend_error)?;
        let suffix_embeddings = self.decoder.embed(&suffix).map_err(backend_error)?;
        let audio_embeddings = audio_embeddings.unsqueeze(0).map_err(backend_error)?;
        let embeddings = Tensor::cat(
            &[&prefix_embeddings, &audio_embeddings, &suffix_embeddings],
            1,
        )
        .map_err(backend_error)?;
        let prompt_length = embeddings.dim(1).map_err(backend_error)?;
        self.device.synchronize().map_err(backend_error)?;
        stages.push(ProfileStage {
            name: "prompt_prepare".into(),
            seconds: prompt_started.elapsed().as_secs_f64(),
        });

        let prefill_started = Instant::now();
        let mut logits = self
            .decoder
            .prefill(&embeddings, self.max_new_tokens)
            .map_err(backend_error)?;
        self.device.synchronize().map_err(backend_error)?;
        stages.push(ProfileStage {
            name: "decoder_prefill_gpu".into(),
            seconds: prefill_started.elapsed().as_secs_f64(),
        });

        let decode_started = Instant::now();
        let mut generated = Vec::new();
        for step in 0..self.max_new_tokens {
            let (next, next_tensor) = argmax_token(&logits)?;
            if EOS_TOKEN_IDS.contains(&next) {
                break;
            }
            generated.push(next);
            logits = self
                .decoder
                .decode_token(&next_tensor, prompt_length + step)
                .map_err(backend_error)?;
        }
        self.device.synchronize().map_err(backend_error)?;
        stages.push(ProfileStage {
            name: "decoder_autoregressive".into(),
            seconds: decode_started.elapsed().as_secs_f64(),
        });

        let output_started = Instant::now();
        let raw = self
            .tokenizer
            .decode(&generated, true)
            .map_err(resource_error)?;
        let output = Qwen3AsrOutput::parse(&raw, forced_language.as_deref())?;
        stages.push(ProfileStage {
            name: "output_decode_cpu".into(),
            seconds: output_started.elapsed().as_secs_f64(),
        });
        if let Some((layers_seconds, lm_head_seconds, attention_seconds, mlp_seconds)) =
            self.decoder.take_breakdown()
        {
            stages.push(ProfileStage {
                name: "decoder_layers_gpu".into(),
                seconds: layers_seconds,
            });
            stages.push(ProfileStage {
                name: "lm_head_gpu".into(),
                seconds: lm_head_seconds,
            });
            stages.push(ProfileStage {
                name: "decoder_attention_gpu".into(),
                seconds: attention_seconds,
            });
            stages.push(ProfileStage {
                name: "decoder_mlp_gpu".into(),
                seconds: mlp_seconds,
            });
        }
        let generated_tokens = generated.len();
        Ok((output, stages, generated_tokens))
    }

    fn transcribe_with_profile(
        &mut self,
        input: &AudioBuffer,
        options: &TranscribeOptions,
    ) -> Result<(Transcript, InferenceProfile)> {
        if input.sample_rate() != SAMPLE_RATE {
            return Err(AudireError::UnsupportedOption(format!(
                "Qwen3-ASR expects {SAMPLE_RATE} Hz audio"
            )));
        }
        if options.timestamps {
            return Err(AudireError::UnsupportedOption(
                "Qwen3-ASR timestamps require the separate forced-aligner model".into(),
            ));
        }
        self.device.synchronize().map_err(backend_error)?;
        let started = Instant::now();

        let feature_started = Instant::now();
        let mut samples = input.samples().to_vec();
        samples.resize(usize::max(samples.len(), SAMPLE_RATE as usize / 2), 0.0);
        let mel = audio::log_mel_spectrogram(&samples)?;
        let frames = audio::mel_frame_count(&samples);
        let mut stages = vec![ProfileStage {
            name: "feature_extraction_cpu".into(),
            seconds: feature_started.elapsed().as_secs_f64(),
        }];

        let upload_started = Instant::now();
        let mel = Tensor::from_vec(mel, (128, frames), &self.device).map_err(backend_error)?;
        self.device.synchronize().map_err(backend_error)?;
        stages.push(ProfileStage {
            name: "feature_upload".into(),
            seconds: upload_started.elapsed().as_secs_f64(),
        });

        let encoder_started = Instant::now();
        let audio_embeddings = self.audio_encoder.forward(&mel).map_err(backend_error)?;
        self.device.synchronize().map_err(backend_error)?;
        stages.push(ProfileStage {
            name: "audio_encoder_gpu".into(),
            seconds: encoder_started.elapsed().as_secs_f64(),
        });

        let (output, generation_stages, generated_tokens) = self.generate_profiled(
            &audio_embeddings,
            options.prompt.as_deref(),
            options.language.as_deref(),
        )?;
        stages.extend(generation_stages);
        self.device.synchronize().map_err(backend_error)?;
        let processing_seconds = started.elapsed().as_secs_f64();
        let segment = (!output.text.is_empty()).then(|| Segment {
            text: output.text.clone(),
            start_seconds: None,
            end_seconds: None,
            confidence: None,
        });
        Ok((
            Transcript {
                text: output.text,
                language: output.language,
                duration_seconds: input.duration_seconds(),
                processing_seconds,
                segments: segment.into_iter().collect(),
            },
            InferenceProfile {
                stages,
                generated_tokens: Some(generated_tokens),
            },
        ))
    }
}

impl AsrBackend for Qwen3AsrBackend {
    fn descriptor(&self) -> &ModelDescriptor {
        available_models()
            .iter()
            .find(|model| model.id == "qwen3-asr-0.6b")
            .expect("Qwen3-ASR descriptor is registered")
    }

    fn transcribe(
        &mut self,
        input: &AudioBuffer,
        options: &TranscribeOptions,
    ) -> Result<Transcript> {
        self.transcribe_with_profile(input, options)
            .map(|(transcript, _)| transcript)
    }

    fn transcribe_profiled(
        &mut self,
        input: &AudioBuffer,
        options: &TranscribeOptions,
    ) -> Result<(Transcript, InferenceProfile)> {
        self.transcribe_with_profile(input, options)
    }
}

#[derive(Deserialize)]
struct TokenizerConfig {
    added_tokens_decoder: BTreeMap<u32, AddedTokenConfig>,
}

#[derive(Deserialize)]
struct AddedTokenConfig {
    content: String,
    special: bool,
    single_word: bool,
    lstrip: bool,
    rstrip: bool,
    normalized: bool,
}

fn build_tokenizer(files: &ModelFiles) -> Result<Tokenizer> {
    let vocabulary = files.vocabulary.to_string_lossy();
    let merges = files.merges.to_string_lossy();
    let bpe = BPE::from_file(&vocabulary, &merges)
        .build()
        .map_err(resource_error)?;
    let mut tokenizer = Tokenizer::new(bpe);
    tokenizer.with_pre_tokenizer(Some(ByteLevel::default().add_prefix_space(false)));
    tokenizer.with_decoder(Some(ByteLevelDecoder::default()));
    let config: TokenizerConfig = serde_json::from_str(
        &std::fs::read_to_string(&files.tokenizer_config).map_err(resource_error)?,
    )
    .map_err(resource_error)?;
    for (expected_id, token) in config.added_tokens_decoder {
        let added = AddedToken::from(token.content.clone(), token.special)
            .single_word(token.single_word)
            .lstrip(token.lstrip)
            .rstrip(token.rstrip)
            .normalized(token.normalized);
        if token.special {
            tokenizer.add_special_tokens(&[added]);
        } else {
            tokenizer.add_tokens(&[added]);
        }
        if tokenizer.token_to_id(&token.content) != Some(expected_id) {
            return Err(AudireError::ModelResource(format!(
                "token id mismatch for {}",
                token.content
            )));
        }
    }
    Ok(tokenizer)
}

fn argmax_token(logits: &Tensor) -> Result<(u32, Tensor)> {
    let logits = logits.i((0, 0)).map_err(backend_error)?;
    let token = logits.argmax(0).map_err(backend_error)?;
    let id = token.to_scalar::<u32>().map_err(backend_error)?;
    let token = token
        .unsqueeze(0)
        .and_then(|token| token.unsqueeze(0))
        .map_err(backend_error)?;
    Ok((id, token))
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
    fn normalizes_priority_languages() {
        assert_eq!(normalize_language("zh").unwrap().name, "Chinese");
        assert_eq!(normalize_language("ENGLISH").unwrap().code, "en");
    }

    #[test]
    fn parses_bilingual_outputs() {
        assert_eq!(
            Qwen3AsrOutput::parse("language Chinese<asr_text>你好，world", None).unwrap(),
            Qwen3AsrOutput {
                language: Some("zh".into()),
                text: "你好，world".into(),
            }
        );
        assert_eq!(
            Qwen3AsrOutput::parse(
                "Language Chinese,English<asr_text>今天 release 新版本",
                None,
            )
            .unwrap(),
            Qwen3AsrOutput {
                language: Some("zh,en".into()),
                text: "今天 release 新版本".into(),
            }
        );
        assert_eq!(
            Qwen3AsrOutput::parse("Hello，世界", Some("en")).unwrap(),
            Qwen3AsrOutput {
                language: Some("en".into()),
                text: "Hello，世界".into(),
            }
        );
    }

    #[test]
    fn calculates_audio_placeholder_lengths() {
        assert_eq!(feature_output_length(1), 1);
        assert_eq!(feature_output_length(99), 13);
        assert_eq!(feature_output_length(100), 13);
        assert_eq!(feature_output_length(101), 14);
        assert_eq!(feature_output_length(200), 26);
        assert_eq!(feature_output_length(3000), 390);
    }

    #[test]
    fn tokenizer_matches_published_special_ids_when_fixture_is_available() {
        let Ok(directory) = std::env::var("AUDIRE_QWEN_TOKENIZER_DIR") else {
            return;
        };
        let directory = PathBuf::from(directory);
        let files = ModelFiles {
            config: directory.join("config.json"),
            weights: directory.join("model.safetensors"),
            vocabulary: directory.join("vocab.json"),
            merges: directory.join("merges.txt"),
            tokenizer_config: directory.join("tokenizer_config.json"),
        };
        let tokenizer = build_tokenizer(&files).unwrap();
        assert_eq!(tokenizer.token_to_id("<|audio_pad|>"), Some(AUDIO_TOKEN_ID));
        assert_eq!(tokenizer.token_to_id(ASR_TEXT_TAG), Some(ASR_TEXT_TOKEN_ID));
        assert!(!tokenizer.encode("中文 English", false).unwrap().is_empty());
    }
}
