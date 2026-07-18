use crate::{decode_audio_file, AsrBackend, AudireError, Result, TranscribeOptions};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    fs::File,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};
use unicode_normalization::UnicodeNormalization;

const REPORT_SCHEMA_VERSION: u32 = 1;
const EVALUATION_SAMPLE_RATE: u32 = 16_000;

/// One JSONL record in an evaluation manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvaluationSample {
    pub id: String,
    pub audio: PathBuf,
    pub reference: String,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub force_language: Option<String>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvaluationMetric {
    CharacterErrorRate,
    WordErrorRate,
    MixedErrorRate,
}

impl EvaluationMetric {
    pub fn short_name(self) -> &'static str {
        match self {
            Self::CharacterErrorRate => "cer",
            Self::WordErrorRate => "wer",
            Self::MixedErrorRate => "mer",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvaluationSampleResult {
    pub id: String,
    pub audio: String,
    pub tags: Vec<String>,
    pub expected_language: Option<String>,
    pub forced_language: Option<String>,
    pub detected_language: Option<String>,
    pub reference: String,
    pub hypothesis: String,
    pub metric: EvaluationMetric,
    pub edits: usize,
    pub reference_units: usize,
    pub error_rate: f64,
    pub audio_seconds: f64,
    pub processing_seconds: f64,
    pub real_time_factor: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvaluationMetricSummary {
    pub sample_count: usize,
    pub edits: usize,
    pub reference_units: usize,
    /// Corpus-level rate: total edits divided by total reference units.
    pub micro_error_rate: f64,
    /// Sample-level rate: arithmetic mean of each sample's error rate.
    pub macro_error_rate: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LanguageDetectionSummary {
    pub sample_count: usize,
    pub correct: usize,
    pub accuracy: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvaluationReport {
    pub schema_version: u32,
    pub backend: String,
    pub manifest: String,
    pub sample_count: usize,
    pub audio_seconds: f64,
    pub processing_seconds: f64,
    pub real_time_factor: f64,
    pub language_detection: Option<LanguageDetectionSummary>,
    pub metrics: BTreeMap<String, EvaluationMetricSummary>,
    pub samples: Vec<EvaluationSampleResult>,
}

/// Evaluate a backend against a JSONL manifest. Relative audio paths are
/// resolved from the manifest's parent directory.
pub fn evaluate_manifest(
    backend: &mut dyn AsrBackend,
    manifest_path: impl AsRef<Path>,
) -> Result<EvaluationReport> {
    let manifest_path = manifest_path.as_ref();
    let samples = load_manifest(manifest_path)?;
    let manifest_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let mut results = Vec::with_capacity(samples.len());

    for sample in samples {
        let audio_path = if sample.audio.is_absolute() {
            sample.audio.clone()
        } else {
            manifest_dir.join(&sample.audio)
        };
        let audio = decode_audio_file(&audio_path, EVALUATION_SAMPLE_RATE)?;
        let transcript = backend.transcribe(
            &audio,
            &TranscribeOptions {
                language: sample.force_language.clone(),
                prompt: sample.prompt.clone(),
                timestamps: false,
            },
        )?;
        let metric = select_metric(&sample.reference, sample.language.as_deref());
        let score = score(metric, &sample.reference, &transcript.text)?;
        let real_time_factor = transcript.real_time_factor().unwrap_or(0.0);
        results.push(EvaluationSampleResult {
            id: sample.id,
            audio: audio_path.display().to_string(),
            tags: sample.tags,
            expected_language: sample.language,
            forced_language: sample.force_language,
            detected_language: transcript.language,
            reference: sample.reference,
            hypothesis: transcript.text,
            metric,
            edits: score.edits,
            reference_units: score.reference_units,
            error_rate: score.error_rate(),
            audio_seconds: transcript.duration_seconds,
            processing_seconds: transcript.processing_seconds,
            real_time_factor,
        });
    }

    let audio_seconds = results.iter().map(|result| result.audio_seconds).sum();
    let processing_seconds = results.iter().map(|result| result.processing_seconds).sum();
    let language_detection = summarize_language_detection(&results);
    Ok(EvaluationReport {
        schema_version: REPORT_SCHEMA_VERSION,
        backend: backend.descriptor().id.into(),
        manifest: manifest_path.display().to_string(),
        sample_count: results.len(),
        audio_seconds,
        processing_seconds,
        real_time_factor: if audio_seconds > 0.0 {
            processing_seconds / audio_seconds
        } else {
            0.0
        },
        language_detection,
        metrics: summarize(&results),
        samples: results,
    })
}

fn load_manifest(path: &Path) -> Result<Vec<EvaluationSample>> {
    let file = File::open(path).map_err(|error| {
        AudireError::Evaluation(format!("cannot open manifest {}: {error}", path.display()))
    })?;
    let mut samples = Vec::new();
    let mut ids = HashSet::new();
    for (line_index, line) in BufReader::new(file).lines().enumerate() {
        let line_number = line_index + 1;
        let line = line.map_err(|error| {
            AudireError::Evaluation(format!(
                "cannot read manifest {} line {line_number}: {error}",
                path.display()
            ))
        })?;
        if line.trim().is_empty() {
            continue;
        }
        let sample: EvaluationSample = serde_json::from_str(&line).map_err(|error| {
            AudireError::Evaluation(format!(
                "invalid manifest {} line {line_number}: {error}",
                path.display()
            ))
        })?;
        if sample.id.trim().is_empty() {
            return Err(AudireError::Evaluation(format!(
                "manifest {} line {line_number} has an empty id",
                path.display()
            )));
        }
        if !ids.insert(sample.id.clone()) {
            return Err(AudireError::Evaluation(format!(
                "manifest {} line {line_number} repeats id {:?}",
                path.display(),
                sample.id
            )));
        }
        if sample.audio.as_os_str().is_empty() {
            return Err(AudireError::Evaluation(format!(
                "manifest {} line {line_number} has an empty audio path",
                path.display()
            )));
        }
        if sample.reference.trim().is_empty() {
            return Err(AudireError::Evaluation(format!(
                "manifest {} line {line_number} has an empty reference",
                path.display()
            )));
        }
        samples.push(sample);
    }
    if samples.is_empty() {
        return Err(AudireError::Evaluation(format!(
            "manifest {} contains no samples",
            path.display()
        )));
    }
    Ok(samples)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Score {
    edits: usize,
    reference_units: usize,
}

impl Score {
    fn error_rate(self) -> f64 {
        self.edits as f64 / self.reference_units as f64
    }
}

fn score(metric: EvaluationMetric, reference: &str, hypothesis: &str) -> Result<Score> {
    let (reference, hypothesis) = match metric {
        EvaluationMetric::CharacterErrorRate => {
            (character_units(reference), character_units(hypothesis))
        }
        EvaluationMetric::WordErrorRate => (word_units(reference), word_units(hypothesis)),
        EvaluationMetric::MixedErrorRate => (mixed_units(reference), mixed_units(hypothesis)),
    };
    if reference.is_empty() {
        return Err(AudireError::Evaluation(format!(
            "reference is empty after {} normalization",
            metric.short_name()
        )));
    }
    Ok(Score {
        edits: levenshtein_distance(&reference, &hypothesis),
        reference_units: reference.len(),
    })
}

fn select_metric(reference: &str, language: Option<&str>) -> EvaluationMetric {
    let normalized = normalized_chars(reference);
    let contains_han = normalized.iter().copied().any(is_han);
    let contains_latin = normalized
        .iter()
        .any(|character| character.is_ascii_alphabetic());
    if contains_han && contains_latin {
        return EvaluationMetric::MixedErrorRate;
    }
    match language.map(str::trim).map(str::to_ascii_lowercase) {
        Some(language) if language.contains(',') => EvaluationMetric::MixedErrorRate,
        Some(language) if language == "en" => EvaluationMetric::WordErrorRate,
        Some(language) if matches!(language.as_str(), "zh" | "yue") => {
            EvaluationMetric::CharacterErrorRate
        }
        _ if contains_han => EvaluationMetric::CharacterErrorRate,
        _ => EvaluationMetric::WordErrorRate,
    }
}

fn normalized_chars(value: &str) -> Vec<char> {
    value.nfkc().flat_map(char::to_lowercase).collect()
}

fn character_units(value: &str) -> Vec<String> {
    normalized_chars(value)
        .into_iter()
        .filter(|character| character.is_alphanumeric())
        .map(|character| character.to_string())
        .collect()
}

fn word_units(value: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut current = String::new();
    for character in normalized_chars(value) {
        if character.is_alphanumeric() {
            current.push(character);
        } else if !current.is_empty() {
            words.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
}

fn mixed_units(value: &str) -> Vec<String> {
    let mut units = Vec::new();
    let mut latin = String::new();
    for character in normalized_chars(value) {
        if is_han(character) {
            if !latin.is_empty() {
                units.push(std::mem::take(&mut latin));
            }
            units.push(character.to_string());
        } else if character.is_ascii_alphanumeric() {
            latin.push(character);
        } else if !latin.is_empty() {
            units.push(std::mem::take(&mut latin));
        }
    }
    if !latin.is_empty() {
        units.push(latin);
    }
    units
}

fn is_han(character: char) -> bool {
    matches!(
        character as u32,
        0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0x20000..=0x2EBEF
            | 0x30000..=0x323AF
    )
}

fn levenshtein_distance<T: Eq>(left: &[T], right: &[T]) -> usize {
    if left.is_empty() {
        return right.len();
    }
    if right.is_empty() {
        return left.len();
    }
    let mut previous = (0..=right.len()).collect::<Vec<_>>();
    let mut current = vec![0; right.len() + 1];
    for (left_index, left_value) in left.iter().enumerate() {
        current[0] = left_index + 1;
        for (right_index, right_value) in right.iter().enumerate() {
            let substitution = previous[right_index] + usize::from(left_value != right_value);
            let insertion = current[right_index] + 1;
            let deletion = previous[right_index + 1] + 1;
            current[right_index + 1] = substitution.min(insertion).min(deletion);
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[right.len()]
}

fn summarize(results: &[EvaluationSampleResult]) -> BTreeMap<String, EvaluationMetricSummary> {
    let mut grouped: BTreeMap<EvaluationMetric, Vec<&EvaluationSampleResult>> = BTreeMap::new();
    for result in results {
        grouped.entry(result.metric).or_default().push(result);
    }
    grouped
        .into_iter()
        .map(|(metric, results)| {
            let edits = results.iter().map(|result| result.edits).sum();
            let reference_units = results.iter().map(|result| result.reference_units).sum();
            let macro_error_rate =
                results.iter().map(|result| result.error_rate).sum::<f64>() / results.len() as f64;
            (
                metric.short_name().into(),
                EvaluationMetricSummary {
                    sample_count: results.len(),
                    edits,
                    reference_units,
                    micro_error_rate: edits as f64 / reference_units as f64,
                    macro_error_rate,
                },
            )
        })
        .collect()
}

fn summarize_language_detection(
    results: &[EvaluationSampleResult],
) -> Option<LanguageDetectionSummary> {
    let eligible = results
        .iter()
        .filter(|result| result.expected_language.is_some() && result.forced_language.is_none())
        .collect::<Vec<_>>();
    if eligible.is_empty() {
        return None;
    }
    let correct = eligible
        .iter()
        .filter(|result| {
            normalized_language_set(result.expected_language.as_deref().unwrap_or_default())
                == normalized_language_set(result.detected_language.as_deref().unwrap_or_default())
        })
        .count();
    Some(LanguageDetectionSummary {
        sample_count: eligible.len(),
        correct,
        accuracy: correct as f64 / eligible.len() as f64,
    })
}

fn normalized_language_set(value: &str) -> Vec<String> {
    let mut languages = value
        .split(',')
        .map(str::trim)
        .filter(|language| !language.is_empty())
        .map(str::to_ascii_lowercase)
        .collect::<Vec<_>>();
    languages.sort_unstable();
    languages.dedup();
    languages
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{available_models, ModelDescriptor, Transcript};

    struct MockBackend;

    impl AsrBackend for MockBackend {
        fn descriptor(&self) -> &ModelDescriptor {
            &available_models()[0]
        }

        fn transcribe(
            &mut self,
            audio: &crate::AudioBuffer,
            _options: &TranscribeOptions,
        ) -> Result<Transcript> {
            Ok(Transcript {
                text: "hello world".into(),
                language: Some("en".into()),
                duration_seconds: audio.duration_seconds(),
                processing_seconds: 0.025,
                segments: Vec::new(),
            })
        }
    }

    #[test]
    fn scores_character_word_and_mixed_error_rates() {
        let cer = score(
            EvaluationMetric::CharacterErrorRate,
            "你好，世界！",
            "你好世",
        )
        .unwrap();
        assert_eq!(
            cer,
            Score {
                edits: 1,
                reference_units: 4
            }
        );

        let wer = score(
            EvaluationMetric::WordErrorRate,
            "Hello, brave world!",
            "hello world",
        )
        .unwrap();
        assert_eq!(
            wer,
            Score {
                edits: 1,
                reference_units: 3
            }
        );

        let mer = score(EvaluationMetric::MixedErrorRate, "你好 world", "你 world").unwrap();
        assert_eq!(
            mer,
            Score {
                edits: 1,
                reference_units: 3
            }
        );
    }

    #[test]
    fn normalizes_width_case_and_punctuation() {
        assert_eq!(character_units("ＡＢ，你 好！"), ["a", "b", "你", "好"]);
        assert_eq!(word_units("Hello—WORLD 42"), ["hello", "world", "42"]);
        assert_eq!(
            mixed_units("你好，Rust ２０２６"),
            ["你", "好", "rust", "2026"]
        );
    }

    #[test]
    fn selects_metric_from_reference_and_language() {
        assert_eq!(
            select_metric("hello world", Some("en")),
            EvaluationMetric::WordErrorRate
        );
        assert_eq!(
            select_metric("你好世界", Some("zh")),
            EvaluationMetric::CharacterErrorRate
        );
        assert_eq!(
            select_metric("你好 world", Some("zh")),
            EvaluationMetric::MixedErrorRate
        );
    }

    #[test]
    fn rejects_duplicate_manifest_ids() {
        let directory = tempfile::tempdir().unwrap();
        let manifest = directory.path().join("evaluation.jsonl");
        std::fs::write(
            &manifest,
            concat!(
                r#"{"id":"same","audio":"a.wav","reference":"你好"}"#,
                "\n",
                r#"{"id":"same","audio":"b.wav","reference":"hello"}"#,
                "\n"
            ),
        )
        .unwrap();
        let error = load_manifest(&manifest).unwrap_err().to_string();
        assert!(error.contains("repeats id"), "{error}");
    }

    #[test]
    fn evaluates_relative_audio_and_builds_report() {
        let directory = tempfile::tempdir().unwrap();
        let audio_path = directory.path().join("sample.wav");
        let mut writer = hound::WavWriter::create(
            &audio_path,
            hound::WavSpec {
                channels: 1,
                sample_rate: EVALUATION_SAMPLE_RATE,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )
        .unwrap();
        for _ in 0..EVALUATION_SAMPLE_RATE {
            writer.write_sample(0_i16).unwrap();
        }
        writer.finalize().unwrap();

        let manifest = directory.path().join("evaluation.jsonl");
        std::fs::write(
            &manifest,
            r#"{"id":"en-1","audio":"sample.wav","reference":"Hello brave world","language":"en"}
"#,
        )
        .unwrap();
        let report = evaluate_manifest(&mut MockBackend, &manifest).unwrap();

        assert_eq!(report.schema_version, REPORT_SCHEMA_VERSION);
        assert_eq!(report.sample_count, 1);
        assert_eq!(report.audio_seconds, 1.0);
        assert_eq!(report.samples[0].edits, 1);
        assert_eq!(report.samples[0].reference_units, 3);
        assert_eq!(report.metrics["wer"].micro_error_rate, 1.0 / 3.0);
        assert_eq!(report.language_detection.unwrap().accuracy, 1.0);
    }
}
