use crate::{AudioBuffer, AudireError, Result};
use std::{io::Cursor, path::Path};

/// Decode a WAV file, mix all channels to mono, and resample it when requested.
pub fn decode_audio_file(path: impl AsRef<Path>, target_sample_rate: u32) -> Result<AudioBuffer> {
    if target_sample_rate == 0 {
        return Err(AudireError::InvalidSampleRate);
    }
    let reader = hound::WavReader::open(path.as_ref()).map_err(audio_error)?;
    decode_wav(reader, target_sample_rate)
}

/// Decode WAV bytes, mix all channels to mono, and resample them when requested.
pub fn decode_wav_bytes(bytes: &[u8], target_sample_rate: u32) -> Result<AudioBuffer> {
    if target_sample_rate == 0 {
        return Err(AudireError::InvalidSampleRate);
    }
    let reader = hound::WavReader::new(Cursor::new(bytes)).map_err(audio_error)?;
    decode_wav(reader, target_sample_rate)
}

fn decode_wav<R: std::io::Read>(
    mut reader: hound::WavReader<R>,
    target_sample_rate: u32,
) -> Result<AudioBuffer> {
    let spec = reader.spec();
    if spec.channels == 0 || spec.sample_rate == 0 {
        return Err(AudireError::Audio("invalid WAV stream metadata".into()));
    }

    let interleaved = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .map(|sample| sample.map(|value| value.clamp(-1.0, 1.0)))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(audio_error)?,
        hound::SampleFormat::Int => {
            let scale = (1_u64 << spec.bits_per_sample.saturating_sub(1)) as f32;
            reader
                .samples::<i32>()
                .map(|sample| sample.map(|value| (value as f32 / scale).clamp(-1.0, 1.0)))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(audio_error)?
        }
    };
    let mono = mix_to_mono(&interleaved, spec.channels as usize);
    let samples = resample_linear(&mono, spec.sample_rate, target_sample_rate);
    AudioBuffer::new(samples, target_sample_rate)
}

fn mix_to_mono(interleaved: &[f32], channels: usize) -> Vec<f32> {
    interleaved
        .chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect()
}

fn resample_linear(samples: &[f32], source_rate: u32, target_rate: u32) -> Vec<f32> {
    if source_rate == target_rate || samples.len() < 2 {
        return samples.to_vec();
    }
    let output_len = (samples.len() as u64 * target_rate as u64 / source_rate as u64) as usize;
    let ratio = source_rate as f64 / target_rate as f64;
    (0..output_len)
        .map(|index| {
            let position = index as f64 * ratio;
            let left = position.floor() as usize;
            let right = usize::min(left + 1, samples.len() - 1);
            let fraction = (position - left as f64) as f32;
            samples[left] * (1.0 - fraction) + samples[right] * fraction
        })
        .collect()
}

fn audio_error(error: impl std::fmt::Display) -> AudireError {
    AudireError::Audio(error.to_string())
}

/// Slaney-normalized mel filters used by Whisper-family feature extractors.
pub(crate) fn mel_filter_bank(num_mel_bins: usize, n_fft: usize, sample_rate: u32) -> Vec<f32> {
    let frequencies = (0..=n_fft / 2)
        .map(|index| index as f64 * sample_rate as f64 / n_fft as f64)
        .collect::<Vec<_>>();
    let max_mel = hz_to_mel(sample_rate as f64 / 2.0);
    let mel_points = (0..num_mel_bins + 2)
        .map(|index| mel_to_hz(max_mel * index as f64 / (num_mel_bins + 1) as f64))
        .collect::<Vec<_>>();
    let mut filters = Vec::with_capacity(num_mel_bins * frequencies.len());
    for band in 0..num_mel_bins {
        let lower = mel_points[band];
        let center = mel_points[band + 1];
        let upper = mel_points[band + 2];
        let normalization = 2.0 / (upper - lower);
        filters.extend(
            frequencies
                .iter()
                .map(|frequency| {
                    let rising = (frequency - lower) / (center - lower);
                    let falling = (upper - frequency) / (upper - center);
                    normalization * rising.min(falling).max(0.0)
                })
                .map(|value| value as f32),
        );
    }
    filters
}

fn hz_to_mel(frequency: f64) -> f64 {
    const LINEAR_FREQUENCY_SPACING: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    const LOG_STEP: f64 = 0.068_751_777_420_949_12;
    if frequency >= MIN_LOG_HZ {
        MIN_LOG_MEL + (frequency / MIN_LOG_HZ).ln() / LOG_STEP
    } else {
        frequency / LINEAR_FREQUENCY_SPACING
    }
}

fn mel_to_hz(mel: f64) -> f64 {
    const LINEAR_FREQUENCY_SPACING: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    const LOG_STEP: f64 = 0.068_751_777_420_949_12;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (LOG_STEP * (mel - MIN_LOG_MEL)).exp()
    } else {
        LINEAR_FREQUENCY_SPACING * mel
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixes_channels_and_resamples() {
        assert_eq!(mix_to_mono(&[1.0, -1.0, 0.5, 0.5], 2), [0.0, 0.5]);
        assert_eq!(resample_linear(&[0.0, 1.0], 2, 4), [0.0, 0.5, 1.0, 1.0]);
    }

    #[test]
    fn decodes_stereo_integer_wav() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 8_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::new(file.reopen().unwrap(), spec).unwrap();
        for sample in [16_384_i16, -16_384, 8_192, 8_192] {
            writer.write_sample(sample).unwrap();
        }
        writer.finalize().unwrap();

        let audio = decode_audio_file(file.path(), 16_000).unwrap();
        assert_eq!(audio.sample_rate(), 16_000);
        assert_eq!(audio.samples(), [0.0, 0.125, 0.25, 0.25]);
    }

    #[test]
    fn decodes_wav_from_memory() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::new(file.reopen().unwrap(), spec).unwrap();
        writer.write_sample(16_384_i16).unwrap();
        writer.finalize().unwrap();

        let bytes = std::fs::read(file.path()).unwrap();
        let audio = decode_wav_bytes(&bytes, 16_000).unwrap();
        assert_eq!(audio.samples(), [0.5]);
    }
}
