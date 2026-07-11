//! Native Qwen3-ASR waveform features and audio encoder.

use super::{feature_output_length, AudioConfig, SAMPLE_RATE};
use crate::{AudireError, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::{
    conv2d, layer_norm, linear, linear_no_bias, Conv2d, Conv2dConfig, LayerNorm, Linear, VarBuilder,
};
use rustfft::{num_complex::Complex32, Fft, FftPlanner};
use std::sync::{Arc, OnceLock};

#[cfg(feature = "cuda")]
use std::collections::HashMap;

const N_FFT: usize = 400;
const HOP_LENGTH: usize = 160;
const MEL_BINS: usize = 128;

#[cfg(feature = "cuda")]
struct AudioEncoderGraph {
    input: Tensor,
    output: Tensor,
    graph: cudarc::driver::CudaGraph,
}

// Qwen3AsrBackend owns and mutates graph state serially through `&mut self`.
// Moving that owner between worker threads is safe; concurrent graph access is not exposed.
#[cfg(feature = "cuda")]
unsafe impl Send for AudioEncoderGraph {}

struct SparseMelFilter {
    start: usize,
    weights: Vec<f32>,
}

fn hann_window() -> &'static [f32] {
    static WINDOW: OnceLock<Vec<f32>> = OnceLock::new();
    WINDOW.get_or_init(|| {
        (0..N_FFT)
            .map(|index| {
                0.5 * (1.0 - (2.0 * std::f32::consts::PI * index as f32 / N_FFT as f32).cos())
            })
            .collect()
    })
}

fn mel_filters() -> &'static [SparseMelFilter] {
    static FILTERS: OnceLock<Vec<SparseMelFilter>> = OnceLock::new();
    FILTERS.get_or_init(|| {
        let width = N_FFT / 2 + 1;
        crate::audio::mel_filter_bank(MEL_BINS, N_FFT, SAMPLE_RATE)
            .chunks_exact(width)
            .map(|filter| {
                let start = filter.iter().position(|weight| *weight != 0.0).unwrap_or(0);
                let end = filter
                    .iter()
                    .rposition(|weight| *weight != 0.0)
                    .map_or(start, |index| index + 1);
                SparseMelFilter {
                    start,
                    weights: filter[start..end].to_vec(),
                }
            })
            .collect()
    })
}

fn forward_fft() -> &'static Arc<dyn Fft<f32>> {
    static FFT: OnceLock<Arc<dyn Fft<f32>>> = OnceLock::new();
    FFT.get_or_init(|| FftPlanner::<f32>::new().plan_fft_forward(N_FFT))
}

/// Compute the unpadded WhisperFeatureExtractor representation used by Qwen3-ASR.
pub fn log_mel_spectrogram(samples: &[f32]) -> Result<Vec<f32>> {
    if samples.len() < N_FFT / 2 + 1 {
        return Err(AudireError::Audio(
            "Qwen3-ASR audio must contain at least 201 samples".into(),
        ));
    }
    let padding = N_FFT / 2;
    let mut padded = Vec::with_capacity(samples.len() + N_FFT);
    for index in (1..=padding).rev() {
        padded.push(samples[index]);
    }
    padded.extend_from_slice(samples);
    for index in 0..padding {
        padded.push(samples[samples.len() - 2 - index]);
    }

    let frame_count = samples.len() / HOP_LENGTH;
    if frame_count == 0 {
        return Err(AudireError::Audio(
            "Qwen3-ASR audio is too short to produce a feature frame".into(),
        ));
    }
    let filters = mel_filters();
    let window = hann_window();
    let fft = forward_fft();
    let mut buffer = vec![Complex32::default(); N_FFT];
    let mut mel = vec![0.0_f32; MEL_BINS * frame_count];
    let mut global_max = f32::NEG_INFINITY;

    for frame in 0..frame_count {
        let offset = frame * HOP_LENGTH;
        for index in 0..N_FFT {
            buffer[index] = Complex32::new(padded[offset + index] * window[index], 0.0);
        }
        fft.process(&mut buffer);
        for (band, filter) in filters.iter().enumerate() {
            let energy = buffer[filter.start..filter.start + filter.weights.len()]
                .iter()
                .zip(&filter.weights)
                .map(|(value, weight)| value.norm_sqr() * weight)
                .sum::<f32>()
                .max(1e-10);
            let value = energy.log10();
            mel[band * frame_count + frame] = value;
            global_max = global_max.max(value);
        }
    }
    let minimum = global_max - 8.0;
    for value in &mut mel {
        *value = (value.max(minimum) + 4.0) / 4.0;
    }
    Ok(mel)
}

pub fn mel_frame_count(samples: &[f32]) -> usize {
    samples.len() / HOP_LENGTH
}

pub struct AudioEncoder {
    config: AudioConfig,
    conv1: Conv2d,
    conv2: Conv2d,
    conv3: Conv2d,
    conv_out: Linear,
    layers: Vec<EncoderLayer>,
    post_norm: LayerNorm,
    projection1: Linear,
    projection2: Linear,
    positions: Vec<Tensor>,
    #[cfg(feature = "cuda")]
    device: Device,
    dtype: DType,
    #[cfg(feature = "cuda")]
    cuda_graph: bool,
    #[cfg(feature = "cuda")]
    graphs: HashMap<usize, AudioEncoderGraph>,
}

impl AudioEncoder {
    pub fn load(
        config: AudioConfig,
        vb: VarBuilder,
        cuda_graph: bool,
    ) -> candle_core::Result<Self> {
        #[cfg(not(feature = "cuda"))]
        let _ = cuda_graph;
        let conv_config = Conv2dConfig {
            padding: 1,
            stride: 2,
            ..Default::default()
        };
        let hidden = config.downsample_hidden_size;
        let frequency_after_conv = config.num_mel_bins.div_ceil(2).div_ceil(2).div_ceil(2);
        let max_chunk_tokens = feature_output_length(config.n_window * 2);
        let positions = (1..=max_chunk_tokens)
            .map(|length| {
                sinusoidal_positions(length, config.d_model, vb.device())?.to_dtype(vb.dtype())
            })
            .collect::<candle_core::Result<Vec<_>>>()?;
        let layers = (0..config.encoder_layers)
            .map(|index| EncoderLayer::load(&config, vb.pp("layers").pp(index)))
            .collect::<candle_core::Result<Vec<_>>>()?;
        Ok(Self {
            conv1: conv2d(1, hidden, 3, conv_config, vb.pp("conv2d1"))?,
            conv2: conv2d(hidden, hidden, 3, conv_config, vb.pp("conv2d2"))?,
            conv3: conv2d(hidden, hidden, 3, conv_config, vb.pp("conv2d3"))?,
            conv_out: linear_no_bias(
                hidden * frequency_after_conv,
                config.d_model,
                vb.pp("conv_out"),
            )?,
            post_norm: layer_norm(config.d_model, config.layer_norm_eps, vb.pp("ln_post"))?,
            projection1: linear(config.d_model, config.d_model, vb.pp("proj1"))?,
            projection2: linear(config.d_model, config.output_dim, vb.pp("proj2"))?,
            positions,
            #[cfg(feature = "cuda")]
            device: vb.device().clone(),
            dtype: vb.dtype(),
            #[cfg(feature = "cuda")]
            cuda_graph,
            #[cfg(feature = "cuda")]
            graphs: HashMap::new(),
            config,
            layers,
        })
    }

    /// Encode one `[mel_bins, frames]` spectrogram into decoder-width embeddings.
    pub fn forward(&mut self, mel: &Tensor) -> candle_core::Result<Tensor> {
        #[cfg(feature = "cuda")]
        if self.cuda_graph && self.device.is_cuda() {
            return self.forward_cuda_graph(mel);
        }
        self.forward_eager(mel)
    }

    fn forward_eager(&self, mel: &Tensor) -> candle_core::Result<Tensor> {
        let (mel_bins, frames) = mel.dims2()?;
        if mel_bins != self.config.num_mel_bins {
            candle_core::bail!(
                "expected {} mel bins, got {mel_bins}",
                self.config.num_mel_bins
            )
        }
        let chunk_frames = self.config.n_window * 2;
        let mel = mel.to_dtype(self.dtype)?;
        let mut chunks = Vec::new();
        for offset in (0..frames).step_by(chunk_frames) {
            let length = usize::min(chunk_frames, frames - offset);
            let input = mel.narrow(1, offset, length)?.unsqueeze(0)?.unsqueeze(0)?;
            let hidden = input
                .apply(&self.conv1)?
                .gelu()?
                .apply(&self.conv2)?
                .gelu()?
                .apply(&self.conv3)?
                .gelu()?;
            let (batch, channels, frequency, time) = hidden.dims4()?;
            let hidden = hidden
                .permute((0, 3, 1, 2))?
                .contiguous()?
                .reshape((batch, time, channels * frequency))?
                .apply(&self.conv_out)?;
            let positions = self
                .positions
                .get(time.saturating_sub(1))
                .ok_or_else(|| {
                    candle_core::Error::Msg(format!(
                        "audio chunk produced unsupported position length {time}"
                    ))
                })?
                .clone()
                .unsqueeze(0)?;
            chunks.push(hidden.broadcast_add(&positions)?.squeeze(0)?);
        }
        let chunk_refs = chunks.iter().collect::<Vec<_>>();
        let mut hidden = Tensor::cat(&chunk_refs, 0)?;
        let full_chunk_tokens = feature_output_length(chunk_frames);
        let window = full_chunk_tokens * (self.config.n_window_infer / chunk_frames);
        for layer in &self.layers {
            hidden = layer.forward(&hidden, window)?;
        }
        hidden
            .apply(&self.post_norm)?
            .apply(&self.projection1)?
            .gelu()?
            .apply(&self.projection2)
    }

    #[cfg(feature = "cuda")]
    fn forward_cuda_graph(&mut self, mel: &Tensor) -> candle_core::Result<Tensor> {
        let frames = mel.dim(1)?;
        if let Some(captured) = self.graphs.get(&frames) {
            captured.input.slice_set(mel, 0, 0)?;
            captured
                .graph
                .launch()
                .map_err(|error| cuda_graph_error("replay launch", error))?;
            return Ok(captured.output.clone());
        }

        let input = Tensor::zeros(mel.shape(), mel.dtype(), &self.device)?;
        input.slice_set(mel, 0, 0)?;
        let cuda = self.device.as_cuda_device()?;
        let stream = cuda.cuda_stream();
        let _htod_guard = cuda.enable_cuda_graph_htod_cache();
        // Materialize lazy CUDA modules and allocator state before capture.
        let warmup = self.forward_eager(&input)?;
        self.device.synchronize()?;
        drop(warmup);

        stream
            .begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode_enum::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
            .map_err(|error| cuda_graph_error("begin capture", error))?;
        let output = self.forward_eager(&input);
        let graph = stream.end_capture(
            cudarc::driver::sys::CUgraphInstantiate_flags_enum::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        let output = output?;
        let graph = graph
            .map_err(|error| cuda_graph_error("end capture/instantiate", error))?
            .ok_or_else(|| {
                candle_core::Error::Msg("CUDA graph capture returned no graph".into())
            })?;
        graph
            .launch()
            .map_err(|error| cuda_graph_error("initial launch", error))?;
        self.device.synchronize()?;
        let result = output.clone();
        self.graphs.insert(
            frames,
            AudioEncoderGraph {
                input,
                output,
                graph,
            },
        );
        Ok(result)
    }
}

#[cfg(feature = "cuda")]
fn cuda_graph_error(stage: &str, error: cudarc::driver::DriverError) -> candle_core::Error {
    candle_core::Error::Msg(format!("CUDA graph {stage} error: {error}"))
}

struct EncoderLayer {
    attention_norm: LayerNorm,
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    final_norm: LayerNorm,
    feed_forward1: Linear,
    feed_forward2: Linear,
    heads: usize,
    head_dim: usize,
}

impl EncoderLayer {
    fn load(config: &AudioConfig, vb: VarBuilder) -> candle_core::Result<Self> {
        let attention = vb.pp("self_attn");
        Ok(Self {
            attention_norm: layer_norm(
                config.d_model,
                config.layer_norm_eps,
                vb.pp("self_attn_layer_norm"),
            )?,
            query: linear(config.d_model, config.d_model, attention.pp("q_proj"))?,
            key: linear(config.d_model, config.d_model, attention.pp("k_proj"))?,
            value: linear(config.d_model, config.d_model, attention.pp("v_proj"))?,
            output: linear(config.d_model, config.d_model, attention.pp("out_proj"))?,
            final_norm: layer_norm(
                config.d_model,
                config.layer_norm_eps,
                vb.pp("final_layer_norm"),
            )?,
            feed_forward1: linear(config.d_model, config.encoder_ffn_dim, vb.pp("fc1"))?,
            feed_forward2: linear(config.encoder_ffn_dim, config.d_model, vb.pp("fc2"))?,
            heads: config.encoder_attention_heads,
            head_dim: config.d_model / config.encoder_attention_heads,
        })
    }

    fn forward(&self, input: &Tensor, window: usize) -> candle_core::Result<Tensor> {
        let sequence = input.dim(0)?;
        let normalized = input.apply(&self.attention_norm)?;
        let mut attended = Vec::new();
        for offset in (0..sequence).step_by(window) {
            let length = usize::min(window, sequence - offset);
            let hidden = normalized.narrow(0, offset, length)?;
            let query = hidden
                .apply(&self.query)?
                .reshape((length, self.heads, self.head_dim))?
                .transpose(0, 1)?
                .contiguous()?;
            let key = hidden
                .apply(&self.key)?
                .reshape((length, self.heads, self.head_dim))?
                .transpose(0, 1)?
                .contiguous()?;
            let value = hidden
                .apply(&self.value)?
                .reshape((length, self.heads, self.head_dim))?
                .transpose(0, 1)?
                .contiguous()?;
            let weights = (query.matmul(&key.transpose(1, 2)?)? / (self.head_dim as f64).sqrt())?;
            let weights = candle_nn::ops::softmax_last_dim(&weights)?;
            attended.push(
                weights
                    .matmul(&value)?
                    .transpose(0, 1)?
                    .contiguous()?
                    .reshape((length, self.heads * self.head_dim))?,
            );
        }
        let attended_refs = attended.iter().collect::<Vec<_>>();
        let attended = Tensor::cat(&attended_refs, 0)?.apply(&self.output)?;
        let hidden = (input + attended)?;
        let feed_forward = hidden
            .apply(&self.final_norm)?
            .apply(&self.feed_forward1)?
            .gelu()?
            .apply(&self.feed_forward2)?;
        hidden + feed_forward
    }
}

fn sinusoidal_positions(
    length: usize,
    channels: usize,
    device: &Device,
) -> candle_core::Result<Tensor> {
    if !channels.is_multiple_of(2) {
        candle_core::bail!("sinusoidal position channels must be even")
    }
    let increment = 10_000_f32.ln() / (channels / 2 - 1) as f32;
    let inverse = (0..channels / 2)
        .map(|index| (-increment * index as f32).exp())
        .collect::<Vec<_>>();
    let mut values = Vec::with_capacity(length * channels);
    for position in 0..length {
        values.extend(inverse.iter().map(|scale| (position as f32 * scale).sin()));
        values.extend(inverse.iter().map(|scale| (position as f32 * scale).cos()));
    }
    Tensor::from_vec(values, (length, channels), device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_nn::VarMap;

    #[test]
    fn mel_features_have_expected_shape_and_range() {
        let samples = vec![0.0_f32; SAMPLE_RATE as usize];
        let mel = log_mel_spectrogram(&samples).unwrap();
        assert_eq!(mel_frame_count(&samples), 100);
        assert_eq!(mel.len(), MEL_BINS * 100);
        assert!(mel.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn sparse_mel_filters_match_dense_bank() {
        let dense = crate::audio::mel_filter_bank(MEL_BINS, N_FFT, SAMPLE_RATE);
        let width = N_FFT / 2 + 1;
        for (band, sparse) in mel_filters().iter().enumerate() {
            let mut restored = vec![0.0_f32; width];
            restored[sparse.start..sparse.start + sparse.weights.len()]
                .copy_from_slice(&sparse.weights);
            assert_eq!(restored, dense[band * width..(band + 1) * width]);
        }
    }

    #[test]
    fn small_audio_encoder_preserves_official_downsampling() {
        let config = AudioConfig {
            num_mel_bins: 8,
            d_model: 8,
            encoder_layers: 1,
            encoder_attention_heads: 2,
            encoder_ffn_dim: 16,
            output_dim: 12,
            n_window: 50,
            n_window_infer: 800,
            downsample_hidden_size: 2,
            layer_norm_eps: 1e-5,
        };
        let variables = VarMap::new();
        let vb = VarBuilder::from_varmap(&variables, DType::F32, &Device::Cpu);
        let mut encoder = AudioEncoder::load(config, vb, false).unwrap();
        let mel = Tensor::zeros((8, 100), DType::F32, &Device::Cpu).unwrap();
        let output = encoder.forward(&mel).unwrap();
        assert_eq!(output.dims(), [13, 12]);
    }
}
