//! Qwen3 text decoder with an embedding-prefill entry point for audio tokens.

use super::TextConfig;
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{linear_no_bias, rms_norm, Embedding, Linear, RmsNorm, VarBuilder};
use std::{sync::Arc, time::Instant};

#[cfg(feature = "cuda")]
use std::collections::HashMap;

const KV_CACHE_DECODE_RESERVE: usize = 128;

#[cfg(feature = "cuda")]
struct DecoderGraph {
    input: Tensor,
    output: Tensor,
    graph: cudarc::driver::CudaGraph,
}

// Decoder graph access is serialized by Qwen3AsrBackend's `&mut self` API.
#[cfg(feature = "cuda")]
unsafe impl Send for DecoderGraph {}

#[derive(Default)]
struct ReusableCache {
    data: Option<Tensor>,
    length: usize,
    capacity: usize,
}

impl ReusableCache {
    fn reset(&mut self, capacity: usize) {
        self.length = 0;
        if capacity > self.capacity {
            self.data = None;
            self.capacity = capacity;
        }
    }

    fn append(&mut self, value: &Tensor, dim: usize) -> candle_core::Result<Tensor> {
        let added = value.dim(dim)?;
        let required = self.length.saturating_add(added);
        if self.data.is_none() {
            let mut shape = value.dims().to_vec();
            self.capacity = self.capacity.max(required);
            shape[dim] = self.capacity;
            self.data = Some(Tensor::zeros(shape, value.dtype(), value.device())?);
        } else if required > self.capacity {
            let added_capacity = (required - self.capacity).max(KV_CACHE_DECODE_RESERVE);
            let mut shape = value.dims().to_vec();
            shape[dim] = added_capacity;
            let extension = Tensor::zeros(shape, value.dtype(), value.device())?;
            self.data = Some(Tensor::cat(
                &[self.data.as_ref().expect("cache exists"), &extension],
                dim,
            )?);
            self.capacity += added_capacity;
        }
        let data = self.data.as_ref().expect("cache was allocated");
        data.slice_set(value, dim, self.length)?;
        self.length = required;
        data.narrow(dim, 0, self.length)
    }

    #[cfg(feature = "cuda")]
    fn advance_to(&mut self, length: usize) -> candle_core::Result<()> {
        if length > self.capacity || self.data.is_none() {
            candle_core::bail!(
                "cannot advance graph KV cache to {length} with capacity {}",
                self.capacity
            )
        }
        self.length = length;
        Ok(())
    }
}

#[derive(Default)]
struct ReusableKvCache {
    key: ReusableCache,
    value: ReusableCache,
}

impl ReusableKvCache {
    fn reset(&mut self, capacity: usize) {
        self.key.reset(capacity);
        self.value.reset(capacity);
    }

    fn length(&self) -> usize {
        self.key.length
    }

    fn append(&mut self, key: &Tensor, value: &Tensor) -> candle_core::Result<(Tensor, Tensor)> {
        Ok((self.key.append(key, 2)?, self.value.append(value, 2)?))
    }

    #[cfg(feature = "cuda")]
    fn advance_to(&mut self, length: usize) -> candle_core::Result<()> {
        self.key.advance_to(length)?;
        self.value.advance_to(length)
    }
}

pub(crate) struct Decoder {
    embeddings: Embedding,
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    lm_head: Linear,
    device: Device,
    dtype: DType,
    cuda_graph: bool,
    graph_warmed: bool,
    graph_request: bool,
    graph_prompt_length: usize,
    #[cfg(feature = "cuda")]
    graph_max_tokens: usize,
    cache_capacity: usize,
    breakdown_enabled: bool,
    breakdown_layers_seconds: f64,
    breakdown_lm_head_seconds: f64,
    breakdown_attention_seconds: f64,
    breakdown_mlp_seconds: f64,
    #[cfg(feature = "cuda")]
    graphs: HashMap<usize, DecoderGraph>,
}

impl Decoder {
    pub(crate) fn load(
        config: &TextConfig,
        vb: VarBuilder,
        cuda_graph: bool,
        graph_max_tokens: usize,
    ) -> candle_core::Result<Self> {
        #[cfg(not(feature = "cuda"))]
        let _ = graph_max_tokens;
        let embeddings = candle_nn::embedding(
            config.vocab_size,
            config.hidden_size,
            vb.pp("model.embed_tokens"),
        )?;
        let rotary = Arc::new(RotaryEmbedding::new(config, vb.dtype(), vb.device())?);
        let layers = (0..config.num_hidden_layers)
            .map(|index| {
                DecoderLayer::load(config, rotary.clone(), vb.pp("model.layers").pp(index))
            })
            .collect::<candle_core::Result<Vec<_>>>()?;
        let lm_head = if config.tie_word_embeddings {
            Linear::new(embeddings.embeddings().clone(), None)
        } else {
            linear_no_bias(config.hidden_size, config.vocab_size, vb.pp("lm_head"))?
        };
        Ok(Self {
            embeddings,
            layers,
            norm: rms_norm(config.hidden_size, config.rms_norm_eps, vb.pp("model.norm"))?,
            lm_head,
            device: vb.device().clone(),
            dtype: vb.dtype(),
            cuda_graph,
            graph_warmed: false,
            graph_request: false,
            graph_prompt_length: 0,
            #[cfg(feature = "cuda")]
            graph_max_tokens,
            cache_capacity: 0,
            breakdown_enabled: std::env::var_os("AUDIRE_DECODER_BREAKDOWN").is_some(),
            breakdown_layers_seconds: 0.0,
            breakdown_lm_head_seconds: 0.0,
            breakdown_attention_seconds: 0.0,
            breakdown_mlp_seconds: 0.0,
            #[cfg(feature = "cuda")]
            graphs: HashMap::new(),
        })
    }

    pub(crate) fn embed(&self, token_ids: &Tensor) -> candle_core::Result<Tensor> {
        self.embeddings.forward(token_ids)
    }

    pub(crate) fn prefill(
        &mut self,
        embeddings: &Tensor,
        max_new_tokens: usize,
    ) -> candle_core::Result<Tensor> {
        self.breakdown_layers_seconds = 0.0;
        self.breakdown_lm_head_seconds = 0.0;
        self.breakdown_attention_seconds = 0.0;
        self.breakdown_mlp_seconds = 0.0;
        let prompt_length = embeddings.dim(1)?;
        let capacity = prompt_length.saturating_add(max_new_tokens.min(KV_CACHE_DECODE_RESERVE));
        if capacity > self.cache_capacity {
            self.cache_capacity = capacity;
            #[cfg(feature = "cuda")]
            self.graphs.clear();
            self.graph_warmed = false;
        }
        self.graph_request = self.cuda_graph
            && !self.breakdown_enabled
            && self.device.is_cuda()
            && self.graph_warmed;
        self.graph_prompt_length = prompt_length;
        self.graph_warmed = self.cuda_graph && !self.breakdown_enabled && self.device.is_cuda();
        self.reset_cache(capacity);
        self.forward_embeddings(embeddings, 0)
    }

    pub(crate) fn decode_token(
        &mut self,
        token: &Tensor,
        offset: usize,
    ) -> candle_core::Result<Tensor> {
        #[cfg(feature = "cuda")]
        if self.graph_request
            && offset.saturating_sub(self.graph_prompt_length) < self.graph_max_tokens
        {
            return self.decode_token_cuda_graph(token, offset);
        }
        #[cfg(feature = "cuda")]
        if self.cuda_graph && self.device.is_cuda() {
            let cuda = self.device.as_cuda_device()?;
            let _guard = cuda.enable_cuda_graph_htod_cache();
            let embeddings = self.embed(token)?;
            return self.forward_embeddings(&embeddings, offset);
        }
        let embeddings = self.embed(token)?;
        self.forward_embeddings(&embeddings, offset)
    }

    #[cfg(feature = "cuda")]
    fn decode_token_cuda_graph(
        &mut self,
        token: &Tensor,
        offset: usize,
    ) -> candle_core::Result<Tensor> {
        if let Some(captured) = self.graphs.get(&offset) {
            captured.input.slice_set(token, 0, 0)?;
            captured
                .graph
                .launch()
                .map_err(|error| decoder_graph_error("replay launch", error))?;
            let output = captured.output.clone();
            self.advance_cache(offset + 1)?;
            return Ok(output);
        }

        let input = Tensor::zeros(token.shape(), token.dtype(), &self.device)?;
        input.slice_set(token, 0, 0)?;
        let device = self.device.clone();
        let cuda = device.as_cuda_device()?;
        let stream = cuda.cuda_stream();
        let _guard = cuda.enable_cuda_graph_htod_cache();
        stream
            .begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode_enum::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
            .map_err(|error| decoder_graph_error("begin capture", error))?;
        let output = self
            .embed(&input)
            .and_then(|embeddings| self.forward_embeddings(&embeddings, offset));
        let graph = stream.end_capture(
            cudarc::driver::sys::CUgraphInstantiate_flags_enum::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        let output = output?;
        let graph = graph
            .map_err(|error| decoder_graph_error("end capture/instantiate", error))?
            .ok_or_else(|| candle_core::Error::Msg("decoder CUDA graph was empty".into()))?;
        graph
            .launch()
            .map_err(|error| decoder_graph_error("initial launch", error))?;
        let result = output.clone();
        self.graphs.insert(
            offset,
            DecoderGraph {
                input,
                output,
                graph,
            },
        );
        Ok(result)
    }

    #[cfg(feature = "cuda")]
    fn advance_cache(&mut self, length: usize) -> candle_core::Result<()> {
        for layer in &mut self.layers {
            layer.attention.cache.advance_to(length)?;
        }
        Ok(())
    }

    fn forward_embeddings(
        &mut self,
        embeddings: &Tensor,
        offset: usize,
    ) -> candle_core::Result<Tensor> {
        let (batch, length, _) = embeddings.dims3()?;
        let mask = (length > 1)
            .then(|| causal_mask(batch, length, offset, self.dtype, &self.device))
            .transpose()?;
        let mut hidden = embeddings.clone();
        let layers_started = self.breakdown_start()?;
        let breakdown_device = self.breakdown_enabled.then(|| self.device.clone());
        for layer in &mut self.layers {
            let (next, attention_seconds, mlp_seconds) =
                layer.forward(&hidden, mask.as_ref(), offset, breakdown_device.as_ref())?;
            hidden = next;
            self.breakdown_attention_seconds += attention_seconds;
            self.breakdown_mlp_seconds += mlp_seconds;
        }
        if let Some(started) = layers_started {
            self.device.synchronize()?;
            self.breakdown_layers_seconds += started.elapsed().as_secs_f64();
        }
        let hidden = hidden.apply(&self.norm)?.narrow(1, length - 1, 1)?;
        let lm_head_started = self.breakdown_start()?;
        let logits = hidden.apply(&self.lm_head)?;
        if let Some(started) = lm_head_started {
            self.device.synchronize()?;
            self.breakdown_lm_head_seconds += started.elapsed().as_secs_f64();
        }
        Ok(logits)
    }

    fn breakdown_start(&self) -> candle_core::Result<Option<Instant>> {
        if self.breakdown_enabled {
            self.device.synchronize()?;
            Ok(Some(Instant::now()))
        } else {
            Ok(None)
        }
    }

    pub(crate) fn take_breakdown(&mut self) -> Option<(f64, f64, f64, f64)> {
        self.breakdown_enabled.then(|| {
            let result = (
                self.breakdown_layers_seconds,
                self.breakdown_lm_head_seconds,
                self.breakdown_attention_seconds,
                self.breakdown_mlp_seconds,
            );
            self.breakdown_layers_seconds = 0.0;
            self.breakdown_lm_head_seconds = 0.0;
            self.breakdown_attention_seconds = 0.0;
            self.breakdown_mlp_seconds = 0.0;
            result
        })
    }

    fn reset_cache(&mut self, capacity: usize) {
        for layer in &mut self.layers {
            layer.attention.cache.reset(capacity);
        }
    }
}

#[cfg(feature = "cuda")]
fn decoder_graph_error(stage: &str, error: cudarc::driver::DriverError) -> candle_core::Error {
    candle_core::Error::Msg(format!("decoder CUDA graph {stage} error: {error}"))
}

struct DecoderLayer {
    attention: Attention,
    mlp: Mlp,
    input_norm: RmsNorm,
    post_attention_norm: RmsNorm,
}

impl DecoderLayer {
    fn load(
        config: &TextConfig,
        rotary: Arc<RotaryEmbedding>,
        vb: VarBuilder,
    ) -> candle_core::Result<Self> {
        Ok(Self {
            attention: Attention::load(config, rotary, vb.pp("self_attn"))?,
            mlp: Mlp::load(config, vb.pp("mlp"))?,
            input_norm: rms_norm(
                config.hidden_size,
                config.rms_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            post_attention_norm: rms_norm(
                config.hidden_size,
                config.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
        })
    }

    fn forward(
        &mut self,
        input: &Tensor,
        mask: Option<&Tensor>,
        offset: usize,
        breakdown_device: Option<&Device>,
    ) -> candle_core::Result<(Tensor, f64, f64)> {
        if let Some(device) = breakdown_device {
            device.synchronize()?;
        }
        let attention_started = breakdown_device.map(|_| Instant::now());
        let attention = self
            .attention
            .forward(&input.apply(&self.input_norm)?, mask, offset)?;
        let hidden = (input + attention)?;
        let attention_seconds =
            if let (Some(device), Some(started)) = (breakdown_device, attention_started) {
                device.synchronize()?;
                started.elapsed().as_secs_f64()
            } else {
                0.0
            };
        let mlp_started = breakdown_device.map(|_| Instant::now());
        let mlp = self
            .mlp
            .forward(&hidden.apply(&self.post_attention_norm)?)?;
        let hidden = (hidden + mlp)?;
        let mlp_seconds = if let (Some(device), Some(started)) = (breakdown_device, mlp_started) {
            device.synchronize()?;
            started.elapsed().as_secs_f64()
        } else {
            0.0
        };
        Ok((hidden, attention_seconds, mlp_seconds))
    }
}

struct Mlp {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Mlp {
    fn load(config: &TextConfig, vb: VarBuilder) -> candle_core::Result<Self> {
        Ok(Self {
            gate: linear_no_bias(
                config.hidden_size,
                config.intermediate_size,
                vb.pp("gate_proj"),
            )?,
            up: linear_no_bias(
                config.hidden_size,
                config.intermediate_size,
                vb.pp("up_proj"),
            )?,
            down: linear_no_bias(
                config.intermediate_size,
                config.hidden_size,
                vb.pp("down_proj"),
            )?,
        })
    }

    fn forward(&self, input: &Tensor) -> candle_core::Result<Tensor> {
        let gate = input.apply(&self.gate)?.silu()?;
        let up = input.apply(&self.up)?;
        (gate * up)?.apply(&self.down)
    }
}

struct Attention {
    qkv: Linear,
    output: Linear,
    query_norm: RmsNorm,
    key_norm: RmsNorm,
    heads: usize,
    key_value_heads: usize,
    head_dim: usize,
    query_size: usize,
    key_value_size: usize,
    rotary: Arc<RotaryEmbedding>,
    cache: ReusableKvCache,
}

impl Attention {
    fn load(
        config: &TextConfig,
        rotary: Arc<RotaryEmbedding>,
        vb: VarBuilder,
    ) -> candle_core::Result<Self> {
        let query = linear_no_bias(
            config.hidden_size,
            config.num_attention_heads * config.head_dim,
            vb.pp("q_proj"),
        )?;
        let key = linear_no_bias(
            config.hidden_size,
            config.num_key_value_heads * config.head_dim,
            vb.pp("k_proj"),
        )?;
        let value = linear_no_bias(
            config.hidden_size,
            config.num_key_value_heads * config.head_dim,
            vb.pp("v_proj"),
        )?;
        let qkv = Linear::new(
            Tensor::cat(&[query.weight(), key.weight(), value.weight()], 0)?,
            None,
        );
        Ok(Self {
            qkv,
            output: linear_no_bias(
                config.num_attention_heads * config.head_dim,
                config.hidden_size,
                vb.pp("o_proj"),
            )?,
            query_norm: rms_norm(config.head_dim, config.rms_norm_eps, vb.pp("q_norm"))?,
            key_norm: rms_norm(config.head_dim, config.rms_norm_eps, vb.pp("k_norm"))?,
            heads: config.num_attention_heads,
            key_value_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            query_size: config.num_attention_heads * config.head_dim,
            key_value_size: config.num_key_value_heads * config.head_dim,
            rotary,
            cache: ReusableKvCache::default(),
        })
    }

    fn forward(
        &mut self,
        input: &Tensor,
        mask: Option<&Tensor>,
        offset: usize,
    ) -> candle_core::Result<Tensor> {
        let (batch, length, _) = input.dims3()?;
        let qkv = input.apply(&self.qkv)?;
        let query = qkv
            .narrow(2, 0, self.query_size)?
            .contiguous()?
            .reshape((batch, length, self.heads, self.head_dim))?
            .transpose(1, 2)?;
        let key = qkv
            .narrow(2, self.query_size, self.key_value_size)?
            .contiguous()?
            .reshape((batch, length, self.key_value_heads, self.head_dim))?
            .transpose(1, 2)?;
        let value = qkv
            .narrow(
                2,
                self.query_size + self.key_value_size,
                self.key_value_size,
            )?
            .contiguous()?
            .reshape((batch, length, self.key_value_heads, self.head_dim))?
            .transpose(1, 2)?;
        let query = query.flatten(0, 2)?.apply(&self.query_norm)?.reshape((
            batch,
            self.heads,
            length,
            self.head_dim,
        ))?;
        let key = key.flatten(0, 2)?.apply(&self.key_norm)?.reshape((
            batch,
            self.key_value_heads,
            length,
            self.head_dim,
        ))?;
        let (query, key) = self.rotary.apply(&query, &key, offset)?;
        if self.cache.length() != offset {
            candle_core::bail!(
                "decoder KV cache offset mismatch: expected {}, got {offset}",
                self.cache.length()
            )
        }
        let (key, value) = self
            .cache
            .append(&key.contiguous()?, &value.contiguous()?)?;
        let groups = self.heads / self.key_value_heads;
        let key = repeat_key_value(&key, groups)?;
        let value = repeat_key_value(&value, groups)?;
        let mut weights = (query.matmul(&key.transpose(2, 3)?)? / (self.head_dim as f64).sqrt())?;
        if let Some(mask) = mask {
            weights = weights.broadcast_add(mask)?;
        }
        let weights = candle_nn::ops::softmax_last_dim(&weights)?;
        weights
            .matmul(&value)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, length, self.heads * self.head_dim))?
            .apply(&self.output)
    }
}

fn repeat_key_value(input: &Tensor, repeats: usize) -> candle_core::Result<Tensor> {
    if repeats == 1 {
        return Ok(input.clone());
    }
    let (batch, heads, sequence, dimension) = input.dims4()?;
    Tensor::cat(&vec![input; repeats], 2)?.reshape((batch, heads * repeats, sequence, dimension))
}

struct RotaryEmbedding {
    sine: Tensor,
    cosine: Tensor,
}

impl RotaryEmbedding {
    fn new(config: &TextConfig, dtype: DType, device: &Device) -> candle_core::Result<Self> {
        let inverse = (0..config.head_dim)
            .step_by(2)
            .map(|index| {
                1.0_f32
                    / config
                        .rope_theta
                        .powf(index as f64 / config.head_dim as f64) as f32
            })
            .collect::<Vec<_>>();
        let inverse = Tensor::from_vec(inverse, (1, config.head_dim / 2), device)?;
        let positions = Tensor::arange(0_u32, config.max_position_embeddings as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((config.max_position_embeddings, 1))?;
        let angles = positions.matmul(&inverse)?;
        Ok(Self {
            sine: angles.sin()?.to_dtype(dtype)?,
            cosine: angles.cos()?.to_dtype(dtype)?,
        })
    }

    fn apply(
        &self,
        query: &Tensor,
        key: &Tensor,
        offset: usize,
    ) -> candle_core::Result<(Tensor, Tensor)> {
        let length = query.dim(2)?;
        let cosine = self.cosine.narrow(0, offset, length)?;
        let sine = self.sine.narrow(0, offset, length)?;
        Ok((
            candle_nn::rotary_emb::rope(&query.contiguous()?, &cosine, &sine)?,
            candle_nn::rotary_emb::rope(&key.contiguous()?, &cosine, &sine)?,
        ))
    }
}

fn causal_mask(
    batch: usize,
    length: usize,
    offset: usize,
    dtype: DType,
    device: &Device,
) -> candle_core::Result<Tensor> {
    let values = (0..length)
        .flat_map(|row| {
            (0..length + offset).map(move |column| {
                if column <= row + offset {
                    0.0_f32
                } else {
                    f32::NEG_INFINITY
                }
            })
        })
        .collect::<Vec<_>>();
    Tensor::from_vec(values, (1, 1, length, length + offset), device)?
        .expand((batch, 1, length, length + offset))?
        .to_dtype(dtype)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_nn::VarMap;

    #[test]
    fn decoder_prefill_and_kv_decode_have_expected_shapes() {
        let config = TextConfig {
            vocab_size: 32,
            hidden_size: 8,
            intermediate_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 4,
            max_position_embeddings: 64,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: true,
        };
        let variables = VarMap::new();
        let vb = VarBuilder::from_varmap(&variables, DType::F32, &Device::Cpu);
        let mut decoder = Decoder::load(&config, vb, false, 64).unwrap();
        let tokens = Tensor::new(&[[1_u32, 2, 3]], &Device::Cpu).unwrap();
        let embeddings = decoder.embed(&tokens).unwrap();
        assert_eq!(decoder.prefill(&embeddings, 2).unwrap().dims(), [1, 1, 32]);
        let token = Tensor::new(&[[4_u32]], &Device::Cpu).unwrap();
        assert_eq!(decoder.decode_token(&token, 3).unwrap().dims(), [1, 1, 32]);
        let token = Tensor::new(&[[5_u32]], &Device::Cpu).unwrap();
        assert_eq!(decoder.decode_token(&token, 4).unwrap().dims(), [1, 1, 32]);
        assert_eq!(decoder.prefill(&embeddings, 2).unwrap().dims(), [1, 1, 32]);
    }
}
