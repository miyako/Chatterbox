//! Chatterbox Turbo inference: ONNX Runtime sessions, autoregressive decoding and
//! waveform decoding.
//!
//! The four pinned graphs are used exactly as the model card prescribes:
//!
//! 1. `speech_encoder` turns the reference clip into conditioning features, the
//!    prompt audio tokens and the speaker embedding/features.
//! 2. `embed_tokens` turns text token ids into LM input embeddings.
//! 3. `language_model` runs the autoregressive loop, conditioned by prepending the
//!    reference `audio_features` to the text embeddings and carrying a KV cache.
//! 4. `conditional_decoder` turns the sampled speech tokens plus the speaker
//!    conditioning into a 24 kHz waveform.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use half::f16;
use ort::session::{Session, SessionOutputs};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{SessionInputValue, builder::AutoDevicePolicy};
use ort::value::{Shape, Tensor, TensorRef};

use crate::error::{CliError, Result};
use crate::model::{Manifest, ModelPaths};

/// Decoding controls, mirroring the model card defaults.
#[derive(Debug, Clone)]
pub struct SamplingParams {
    /// `0.0` selects greedy decoding.
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub max_new_tokens: usize,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 1000,
            top_p: 0.95,
            repetition_penalty: 1.2,
            max_new_tokens: 1024,
            seed: 0,
        }
    }
}

/// Reference-voice conditioning, extracted once per voice and reused per chunk.
#[derive(Debug, Clone)]
pub struct Conditioning {
    pub audio_features: Vec<f32>,
    pub sequence_length: usize,
    pub prompt_tokens: Vec<i64>,
    pub speaker_embeddings: Vec<f32>,
    pub speaker_features: Vec<f32>,
    pub feature_length: usize,
}

/// Key/value cache in the element type the graph was exported with.
enum Kv {
    F32(Vec<f32>),
    F16(Vec<f16>),
}

impl Kv {
    fn empty(sixteen_bit: bool) -> Kv {
        if sixteen_bit { Kv::F16(Vec::new()) } else { Kv::F32(Vec::new()) }
    }

    fn clear(&mut self) {
        match self {
            Kv::F32(data) => data.clear(),
            Kv::F16(data) => data.clear(),
        }
    }

    fn as_f32(&self) -> Result<&[f32]> {
        match self {
            Kv::F32(data) => Ok(data),
            Kv::F16(_) => Err(CliError::runtime("backend_error", "internal error: f16 cache read as f32")),
        }
    }

    fn as_f16(&self) -> Result<&[f16]> {
        match self {
            Kv::F16(data) => Ok(data),
            Kv::F32(_) => Err(CliError::runtime("backend_error", "internal error: f32 cache read as f16")),
        }
    }

    fn extend_from(&mut self, source: &Kv) {
        match (self, source) {
            (Kv::F32(target), Kv::F32(data)) => target.extend_from_slice(data),
            (Kv::F16(target), Kv::F16(data)) => target.extend_from_slice(data),
            _ => unreachable!("cache element type cannot change between steps"),
        }
    }
}

struct KvCache {
    pairs: Vec<(Kv, Kv)>,
    position: usize,
}

pub struct Engine {
    pub manifest: Manifest,
    pub paths: ModelPaths,
    tokenizer: tokenizers::Tokenizer,
    speech_encoder: Session,
    embed_tokens: Session,
    language_model: Session,
    decoder: Session,
    condition_cache: HashMap<String, Arc<Conditioning>>,
}

impl Engine {
    pub fn load(
        environment: &ort::environment::Environment,
        manifest: &Manifest,
        paths: &ModelPaths,
        threads: Option<usize>,
    ) -> Result<Engine> {
        let tokenizer = tokenizers::Tokenizer::from_file(&paths.tokenizer).map_err(|error| {
            CliError::runtime(
                "model_load_failed",
                format!("cannot load {}: {error}", paths.tokenizer.display()),
            )
        })?;
        let open = |path: &std::path::Path| -> Result<Session> {
            // CPU only: the graphs mix dynamic shapes with quantization, and the
            // CoreML/CoreML-fp16 providers reject the zero-length slices produced
            // while a clip is conditioned. CPU keeps macOS and Windows identical.
            let providers = [ort::ep::CPU::default().build()];
            let builder = Session::builder(environment)
                .map_err(|error| load_error(&path, error))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|error| load_error(&path, error))?
                .with_auto_device(AutoDevicePolicy::PreferCPU)
                .map_err(|error| load_error(&path, error))?
                .with_execution_providers(providers)
                .map_err(|error| load_error(&path, error))?;
            let mut builder = match threads {
                Some(count) => builder
                    .with_intra_threads(count)
                    .map_err(|error| load_error(&path, error))?,
                None => builder,
            };
            builder.commit_from_file(path).map_err(|error| {
                CliError::runtime(
                    "model_load_failed",
                    format!("cannot load {}: {error}", path.display()),
                )
            })
        };
        Ok(Engine {
            speech_encoder: open(&paths.speech_encoder)?,
            embed_tokens: open(&paths.embed_tokens)?,
            language_model: open(&paths.language_model)?,
            decoder: open(&paths.decoder)?,
            tokenizer,
            manifest: manifest.clone(),
            paths: paths.clone(),
            condition_cache: HashMap::new(),
        })
    }

    pub fn token_count(&self, text: &str) -> Result<usize> {
        Ok(self.encode(text)?.len())
    }

    pub fn encode(&self, text: &str) -> Result<Vec<i64>> {
        let encoding = self.tokenizer.encode(text, true).map_err(|error| {
            CliError::runtime("tokenizer_error", format!("cannot tokenize text: {error}"))
        })?;
        Ok(encoding.get_ids().iter().map(|id| *id as i64).collect())
    }

    /// Encode the reference clip into conditioning vectors, caching by voice key.
    pub fn condition(&mut self, cache_key: &str, samples: &[f32]) -> Result<Arc<Conditioning>> {
        if let Some(cached) = self.condition_cache.get(cache_key) {
            return Ok(cached.clone());
        }
        let input = Tensor::from_array((vec![1i64, samples.len() as i64], samples.to_vec()))
            .map_err(CliError::from)?;
        let outputs = self
            .speech_encoder
            .run(vec![(
                "audio_values".to_string(),
                SessionInputValue::from(input),
            )])
            .map_err(CliError::from)?;
        let (features_shape, features) = extract_f32(&outputs, "audio_features")?;
        let (_, tokens) = extract_i64(&outputs, "audio_tokens")?;
        let (speaker_shape, speaker) = extract_f32(&outputs, "speaker_embeddings")?;
        let (voice_shape, voice) = extract_f32(&outputs, "speaker_features")?;
        let conditioning = Conditioning {
            audio_features: features.to_vec(),
            sequence_length: features_shape[1] as usize,
            prompt_tokens: tokens.to_vec(),
            speaker_embeddings: speaker.to_vec(),
            speaker_features: voice.to_vec(),
            feature_length: voice_shape[1] as usize,
        };
        if features_shape[2] != 1024 || speaker_shape[1] != 192 || voice_shape[2] != 80 {
            return Err(CliError::runtime(
                "backend_error",
                "speech encoder returned an unexpected conditioning shape",
            ));
        }
        let conditioning = Arc::new(conditioning);
        self.condition_cache
            .insert(cache_key.to_string(), conditioning.clone());
        Ok(conditioning)
    }

    fn embed(&mut self, ids: &[i64]) -> Result<Vec<f32>> {
        let input = Tensor::from_array((vec![1i64, ids.len() as i64], ids.to_vec()))
            .map_err(CliError::from)?;
        let outputs = self
            .embed_tokens
            .run(vec![(
                "input_ids".to_string(),
                SessionInputValue::from(input),
            )])
            .map_err(CliError::from)?;
        let (_, data) = extract_f32(&outputs, "inputs_embeds")?;
        Ok(data.to_vec())
    }

    /// Generate one chunk: text -> waveform samples at 24 kHz.
    pub fn synthesize(
        &mut self,
        conditioning: &Conditioning,
        text: &str,
        params: &SamplingParams,
        cancel: &AtomicBool,
        mut on_step: impl FnMut(usize, usize),
    ) -> Result<Vec<f32>> {
        let ids = self.encode(text)?;
        if ids.is_empty() {
            return Err(
                CliError::usage("invalid_request", "`text` produced no tokens").field("text".to_string())
            );
        }
        let embeddings = self.embed(&ids)?;
        let mut prompt =
            Vec::with_capacity(conditioning.audio_features.len() + embeddings.len());
        prompt.extend_from_slice(&conditioning.audio_features);
        prompt.extend_from_slice(&embeddings);
        let tokens = self.generate(conditioning, prompt, params, cancel, &mut on_step)?;
        self.decode(conditioning, &tokens)
    }

    fn generate(
        &mut self,
        _conditioning: &Conditioning,
        prompt: Vec<f32>,
        params: &SamplingParams,
        cancel: &AtomicBool,
        on_step: &mut impl FnMut(usize, usize),
    ) -> Result<Vec<i64>> {
        let layers = self.manifest.kv_cache.layers;
        let sixteen_bit = self.manifest.kv_dtype(&self.paths.quantization) == "f16";
        let stop_token = self.manifest.tokens.stop;
        let start_token = self.manifest.tokens.start;
        let mut rng = Rng::new(params.seed);
        let mut cache = KvCache {
            position: 0,
            pairs: (0..layers)
                .map(|_| (Kv::empty(sixteen_bit), Kv::empty(sixteen_bit)))
                .collect(),
        };
        let mut generated: Vec<i64> = Vec::with_capacity(params.max_new_tokens + 1);
        generated.push(start_token);
        let mut embeds = prompt;
        let mut rows = embeds.len() / 1024;
        for step in 0..params.max_new_tokens {
            if cancel.load(Ordering::Relaxed) {
                return Err(CliError::runtime("cancelled", "synthesis was cancelled"));
            }
            on_step(step, params.max_new_tokens);
            let row = self.lm_step(&embeds, rows, &mut cache)?;
            let token = sample(&row, &generated, params, &mut rng);
            generated.push(token);
            if token == stop_token {
                break;
            }
            embeds = self.embed(&[token])?;
            rows = 1;
        }
        Ok(generated)
    }

    /// One language-model step; returns the logits of the last position.
    fn lm_step(&mut self, embeds: &[f32], rows: usize, cache: &mut KvCache) -> Result<Vec<f32>> {
        let layers = self.manifest.kv_cache.layers;
        let heads = self.manifest.kv_cache.heads;
        let head_dim = self.manifest.kv_cache.head_dim;
        let total = cache.position + rows;
        let last_row;
        {
            let embeddings =
                Tensor::from_array((vec![1i64, rows as i64, 1024i64], embeds.to_vec()))
                    .map_err(CliError::from)?;
            let mut feeds: Vec<(String, SessionInputValue<'_>)> =
                Vec::with_capacity(3 + layers * 2);
            feeds.push(("inputs_embeds".to_string(), SessionInputValue::from(embeddings)));
            let mask: Vec<i64> = vec![1; total];
            let mask_tensor = Tensor::from_array((vec![1i64, total as i64], mask))
                .map_err(CliError::from)?;
            feeds.push(("attention_mask".to_string(), SessionInputValue::from(mask_tensor)));
            let positions: Vec<i64> = (cache.position as i64..total as i64).collect();
            let position_tensor =
                Tensor::from_array((vec![1i64, rows as i64], positions)).map_err(CliError::from)?;
            feeds.push(("position_ids".to_string(), SessionInputValue::from(position_tensor)));
            let shape = vec![1i64, heads as i64, cache.position as i64, head_dim as i64];
            for (index, (key, value)) in cache.pairs.iter().enumerate() {
                feeds.push((
                    format!("past_key_values.{index}.key"),
                    cache_input(key, &shape)?,
                ));
                feeds.push((
                    format!("past_key_values.{index}.value"),
                    cache_input(value, &shape)?,
                ));
            }
            let outputs = self
                .language_model
                .run(feeds)
                .map_err(CliError::from)?;
            let (logits_shape, logits) = extract_f32(&outputs, "logits")?;
            let vocabulary = *logits_shape.last().unwrap_or(&0) as usize;
            if logits.len() < vocabulary {
                return Err(CliError::runtime(
                    "backend_error",
                    "language model returned an empty logits tensor",
                ));
            }
            last_row = logits[logits.len() - vocabulary..].to_vec();
            for (index, (key, value)) in cache.pairs.iter_mut().enumerate() {
                refresh(key, &outputs, &format!("present.{index}.key"))?;
                refresh(value, &outputs, &format!("present.{index}.value"))?;
            }
        }
        cache.position = total;
        Ok(last_row)
    }

    fn decode(&mut self, conditioning: &Conditioning, generated: &[i64]) -> Result<Vec<f32>> {
        let tokens = self.prepare_speech_tokens(conditioning, generated)?;
        let token_tensor =
            Tensor::from_array((vec![1i64, tokens.len() as i64], tokens)).map_err(CliError::from)?;
        let speaker_tensor = Tensor::from_array((
            vec![1i64, conditioning.speaker_embeddings.len() as i64],
            conditioning.speaker_embeddings.clone(),
        ))
        .map_err(CliError::from)?;
        let feature_tensor = Tensor::from_array((
            vec![1i64, conditioning.feature_length as i64, 80i64],
            conditioning.speaker_features.clone(),
        ))
        .map_err(CliError::from)?;
        let outputs = self
            .decoder
            .run(vec![
                ("speech_tokens".to_string(), SessionInputValue::from(token_tensor)),
                (
                    "speaker_embeddings".to_string(),
                    SessionInputValue::from(speaker_tensor),
                ),
                (
                    "speaker_features".to_string(),
                    SessionInputValue::from(feature_tensor),
                ),
            ])
            .map_err(CliError::from)?;
        let (_, waveform) = extract_f32(&outputs, "waveform")?;
        Ok(waveform.to_vec())
    }

    /// Drop the start token and the final sampled token, then frame the sequence
    /// with the prompt audio tokens and three silence tokens, as the model card does.
    fn prepare_speech_tokens(&self, conditioning: &Conditioning, generated: &[i64]) -> Result<Vec<i64>> {
        if generated.len() < 2 {
            return Err(CliError::runtime(
                "generation_failed",
                "the language model produced no speech tokens",
            ));
        }
        let body = &generated[1..generated.len() - 1];
        let silence = self.manifest.tokens.silence;
        let mut tokens = Vec::with_capacity(conditioning.prompt_tokens.len() + body.len() + 3);
        tokens.extend_from_slice(&conditioning.prompt_tokens);
        tokens.extend_from_slice(body);
        tokens.extend_from_slice(&[silence, silence, silence]);
        Ok(tokens)
    }
}

/// Borrow a cache buffer as a tensor without copying it.
fn cache_input<'a>(kv: &'a Kv, shape: &[i64]) -> Result<SessionInputValue<'a>> {
    match kv {
        Kv::F32(data) => Ok(SessionInputValue::from(
            TensorRef::from_array_view((shape.to_vec(), &data[..])).map_err(CliError::from)?,
        )),
        Kv::F16(data) => Ok(SessionInputValue::from(
            TensorRef::from_array_view((shape.to_vec(), &data[..])).map_err(CliError::from)?,
        )),
    }
}

/// Replace one cache buffer with the graph output of the same dtype.
fn refresh<'o>(target: &mut Kv, outputs: &SessionOutputs<'o>, name: &str) -> Result<()> {
    match target {
        Kv::F32(data) => {
            let (_, present) = extract_f32(outputs, name)?;
            data.clear();
            data.extend_from_slice(present);
        }
        Kv::F16(data) => {
            let (_, present) = extract_f16(outputs, name)?;
            data.clear();
            data.extend_from_slice(present);
        }
    }
    Ok(())
}

fn load_error<T>(path: &Path, error: ort::Error<T>) -> CliError {
    CliError::runtime(
        "model_load_failed",
        format!("cannot open {}: {error}", path.display()),
    )
}

fn extract_f32<'a, 'o>(
    outputs: &'a SessionOutputs<'o>,
    name: &str,
) -> Result<(&'a Shape, &'a [f32])> {
    let value = outputs
        .get(name)
        .ok_or_else(|| CliError::runtime("backend_error", format!("model output `{name}` is missing")))?;
    value.try_extract_tensor::<f32>().map_err(|error| {
        CliError::runtime("backend_error", format!("model output `{name}`: {error}"))
    })
}

fn extract_f16<'a, 'o>(
    outputs: &'a SessionOutputs<'o>,
    name: &str,
) -> Result<(&'a Shape, &'a [f16])> {
    let value = outputs
        .get(name)
        .ok_or_else(|| CliError::runtime("backend_error", format!("model output `{name}` is missing")))?;
    value.try_extract_tensor::<f16>().map_err(|error| {
        CliError::runtime("backend_error", format!("model output `{name}`: {error}"))
    })
}

fn extract_i64<'a, 'o>(
    outputs: &'a SessionOutputs<'o>,
    name: &str,
) -> Result<(&'a Shape, &'a [i64])> {
    let value = outputs
        .get(name)
        .ok_or_else(|| CliError::runtime("backend_error", format!("model output `{name}` is missing")))?;
    value.try_extract_tensor::<i64>().map_err(|error| {
        CliError::runtime("backend_error", format!("model output `{name}`: {error}"))
    })
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u64(&mut self) -> u64 {
        let mut state = self.0;
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        self.0 = state;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

/// Sample (or greedily pick) the next token from one logit row.
fn sample(logits: &[f32], history: &[i64], params: &SamplingParams, rng: &mut Rng) -> i64 {
    let mut adjusted = logits.to_vec();
    if params.repetition_penalty != 1.0 {
        for token in history {
            if let Some(value) = adjusted.get_mut(*token as usize) {
                if *value > 0.0 {
                    *value /= params.repetition_penalty;
                } else {
                    *value *= params.repetition_penalty;
                }
            }
        }
    }
    if params.temperature <= 0.0 {
        let mut best = 0usize;
        for (index, value) in adjusted.iter().enumerate() {
            if *value > adjusted[best] {
                best = index;
            }
        }
        return best as i64;
    }
    let scale = 1.0 / params.temperature;
    for value in &mut adjusted {
        *value *= scale;
    }
    if params.top_k > 0 && params.top_k < adjusted.len() {
        let mut sorted = adjusted.clone();
        sorted.sort_by(|left, right| right.partial_cmp(left).unwrap_or(std::cmp::Ordering::Equal));
        let threshold = sorted[params.top_k - 1];
        for value in &mut adjusted {
            if *value < threshold {
                *value = f32::NEG_INFINITY;
            }
        }
    }
    let maximum = adjusted.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0f64;
    for value in &mut adjusted {
        let exponential = ((*value - maximum) as f64).exp();
        *value = exponential as f32;
        total += exponential;
    }
    if total <= 0.0 || !total.is_finite() {
        return 0;
    }
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut order: Vec<usize> = (0..adjusted.len()).collect();
        order.sort_by(|left, right| {
            adjusted[*right]
                .partial_cmp(&adjusted[*left])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut cumulative = 0.0f64;
        let mut keep = Vec::new();
        for index in order {
            cumulative += adjusted[index] as f64 / total;
            keep.push(index);
            if cumulative >= params.top_p as f64 {
                break;
            }
        }
        let mut mask = vec![false; adjusted.len()];
        for index in &keep {
            mask[*index] = true;
        }
        let mut selected_total = 0.0f64;
        for (index, value) in adjusted.iter_mut().enumerate() {
            if mask[index] {
                selected_total += *value as f64;
            } else {
                *value = 0.0;
            }
        }
        total = selected_total;
    }
    let target = rng.next_f32() as f64 * total;
    let mut cumulative = 0.0f64;
    for (index, value) in adjusted.iter().enumerate() {
        cumulative += *value as f64;
        if cumulative >= target {
            return index as i64;
        }
    }
    adjusted.len().saturating_sub(1) as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(temperature: f32) -> SamplingParams {
        SamplingParams {
            temperature,
            top_k: 0,
            top_p: 0.0,
            repetition_penalty: 1.0,
            max_new_tokens: 8,
            seed: 7,
        }
    }

    #[test]
    fn greedy_decoding_picks_the_largest_logit() {
        let logits = [0.1, 0.2, 5.0, 0.3];
        let mut rng = Rng::new(1);
        assert_eq!(sample(&logits, &[], &params(0.0), &mut rng), 2);
    }

    #[test]
    fn sampling_is_reproducible_for_a_seed() {
        let logits = [1.0, 1.0, 1.0, 1.0];
        let mut first = Rng::new(42);
        let mut second = Rng::new(42);
        let settings = params(1.0);
        let left: Vec<i64> = (0..16).map(|_| sample(&logits, &[], &settings, &mut first)).collect();
        let right: Vec<i64> = (0..16).map(|_| sample(&logits, &[], &settings, &mut second)).collect();
        assert_eq!(left, right);
    }

    #[test]
    fn repetition_penalty_suppresses_repeats() {
        let logits = [3.0, 2.9, 0.0];
        let mut rng = Rng::new(1);
        let mut settings = params(0.0);
        settings.repetition_penalty = 2.0;
        assert_eq!(sample(&logits, &[0], &settings, &mut rng), 1);
    }

    #[test]
    fn top_k_limits_candidates() {
        let logits = [5.0, 4.9, 0.0];
        let mut rng = Rng::new(1);
        let mut settings = params(1.0);
        settings.top_k = 1;
        assert_eq!(sample(&logits, &[], &settings, &mut rng), 0);
    }
}
