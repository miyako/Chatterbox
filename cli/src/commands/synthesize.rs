//! `synthesize`: text to speech, and the shared synthesis pipeline.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use serde_json::{json, Map, Value};

use super::{job_id, Options};
use crate::audio_out;
use crate::chunker;
use crate::engine::{Conditioning, Engine, SamplingParams};
use crate::error::{CliError, Result};
use crate::model::{self, Manifest};
use crate::protocol::{Emitter, OutputMode, Request};
use crate::voice::VoiceRegistry;
use crate::wav;

/// Starts the process-wide ONNX Runtime environment exactly once.
///
/// `false` only means another caller committed the environment first, which
/// keeps this function safe to call for every command.
pub fn environment() -> Result<()> {
    static STARTED: OnceLock<bool> = OnceLock::new();
    let _ = *STARTED.get_or_init(|| start().with_name("chatterbox-tts").commit());
    Ok(())
}

/// Selects how ONNX Runtime is initialized on this platform.
#[cfg(target_os = "macos")]
fn start() -> ort::environment::EnvironmentBuilder {
    let path = runtime_path();
    match ort::init_from(&path) {
        Ok(builder) => builder,
        Err(error) => {
            diagnostics(&path, &error);
            std::process::exit(1);
        }
    }
}

#[cfg(target_os = "macos")]
fn runtime_path() -> std::path::PathBuf {
    if let Some(explicit) = std::env::var_os("CHATTERBOX_ONNXRUNTIME") {
        return std::path::PathBuf::from(explicit);
    }
    let beside = std::env::current_exe()
        .ok()
        .and_then(|executable| executable.parent().map(|parent| parent.join("libonnxruntime.dylib")));
    beside.unwrap_or_else(|| std::path::PathBuf::from("libonnxruntime.dylib"))
}

/// Reports a dynamic ONNX Runtime loading failure in the protocol envelope.
#[cfg(target_os = "macos")]
fn diagnostics(path: &std::path::Path, error: &dyn std::fmt::Display) -> ! {
    let failure = CliError::runtime(
        "backend_error",
        format!("cannot load ONNX Runtime from {}: {error}", path.display()),
    );
    eprint!("{}", failure.envelope());
    std::process::exit(1);
}

/// Selects how ONNX Runtime is initialized on this platform.
#[cfg(not(target_os = "macos"))]
fn start() -> ort::environment::EnvironmentBuilder {
    ort::init()
}

/// Build a request object from command-line flags (or from `--request`).
fn request_document(options: &Options) -> Result<String> {
    if let Some(source) = options.get("request") {
        if source == "-" {
            let mut text = String::new();
            std::io::Read::read_to_string(&mut std::io::stdin(), &mut text)?;
            return Ok(text);
        }
        return Ok(std::fs::read_to_string(source).map_err(|error| {
            CliError::usage(
                "invalid_arguments",
                format!("cannot read request file `{source}`: {error}"),
            )
            .field("request".to_string())
        })?);
    }
    let mut document = Map::new();
    document.insert("protocol".into(), crate::protocol::PROTOCOL.into());
    let copy = [
        ("text", "text"),
        ("voice", "voice"),
        ("quantization", "quantization"),
        ("streaming", "streaming"),
        ("cache", "cache_folder"),
        ("voice-registry", "voice_registry"),
        ("temperature", "temperature"),
        ("top-p", "top_p"),
        ("repetition-penalty", "repetition_penalty"),
        ("request-id", "request_id"),
        ("model", "model"),
        ("language", "language"),
    ];
    for (flag, field) in copy {
        if let Some(value) = options.get(flag) {
            document.insert(field.into(), value.into());
        }
    }
    for (flag, field) in [("top-k", "top_k"), ("max-new-tokens", "max_new_tokens"), ("seed", "seed"), ("threads", "threads"), ("max-chunk-chars", "max_chunk_chars")] {
        if let Some(value) = options.get(flag) {
            let parsed: i64 = value.parse().map_err(|_| {
                CliError::usage("invalid_arguments", format!("`--{flag}` must be an integer, found `{value}`"))
                    .field(flag.to_string())
            })?;
            document.insert(field.into(), parsed.into());
        }
    }
    if options.flag("overwrite") {
        let mut output = Map::new();
        output.insert("overwrite".into(), true.into());
        document.insert("output".into(), output.into());
    }
    let mut output = match document.get("output").cloned() {
        Some(Value::Object(output)) => output,
        _ => Map::new(),
    };
    if let Some(file) = options.get("output") {
        output.insert("file".into(), file.into());
    }
    if let Some(mode) = options.get("mode") {
        output.insert("mode".into(), mode.into());
    }
    if let Some(device) = options.get("device") {
        output.insert("device".into(), device.into());
    }
    if !output.is_empty() {
        document.insert("output".into(), Value::Object(output));
    }
    Ok(Value::Object(document).to_string())
}

const SYNTHESIZE_OPTIONS: &[&str] = &[
    "request", "text", "voice", "output", "mode", "device", "quantization", "cache",
    "voice-registry", "temperature", "top-k", "top-p", "repetition-penalty",
    "max-new-tokens", "seed", "streaming", "threads", "request-id", "max-chunk-chars",
    "model", "language",
];

pub(super) fn command_synthesize(options: &Options) -> Result<String> {
    options.restrict("synthesize", SYNTHESIZE_OPTIONS, &["overwrite"])?;
    let document = request_document(options)?;
    let request = Request::parse(&document)?;
    let emitter = Emitter::new(job_id(options, "job").text_or(&request.request_id));
    let mut synthesizer = Synthesizer::new();
    let value = synthesizer.run(&request, &AtomicBool::new(false), &emitter)?;
    Ok(crate::protocol::success(value))
}

/// Placeholder helper so `job_id` can also honour a request id.
trait TextOr {
    fn text_or(self, fallback: &str) -> String;
}

impl TextOr for String {
    fn text_or(self, fallback: &str) -> String {
        if fallback.trim().is_empty() { self } else { fallback.to_string() }
    }
}

/// Loads models lazily and keeps them warm across jobs.
pub struct Synthesizer {
    engine: Option<(String, Engine)>,
}

impl Synthesizer {
    pub fn new() -> Synthesizer {
        Synthesizer { engine: None }
    }

    fn engine(&mut self, request: &Request) -> Result<(&mut Engine, Manifest)> {
        let manifest = Manifest::load();
        let cache = model::resolve_cache(request.cache_folder.as_deref());
        let quantization = model::normalize_quantization(&manifest, &request.quantization)?;
        let loaded = matches!(&self.engine, Some((loaded, _)) if *loaded == quantization);
        if !loaded {
            let paths = model::ensure(&manifest, &cache, &quantization, false, &mut |_, _, _| {})?;
            let engine = Engine::load(&manifest, &paths, request.threads)?;
            self.engine = Some((quantization, engine));
        }
        let (_, engine) = self.engine.as_mut().expect("engine is loaded");
        Ok((engine, manifest))
    }

    /// Run one request, emitting lifecycle events; returns the `value` object.
    pub fn run(
        &mut self,
        request: &Request,
        cancel: &AtomicBool,
        emitter: &Emitter,
    ) -> Result<Value> {
        let started = Instant::now();
        let cache = model::resolve_cache(request.cache_folder.as_deref());
        let registry_root = request
            .voice_registry
            .clone()
            .unwrap_or_else(|| crate::voice::default_registry(&cache));
        let registry = VoiceRegistry::load(&registry_root)?;
        let voice_file = registry.resolve(request.voice.as_deref())?;
        let voice_name = voice_label(&registry, &voice_file);
        let samples = wav::read_mono_24k(&voice_file)?;
        let voice_sha = model::sha256_file(&voice_file)?;
        let chunks = chunker::chunk(&request.text, request.max_chunk_chars);
        if chunks.is_empty() {
            return Err(CliError::usage("invalid_request", "`text` has no speakable content")
                .field("text".to_string()));
        }
        if request.output.mode != OutputMode::Device {
            let path = request.output.file.as_ref().ok_or_else(|| {
                CliError::usage("invalid_request", "`output.file` is required")
                    .field("output.file".to_string())
            })?;
            if path.exists() && !request.output.overwrite {
                return Err(CliError::usage(
                    "file_exists",
                    format!(
                        "{} already exists; pass `output.overwrite: true` to replace it",
                        path.display()
                    ),
                )
                .field("output.file".to_string()));
            }
        }
        let (engine, manifest) = self.engine(request)?;
        let quantization = request.quantization.clone();
        emitter.event(
            "started",
            json!({
                "operation": "synthesize",
                "chunks": chunks.len(),
                "characters": request.text.chars().count(),
                "voice": voice_name,
                "quantization": engine.paths.quantization,
                "sample_rate": manifest.sample_rate,
            }),
        );
        let conditioning = engine.condition(&voice_sha, &samples)?;
        let mut audio: Vec<f32> = Vec::new();
        let mut tokens = 0usize;
        for (index, chunk) in chunks.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err(CliError::runtime("cancelled", "synthesis was cancelled"));
            }
            let mut reported = 0usize;
            let mut chunk_tokens = 0usize;
            let piece = engine.synthesize(
                &conditioning,
                chunk,
                &request.sampling,
                cancel,
                |step, total| {
                    if step == 0 || step >= reported + 64 || step + 1 == total {
                        reported = step;
                        emitter.event(
                            "progress",
                            json!({
                                "chunk": index + 1,
                                "chunks": chunks.len(),
                                "step": step + 1,
                                "steps": total,
                                "samples": audio.len(),
                            }),
                        );
                    }
                },
            )?;
            chunk_tokens += engine.token_count(chunk).unwrap_or(0);
            tokens += chunk_tokens;
            audio.extend_from_slice(&piece);
            emitter.event(
                "audio",
                json!({
                    "chunk": index + 1,
                    "chunks": chunks.len(),
                    "samples": piece.len(),
                    "duration_ms": wav::duration_ms(piece.len()),
                    "total_samples": audio.len(),
                }),
            );
        }
        let audio_duration = wav::duration_ms(audio.len());
        let mut written: Option<PathBuf> = None;
        if request.output.mode != OutputMode::Device {
            let path = request
                .output
                .file
                .clone()
                .ok_or_else(|| CliError::usage("invalid_request", "`output.file` is required").field("output.file".to_string()))?;
            wav::write_wav(&path, &audio)?;
            emitter.event("audio_written", json!({"path": path.to_string_lossy()}));
            written = Some(path);
        }
        let playback = if request.output.mode == OutputMode::Device || request.output.mode == OutputMode::Both {
            match audio_out::play(&audio, request.output.device.as_deref()) {
                Ok(device) => json!({"status": "played", "device": device}),
                Err(error) => {
                    if request.output.mode == OutputMode::Device {
                        return Err(error);
                    }
                    json!({"status": "failed", "error": {"code": error.code, "message": error.message}})
                }
            }
        } else {
            json!({"status": "not_requested"})
        };
        let elapsed = started.elapsed().as_millis().max(1);
        let value = json!({
            "job_id": emitter.job_id,
            "status": "completed",
            "audio": match &written {
                Some(path) => json!({
                    "path": path.to_string_lossy(),
                    "format": "wav",
                    "sample_rate": manifest.sample_rate,
                    "channels": 1,
                    "samples": audio.len(),
                    "duration_ms": audio_duration,
                    "sha256": model::sha256_file(path)?,
                }),
                None => Value::Null,
            },
            "text": {
                "characters": request.text.chars().count(),
                "chunks": chunks.len(),
                "tokens": tokens,
            },
            "voice": {
                "name": voice_name,
                "file": voice_file.to_string_lossy(),
                "sha256": voice_sha,
                "duration_ms": wav::duration_ms(samples.len()),
            },
            "model": {
                "uri": crate::protocol::MODEL_URI,
                "revision": manifest.revision,
                "quantization": quantization,
                "sample_rate": manifest.sample_rate,
            },
            "playback": playback,
            "timing": {
                "elapsed_ms": elapsed,
                "audio_real_time_factor": (audio_duration as f64) / (elapsed as f64),
            },
            "streaming": request.streaming.as_str(),
        });
        emitter.event("completed", json!({"status": "completed", "duration_ms": audio_duration}));
        Ok(value)
    }
}

fn voice_label(registry: &VoiceRegistry, file: &Path) -> String {
    for (name, entry) in &registry.voices {
        if std::path::Path::new(&entry.file) == file {
            return name.clone();
        }
    }
    file.file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| file.to_string_lossy().to_string())
}

/// Condition helper shared with `serve` debugging paths.
pub fn conditioning_for(engine: &mut Engine, samples: &[f32]) -> Result<std::sync::Arc<Conditioning>> {
    engine.condition("adhoc", samples)
}

#[allow(dead_code)]
fn default_sampling() -> SamplingParams {
    SamplingParams::default()
}
