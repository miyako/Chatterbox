//! Command dispatch for `chatterbox-tts`.
//!
//! Every subcommand validates its own options, reports failures through
//! [`crate::error::CliError`] and prints one JSON envelope on stdout.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde_json::{json, Map, Value};

use crate::audio_out;
use crate::error::{invalid_arguments, CliError, Result};
use crate::model::{self, Manifest, VerifyMode};
use crate::protocol::{self, Emitter};
use crate::voice::VoiceRegistry;

/// Parsed command line: positional words plus `--key value` options.
struct Options {
    words: Vec<String>,
    values: BTreeMap<String, String>,
    switches: Vec<String>,
}

impl Options {
    fn parse(arguments: &[String]) -> Result<Options> {
        let mut words = Vec::new();
        let mut values = BTreeMap::new();
        let mut switches = Vec::new();
        let mut index = 0;
        while index < arguments.len() {
            let argument = &arguments[index];
            if let Some(rest) = argument.strip_prefix("--") {
                match rest.split_once('=') {
                    Some((key, value)) => {
                        values.insert(key.to_string(), value.to_string());
                    }
                    None => match arguments.get(index + 1) {
                        Some(next) if !next.starts_with("--") => {
                            values.insert(rest.to_string(), next.clone());
                            index += 1;
                        }
                        _ => switches.push(rest.to_string()),
                    },
                }
            } else {
                words.push(argument.clone());
            }
            index += 1;
        }
        Ok(Options { words, values, switches })
    }

    fn get(&self, key: &str) -> Option<&str> {
        self.values.get(key).map(String::as_str)
    }

    fn flag(&self, key: &str) -> bool {
        self.switches.iter().any(|switch| switch == key)
    }

    fn require(&self, key: &str, command: &str) -> Result<String> {
        self.get(key).map(str::to_string).ok_or_else(|| {
            CliError::usage(
                "invalid_arguments",
                format!("`{command}` requires `--{key}`"),
            )
            .field(key.to_string())
        })
    }

    fn cache(&self) -> PathBuf {
        model::resolve_cache(self.get("cache").map(PathBuf::from).as_deref())
    }

    fn registry(&self, cache: &std::path::Path) -> PathBuf {
        self.get("voice-registry")
            .map(PathBuf::from)
            .unwrap_or_else(|| crate::voice::default_registry(cache))
    }

    /// Reject unknown options so a typo never changes behaviour silently.
    fn restrict(&self, command: &str, allowed: &[&str], allowed_switches: &[&str]) -> Result<()> {
        for key in self.values.keys() {
            if !allowed.contains(&key.as_str()) {
                return Err(invalid_arguments(command, &format!("one of {allowed:?}, not `--{key}`")));
            }
        }
        for key in &self.switches {
            if !allowed_switches.contains(&key.as_str()) {
                return Err(invalid_arguments(command, &format!("a value after `--{key}`")));
            }
        }
        Ok(())
    }
}

pub fn run(arguments: &[String]) -> i32 {
    match dispatch(arguments) {
        Ok(text) => {
            print!("{text}");
            0
        }
        Err(error) => {
            eprint!("{}", error.envelope());
            error.exit
        }
    }
}

fn dispatch(arguments: &[String]) -> Result<String> {
    if arguments.iter().any(|argument| argument == "--version") {
        return Ok(protocol::version_line());
    }
    if arguments.is_empty() {
        return Ok(protocol::version_line());
    }
    let options = Options::parse(arguments)?;
    let Some(command) = options.words.first().cloned() else {
        return Ok(protocol::version_line());
    };
    match command.as_str() {
        "version" => command_version(&options),
        "doctor" => doctor::command_doctor(&options),
        "models" => command_models(&options),
        "download-model" => command_download_model(&options),
        "voices" => command_voices(&options),
        "add-voice" => command_add_voice(&options),
        "remove-voice" => command_remove_voice(&options),
        "devices" => command_devices(&options),
        "status" => command_status(&options),
        "synthesize" => command_synthesize(&options),
        "serve" => command_serve(&options),
        other => Err(CliError::usage(
            "invalid_arguments",
            format!(
                "unknown command `{other}`; use version, doctor, models, download-model, voices, add-voice, remove-voice, devices, status, synthesize or serve"
            ),
        )
        .field("command".to_string())),
    }
}

fn command_version(options: &Options) -> Result<String> {
    options.restrict("version", &[], &[])?;
    let manifest = Manifest::load();
    Ok(protocol::success(json!({
        "version": env!("CARGO_PKG_VERSION"),
        "cli": "chatterbox-tts",
        "protocol_version": protocol::PROTOCOL,
        "model": {
            "uri": protocol::MODEL_URI,
            "revision": manifest.revision,
            "quantizations": manifest.quantizations,
            "default_quantization": manifest.default_quantization,
            "sample_rate": manifest.sample_rate,
        },
        "runtime": {
            "onnxruntime": ort::info(),
            "platform": std::env::consts::OS,
            "architecture": std::env::consts::ARCH,
        },
    })))
}

fn command_models(options: &Options) -> Result<String> {
    options.restrict("models", &["cache"], &[])?;
    let manifest = Manifest::load();
    let cache = options.cache();
    let folder = model::revision_folder(&cache, &manifest);
    let mut entries = Map::new();
    for quantization in manifest.quantization_names() {
        let files = manifest.files_for(quantization);
        let mut present = 0usize;
        let mut bytes = 0u64;
        for entry in &files {
            if std::fs::metadata(folder.join(&entry.path))
                .map(|metadata| metadata.len() == entry.size)
                .unwrap_or(false)
            {
                present += 1;
                bytes += entry.size;
            }
        }
        entries.insert(
            quantization.clone(),
            json!({
                "files": files.len(),
                "present": present,
                "cached_bytes": bytes,
                "total_bytes": manifest.total_bytes(quantization),
                "cached": present == files.len(),
                "kv_cache_dtype": manifest.kv_dtype(quantization),
            }),
        );
    }
    Ok(protocol::success(json!({
        "model": {
            "uri": protocol::MODEL_URI,
            "revision": manifest.revision,
            "folder": folder.to_string_lossy(),
            "default_quantization": manifest.default_quantization,
            "quantizations": entries,
        },
        "cache_folder": cache.to_string_lossy(),
    })))
}

fn command_download_model(options: &Options) -> Result<String> {
    options.restrict("download-model", &["cache", "quantization"], &["verify"])?;
    let manifest = Manifest::load();
    let cache = options.cache();
    let quantization = model::normalize_quantization(&manifest, options.get("quantization").unwrap_or(""))?;
    let job_id = job_id(options, "download");
    let emitter = Emitter::new(job_id.clone());
    emitter.event("started", json!({"operation": "download-model", "quantization": quantization}));
    let mut last_reported = 0u64;
    let mut progress = |path: &str, received: u64, total: u64| {
        if received == total || received - last_reported >= 32 * 1024 * 1024 {
            last_reported = received;
            emitter.event("download", json!({"file": path, "received": received, "total": total}));
        }
    };
    let paths = model::ensure(&manifest, &cache, &quantization, true, &mut progress)?;
    let report = model::verify(&manifest, &paths.folder, &quantization, VerifyMode::Checksum)?;
    emitter.event("completed", json!({"quantization": quantization}));
    Ok(protocol::success(json!({
        "job_id": job_id,
        "status": "completed",
        "quantization": quantization,
        "folder": paths.folder.to_string_lossy(),
        "files": report.checked,
        "bytes": report.bytes,
    })))
}

fn command_voices(options: &Options) -> Result<String> {
    options.restrict("voices", &["cache", "voice-registry"], &[])?;
    let cache = options.cache();
    let root = options.registry(&cache);
    let registry = VoiceRegistry::load(&root)?;
    let mut voices = Vec::new();
    for (name, entry) in &registry.voices {
        voices.push(json!({
            "name": name,
            "file": entry.file,
            "sha256": entry.sha256,
            "duration_ms": entry.duration_ms,
            "sample_rate": entry.sample_rate,
        }));
    }
    Ok(protocol::success(json!({
        "registry": root.to_string_lossy(),
        "count": voices.len(),
        "voices": voices,
    })))
}

fn command_add_voice(options: &Options) -> Result<String> {
    options.restrict("add-voice", &["name", "file", "cache", "voice-registry"], &[])?;
    let name = options.require("name", "add-voice")?;
    let file = PathBuf::from(options.require("file", "add-voice")?);
    let cache = options.cache();
    let root = options.registry(&cache);
    let mut registry = VoiceRegistry::load(&root)?;
    let entry = registry.add(&name, &file)?.clone();
    Ok(protocol::success(json!({
        "voice": {
            "name": name,
            "file": entry.file,
            "sha256": entry.sha256,
            "duration_ms": entry.duration_ms,
            "sample_rate": entry.sample_rate,
        },
        "registry": root.to_string_lossy(),
    })))
}

fn command_remove_voice(options: &Options) -> Result<String> {
    options.restrict("remove-voice", &["name", "cache", "voice-registry"], &["keep-file"])?;
    let name = options.require("name", "remove-voice")?;
    let cache = options.cache();
    let root = options.registry(&cache);
    let mut registry = VoiceRegistry::load(&root)?;
    registry.remove(&name, !options.flag("keep-file"))?;
    Ok(protocol::success(json!({
        "removed": name,
        "registry": root.to_string_lossy(),
    })))
}

fn command_devices(options: &Options) -> Result<String> {
    options.restrict("devices", &[], &[])?;
    let devices = audio_out::devices()?;
    let list: Vec<Value> = devices
        .iter()
        .map(|device| {
            json!({
                "name": device.name,
                "default": device.is_default,
                "channels": device.channels,
                "sample_rate": device.sample_rate,
            })
        })
        .collect();
    Ok(protocol::success(json!({
        "count": list.len(),
        "devices": list,
    })))
}

fn command_status(options: &Options) -> Result<String> {
    options.restrict("status", &["cache", "voice-registry"], &[])?;
    let manifest = Manifest::load();
    let cache = options.cache();
    let folder = model::revision_folder(&cache, &manifest);
    let root = options.registry(&cache);
    let registry = VoiceRegistry::load(&root).unwrap_or_default();
    let mut cached = Vec::new();
    for quantization in manifest.quantization_names() {
        let files = manifest.files_for(quantization);
        if files.iter().all(|entry| {
            std::fs::metadata(folder.join(&entry.path))
                .map(|metadata| metadata.len() == entry.size)
                .unwrap_or(false)
        }) {
            cached.push(quantization.clone());
        }
    }
    Ok(protocol::success(json!({
        "cache_folder": cache.to_string_lossy(),
        "model": {
            "uri": protocol::MODEL_URI,
            "revision": manifest.revision,
            "folder": folder.to_string_lossy(),
            "cached_quantizations": cached,
        },
        "voices": registry.voices.len(),
        "jobs": [],
    })))
}

fn job_id(options: &Options, prefix: &str) -> String {
    if let Some(request_id) = options.get("request-id") {
        if !request_id.trim().is_empty() {
            return request_id.to_string();
        }
    }
    let millis = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or(0);
    format!("{prefix}-{millis}-{}", std::process::id())
}

mod doctor;
mod serve;
mod synthesize;

use self::serve::command_serve;
use self::synthesize::command_synthesize;
