//! `doctor`: inspect the runtime, cache, model and audio environment.
//!
//! `doctor` always reports through the normal envelope and exits 0 when it ran;
//! `value.ok` carries the health verdict so a caller can decide what to do.

use serde_json::{json, Value};

use super::{Options, synthesize::environment};
use crate::audio_out;
use crate::chunker;
use crate::error::Result;
use crate::model::{self, Manifest, VerifyMode};
use crate::voice::VoiceRegistry;
use crate::wav;

pub(super) fn command_doctor(options: &Options) -> Result<String> {
    options.restrict("doctor", &["cache", "voice", "quantization", "voice-registry"], &["verify"])?;
    let manifest = Manifest::load();
    let cache = options.cache();
    let quantization = model::normalize_quantization(&manifest, options.get("quantization").unwrap_or(""))?;
    let mut checks: Vec<Value> = Vec::new();
    let mut healthy = true;

    checks.push(json!({
        "name": "cli",
        "status": "passed",
        "detail": {
            "version": env!("CARGO_PKG_VERSION"),
            "protocol": crate::protocol::PROTOCOL,
            "platform": std::env::consts::OS,
            "architecture": std::env::consts::ARCH,
            "threads": std::thread::available_parallelism().map(|value| value.get()).unwrap_or(1),
        },
    }));

    match environment() {
        Ok(_) => checks.push(json!({
            "name": "onnxruntime",
            "status": "passed",
            "detail": {"build": ort::info()},
        })),
        Err(error) => {
            healthy = false;
            checks.push(json!({
                "name": "onnxruntime",
                "status": "failed",
                "detail": {"code": error.code, "message": error.message},
            }));
        }
    }

    let folder = model::revision_folder(&cache, &manifest);
    let writable = probe_writable(&cache);
    match writable {
        Ok(()) => checks.push(json!({
            "name": "cache_folder",
            "status": "passed",
            "detail": {"path": cache.to_string_lossy(), "writable": true},
        })),
        Err(message) => {
            healthy = false;
            checks.push(json!({
                "name": "cache_folder",
                "status": "failed",
                "detail": {"path": cache.to_string_lossy(), "message": message},
            }));
        }
    }

    let mode = if options.flag("verify") { VerifyMode::Checksum } else { VerifyMode::Size };
    match model::verify(&manifest, &folder, &quantization, mode) {
        Ok(report) => checks.push(json!({
            "name": "model",
            "status": "passed",
            "detail": {
                "quantization": quantization,
                "folder": folder.to_string_lossy(),
                "files": report.checked,
                "bytes": report.bytes,
                "verified": match mode { VerifyMode::Checksum => "sha256", VerifyMode::Size => "size" },
            },
        })),
        Err(error) => {
            checks.push(json!({
                "name": "model",
                "status": "skipped",
                "detail": {
                    "quantization": quantization,
                    "folder": folder.to_string_lossy(),
                    "code": error.code,
                    "message": error.message,
                    "remedy": "chatterbox-tts download-model",
                },
            }));
        }
    }

    let registry_root = options.registry(&cache);
    match VoiceRegistry::load(&registry_root) {
        Ok(registry) => {
            let mut detail = json!({
                "registry": registry_root.to_string_lossy(),
                "voices": registry.voices.keys().cloned().collect::<Vec<String>>(),
            });
            match options.get("voice") {
                Some(specification) => match registry.resolve(Some(specification)) {
                    Ok(file) => match wav::read_mono_24k(&file) {
                        Ok(samples) => {
                            detail["resolved"] = json!(file.to_string_lossy());
                            detail["duration_ms"] = json!(wav::duration_ms(samples.len()));
                            checks.push(json!({
                                "name": "voice",
                                "status": "passed",
                                "detail": detail,
                            }));
                        }
                        Err(error) => {
                            healthy = false;
                            checks.push(json!({
                                "name": "voice",
                                "status": "failed",
                                "detail": {"code": error.code, "message": error.message},
                            }));
                        }
                    },
                    Err(error) => checks.push(json!({
                        "name": "voice",
                        "status": "skipped",
                        "detail": {"code": error.code, "message": error.message},
                    })),
                },
                None => checks.push(json!({"name": "voice", "status": "passed", "detail": detail})),
            }
        }
        Err(error) => {
            healthy = false;
            checks.push(json!({
                "name": "voice_registry",
                "status": "failed",
                "detail": {"code": error.code, "message": error.message},
            }));
        }
    }

    match audio_out::devices() {
        Ok(devices) => checks.push(json!({
            "name": "audio_output",
            "status": if devices.is_empty() { "skipped" } else { "passed" },
            "detail": {
                "count": devices.len(),
                "default": devices.iter().find(|device| device.is_default).map(|device| device.name.clone()),
            },
        })),
        Err(error) => checks.push(json!({
            "name": "audio_output",
            "status": "skipped",
            "detail": {"code": error.code, "message": error.message},
        })),
    }

    let sample = chunker::chunk("Chatterbox Turbo speaks English text.", 300);
    checks.push(json!({
        "name": "chunker",
        "status": if sample.len() == 1 { "passed" } else { "failed" },
        "detail": {"chunks": sample.len()},
    }));

    Ok(crate::protocol::success(json!({
        "ok": healthy,
        "checks": checks,
        "cache_folder": cache.to_string_lossy(),
        "model_revision": manifest.revision,
    })))
}

fn probe_writable(folder: &std::path::Path) -> std::result::Result<(), String> {
    std::fs::create_dir_all(folder).map_err(|error| error.to_string())?;
    let probe = folder.join(format!(".doctor-{}", std::process::id()));
    std::fs::write(&probe, b"probe").map_err(|error| error.to_string())?;
    let _ = std::fs::remove_file(&probe);
    Ok(())
}
