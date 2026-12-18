//! Pinned model assets: manifest, cache layout, download and verification.
//!
//! The manifest is compiled into the executable so a released CLI can never
//! drift from the model revision it was tested against. Downloads always use the
//! pinned revision and are verified against the pinned SHA-256 before the file
//! is moved into the cache.

use std::path::{Path, PathBuf};

use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::error::{CliError, Result};
use crate::protocol::MODEL_URI;

pub const MANIFEST: &str = include_str!("../model-manifest.json");
pub const ASSETS: &[&str] = &[
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
];

#[derive(Debug, Clone, Deserialize)]
pub struct FileEntry {
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct KvCacheSpec {
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub dtype: std::collections::BTreeMap<String, String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Tokens {
    pub start: i64,
    pub stop: i64,
    pub silence: i64,
    pub endoftext: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub schema: i64,
    pub model: String,
    pub revision: String,
    pub sample_rate: u32,
    pub quantizations: Vec<String>,
    pub default_quantization: String,
    pub graph_suffix: std::collections::BTreeMap<String, String>,
    pub kv_cache: KvCacheSpec,
    pub tokens: Tokens,
    pub files: Vec<FileEntry>,
}

impl Manifest {
    pub fn load() -> Manifest {
        serde_json::from_str(MANIFEST).expect("compiled model manifest is valid JSON")
    }

    pub fn quantization_names(&self) -> &[String] {
        &self.quantizations
    }

    /// Model files required for one quantization, in a stable order.
    pub fn files_for(&self, quantization: &str) -> Vec<&FileEntry> {
        let suffix = self.graph_suffix.get(quantization).map(String::as_str).unwrap_or("");
        let wanted: Vec<String> = ["speech_encoder", "embed_tokens", "language_model", "conditional_decoder"]
            .iter()
            .flat_map(|graph| {
                let base = format!("onnx/{graph}{suffix}");
                [format!("{base}.onnx"), format!("{base}.onnx_data")]
            })
            .chain(ASSETS.iter().map(|asset| asset.to_string()))
            .collect();
        wanted
            .iter()
            .filter_map(|path| self.files.iter().find(|entry| &entry.path == path))
            .collect()
    }

    pub fn total_bytes(&self, quantization: &str) -> u64 {
        self.files_for(quantization).iter().map(|entry| entry.size).sum()
    }

    pub fn kv_dtype(&self, quantization: &str) -> &str {
        self.kv_cache
            .dtype
            .get(quantization)
            .map(String::as_str)
            .unwrap_or("f32")
    }
}

/// Default cache folder, overridable with `CHATTERBOX_TTS_CACHE`.
pub fn default_cache_folder() -> PathBuf {
    if let Some(value) = std::env::var_os("CHATTERBOX_TTS_CACHE") {
        if !value.is_empty() {
            return PathBuf::from(value);
        }
    }
    if cfg!(target_os = "macos") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join("Library/Application Support/ChatterboxTTS");
        }
    } else if cfg!(target_os = "windows") {
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            return PathBuf::from(local).join("ChatterboxTTS");
        }
    }
    if let Some(cache) = std::env::var_os("XDG_CACHE_HOME") {
        return PathBuf::from(cache).join("chatterbox-tts");
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home).join(".cache/chatterbox-tts");
    }
    PathBuf::from(".chatterbox-tts")
}

pub fn resolve_cache(explicit: Option<&Path>) -> PathBuf {
    explicit.map(Path::to_path_buf).unwrap_or_else(default_cache_folder)
}

/// Where one pinned revision lives inside the cache folder.
pub fn revision_folder(cache: &Path, manifest: &Manifest) -> PathBuf {
    let model = manifest.model.split('/').next_back().unwrap_or("chatterbox-turbo-ONNX");
    cache.join("models").join(model).join(&manifest.revision)
}

#[derive(Debug, Clone)]
pub struct ModelPaths {
    pub folder: PathBuf,
    pub quantization: String,
    pub tokenizer: PathBuf,
    pub speech_encoder: PathBuf,
    pub embed_tokens: PathBuf,
    pub language_model: PathBuf,
    pub decoder: PathBuf,
}

impl ModelPaths {
    pub fn new(folder: PathBuf, quantization: &str, manifest: &Manifest) -> Self {
        let suffix = manifest.graph_suffix.get(quantization).map(String::as_str).unwrap_or("");
        let graph = |name: &str| folder.join(format!("onnx/{name}{suffix}.onnx"));
        Self {
            tokenizer: folder.join("tokenizer.json"),
            speech_encoder: graph("speech_encoder"),
            embed_tokens: graph("embed_tokens"),
            language_model: graph("language_model"),
            decoder: graph("conditional_decoder"),
            folder,
            quantization: quantization.to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyMode {
    /// Cheap presence + size check used on the hot path.
    Size,
    /// Full SHA-256 verification used by `download-model` and `doctor`.
    Checksum,
}

#[derive(Debug, Clone, Default)]
pub struct VerifyReport {
    pub checked: usize,
    pub bytes: u64,
}

pub fn verify(manifest: &Manifest, folder: &Path, quantization: &str, mode: VerifyMode) -> Result<VerifyReport> {
    let mut report = VerifyReport::default();
    for entry in manifest.files_for(quantization) {
        let path = folder.join(&entry.path);
        let metadata = std::fs::metadata(&path).map_err(|error| {
            CliError::runtime(
                "model_not_cached",
                format!("model file {} is missing: {error}", entry.path),
            )
            .field("cache_folder".to_string())
        })?;
        if metadata.len() != entry.size {
            return Err(CliError::runtime(
                "model_corrupt",
                format!(
                    "model file {} has {} bytes, expected {}",
                    entry.path,
                    metadata.len(),
                    entry.size
                ),
            ));
        }
        report.checked += 1;
        report.bytes += metadata.len();
        if mode == VerifyMode::Checksum {
            let actual = sha256_file(&path)?;
            if actual != entry.sha256 {
                return Err(CliError::runtime(
                    "model_corrupt",
                    format!("model file {} failed SHA-256 verification", entry.path),
                ));
            }
        }
    }
    Ok(report)
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    std::io::copy(&mut file, &mut hasher)?;
    Ok(hex(&hasher.finalize()))
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex(&hasher.finalize())
}

fn hex(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        text.push_str(&format!("{byte:02x}"));
    }
    text
}

/// Validate the requested quantization name.
pub fn normalize_quantization(manifest: &Manifest, requested: &str) -> Result<String> {
    let requested = if requested.is_empty() { manifest.default_quantization.clone() } else { requested.to_string() };
    if manifest.quantizations.contains(&requested) {
        Ok(requested)
    } else {
        Err(CliError::usage(
            "unsupported_quantization",
            format!(
                "quantization `{requested}` is not available; use one of {}",
                manifest.quantizations.join(", ")
            ),
        )
        .field("quantization".to_string()))
    }
}

/// Ensure every file for `quantization` is present (downloading when allowed).
///
/// `progress` receives `(path, received_bytes, total_bytes)` while downloading.
pub fn ensure(
    manifest: &Manifest,
    cache: &Path,
    quantization: &str,
    download: bool,
    progress: &mut dyn FnMut(&str, u64, u64),
) -> Result<ModelPaths> {
    let folder = revision_folder(cache, manifest);
    let paths = ModelPaths::new(folder.clone(), quantization, manifest);
    let missing: Vec<&FileEntry> = manifest
        .files_for(quantization)
        .into_iter()
        .filter(|entry| {
            std::fs::metadata(folder.join(&entry.path))
                .map(|metadata| metadata.len() != entry.size)
                .unwrap_or(true)
        })
        .collect();
    if missing.is_empty() {
        verify(manifest, &folder, quantization, VerifyMode::Size)?;
        return Ok(paths);
    }
    if !download {
        let names: Vec<&str> = missing.iter().take(3).map(|entry| entry.path.as_str()).collect();
        return Err(CliError::runtime(
            "model_not_cached",
            format!(
                "{} model files are missing (for example {}); run `chatterbox-tts download-model` first",
                missing.len(),
                names.join(", ")
            ),
        )
        .field("cache_folder".to_string()));
    }
    std::fs::create_dir_all(folder.join("onnx"))?;
    for entry in manifest.files_for(quantization) {
        let destination = folder.join(&entry.path);
        let current = std::fs::metadata(&destination).map(|metadata| metadata.len()).unwrap_or(0);
        if current == entry.size {
            continue;
        }
        download_file(manifest, entry, &destination, progress)?;
    }
    verify(manifest, &folder, quantization, VerifyMode::Checksum)?;
    Ok(paths)
}

fn download_file(
    manifest: &Manifest,
    entry: &FileEntry,
    destination: &Path,
    progress: &mut dyn FnMut(&str, u64, u64),
) -> Result<()> {
    let model = manifest.model.clone();
    let url = format!(
        "https://huggingface.co/{model}/resolve/{}/{}",
        manifest.revision, entry.path
    );
    let temporary = destination.with_extension(format!(
        "{}.part",
        destination.extension().map(|value| value.to_string_lossy().to_string()).unwrap_or_default()
    ));
    let mut response = ureq::get(&url)
        .header("User-Agent", concat!("chatterbox-tts/", env!("CARGO_PKG_VERSION")))
        .call()
        .map_err(|error| {
            CliError::runtime(
                "model_download_failed",
                format!("cannot download {}: {error}", entry.path),
            )
        })?;
    let status = response.status();
    if !status.is_success() {
        return Err(CliError::runtime(
            "model_download_failed",
            format!("cannot download {}: HTTP {status}", entry.path),
        ));
    }
    {
        let mut file = std::fs::File::create(&temporary)?;
        let mut reader = response.body_mut().as_reader();
        let mut chunk = vec![0u8; 1 << 20];
        let mut received = 0u64;
        loop {
            let read = std::io::Read::read(&mut reader, &mut chunk)?;
            if read == 0 {
                break;
            }
            std::io::Write::write_all(&mut file, &chunk[..read])?;
            received += read as u64;
            progress(&entry.path, received, entry.size);
        }
    }
    let actual_size = std::fs::metadata(&temporary)?.len();
    if actual_size != entry.size {
        let _ = std::fs::remove_file(&temporary);
        return Err(CliError::runtime(
            "model_download_failed",
            format!("{} has {actual_size} bytes, expected {}", entry.path, entry.size),
        ));
    }
    let actual_hash = sha256_file(&temporary)?;
    if actual_hash != entry.sha256 {
        let _ = std::fs::remove_file(&temporary);
        return Err(CliError::runtime(
            "model_corrupt",
            format!("{} failed SHA-256 verification after download", entry.path),
        ));
    }
    std::fs::rename(&temporary, destination)?;
    Ok(())
}

pub fn model_uri() -> &'static str {
    MODEL_URI
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_is_self_consistent() {
        let manifest = Manifest::load();
        assert_eq!(manifest.schema, 1);
        assert_eq!(manifest.model, "ResembleAI/chatterbox-turbo-ONNX");
        assert_eq!(manifest.revision.len(), 40);
        for quantization in &manifest.quantizations {
            let files = manifest.files_for(quantization);
            assert_eq!(files.len(), 13, "unexpected file count for {quantization}");
            assert!(manifest.total_bytes(quantization) > 0);
        }
        assert!(manifest.quantizations.contains(&manifest.default_quantization));
    }

    #[test]
    fn unknown_quantization_is_rejected_by_name() {
        let manifest = Manifest::load();
        let error = normalize_quantization(&manifest, "q2").unwrap_err();
        assert_eq!(error.code, "unsupported_quantization");
        assert_eq!(error.field.as_deref(), Some("quantization"));
    }
}
