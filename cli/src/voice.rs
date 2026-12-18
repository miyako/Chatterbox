//! Reference voices: local registry, resolution and audio preparation.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{CliError, Result};
use crate::model::sha256_file;
use crate::wav;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceEntry {
    pub file: String,
    pub sha256: String,
    pub duration_ms: u64,
    pub sample_rate: u32,
    pub added_epoch_ms: u128,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VoiceRegistry {
    #[serde(default = "schema_version")]
    pub schema: i64,
    #[serde(default)]
    pub voices: BTreeMap<String, VoiceEntry>,
    #[serde(skip)]
    pub root: PathBuf,
}

fn schema_version() -> i64 {
    1
}

pub fn default_registry(cache: &Path) -> PathBuf {
    match std::env::var_os("CHATTERBOX_TTS_VOICES") {
        Some(value) if !value.is_empty() => PathBuf::from(value),
        _ => cache.join("voices"),
    }
}

fn registry_file(root: &Path) -> PathBuf {
    root.join("voices.json")
}

impl VoiceRegistry {
    pub fn load(root: &Path) -> Result<VoiceRegistry> {
        let path = registry_file(root);
        let mut registry = match std::fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str::<VoiceRegistry>(&text).map_err(|error| {
                CliError::runtime(
                    "invalid_voice_registry",
                    format!("{} is not a valid voice registry: {error}", path.display()),
                )
            })?,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => VoiceRegistry::default(),
            Err(error) => return Err(error.into()),
        };
        registry.schema = schema_version();
        registry.root = root.to_path_buf();
        Ok(registry)
    }

    pub fn save(&self) -> Result<()> {
        std::fs::create_dir_all(&self.root)?;
        let text = serde_json::to_string_pretty(self)?;
        let path = registry_file(&self.root);
        let temporary = path.with_extension("json.part");
        std::fs::write(&temporary, text + "\n")?;
        std::fs::rename(&temporary, &path)?;
        Ok(())
    }

    pub fn audio_path(&self, name: &str) -> PathBuf {
        self.root.join("audio").join(format!("{name}.wav"))
    }

    pub fn add(&mut self, name: &str, source: &Path) -> Result<&VoiceEntry> {
        validate_name(name)?;
        if !source.is_file() {
            return Err(CliError::usage(
                "voice_file_not_found",
                format!("{} does not exist or is not a file", source.display()),
            )
            .field("file".to_string()));
        }
        let samples = wav::read_mono_24k(source)?;
        let destination = self.audio_path(name);
        if let Some(parent) = destination.parent() {
            std::fs::create_dir_all(parent)?;
        }
        // Store a normalised 24 kHz mono copy so later runs need no resampling.
        wav::write_wav(&destination, &samples)?;
        let entry = VoiceEntry {
            file: destination.to_string_lossy().to_string(),
            sha256: sha256_file(&destination)?,
            duration_ms: wav::duration_ms(samples.len()),
            sample_rate: wav::SAMPLE_RATE,
            added_epoch_ms: epoch_millis(),
        };
        self.voices.insert(name.to_string(), entry);
        self.save()?;
        Ok(self.voices.get(name).expect("just inserted"))
    }

    pub fn remove(&mut self, name: &str, delete_audio: bool) -> Result<bool> {
        validate_name(name)?;
        let Some(entry) = self.voices.remove(name) else {
            return Err(CliError::usage(
                "voice_not_found",
                format!("no voice named `{name}` is registered"),
            )
            .field("voice".to_string()));
        };
        if delete_audio {
            let path = PathBuf::from(&entry.file);
            if path.starts_with(&self.root) {
                let _ = std::fs::remove_file(path);
            }
        }
        self.save()?;
        Ok(true)
    }

    /// Resolve a voice specification (registry name or WAV path) to a file.
    pub fn resolve(&self, specification: Option<&str>) -> Result<PathBuf> {
        let Some(specification) = specification.filter(|value| !value.trim().is_empty()) else {
            return Err(CliError::runtime(
                "reference_voice_required",
                "no reference voice was supplied; pass `voice` as a registered name or a WAV path",
            )
            .field("voice".to_string()));
        };
        if let Some(entry) = self.voices.get(specification) {
            let path = PathBuf::from(&entry.file);
            if !path.is_file() {
                return Err(CliError::runtime(
                    "voice_file_missing",
                    format!("registered voice `{specification}` points to a missing file: {}", entry.file),
                )
                .field("voice".to_string()));
            }
            return Ok(path);
        }
        let candidate = PathBuf::from(specification);
        if candidate.is_file() {
            return Ok(candidate);
        }
        let mut known: Vec<&str> = self.voices.keys().map(String::as_str).collect();
        known.sort_unstable();
        let suffix = if known.is_empty() {
            "no voices are registered".to_string()
        } else {
            format!("registered voices: {}", known.join(", "))
        };
        Err(CliError::usage(
            "voice_not_found",
            format!("`{specification}` is neither a registered voice nor an existing WAV file; {suffix}"),
        )
        .field("voice".to_string()))
    }
}

fn validate_name(name: &str) -> Result<()> {
    let valid = !name.is_empty()
        && name.len() <= 64
        && name
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || matches!(character, '-' | '_'));
    if valid {
        Ok(())
    } else {
        Err(CliError::usage(
            "invalid_voice_name",
            format!("voice name `{name}` must be 1-64 ASCII letters, digits, hyphens or underscores"),
        )
        .field("name".to_string()))
    }
}

fn epoch_millis() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_round_trips_and_resolves_paths() {
        let root = std::env::temp_dir().join(format!("chatterbox-tts-registry-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mut registry = VoiceRegistry::load(&root).expect("load empty");
        assert!(registry.resolve(Some("missing")).is_err());

        let source = root.join("source.wav");
        std::fs::create_dir_all(&root).expect("mkdir");
        let samples: Vec<f32> = (0..24_000).map(|index| (index as f32 * 0.05).sin() * 0.2).collect();
        wav::write_wav(&source, &samples).expect("write wav");

        let entry = registry.add("narration", &source).expect("add").clone();
        assert_eq!(entry.duration_ms, 1000);
        let resolved = registry.resolve(Some("narration")).expect("resolve");
        assert_eq!(resolved, registry.audio_path("narration"));

        let reloaded = VoiceRegistry::load(&root).expect("reload");
        assert!(reloaded.voices.contains_key("narration"));

        registry.remove("narration", true).expect("remove");
        assert!(!registry.audio_path("narration").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_names_with_separators() {
        assert_eq!(validate_name("../escape").unwrap_err().code, "invalid_voice_name");
        assert!(validate_name("ok-name_1").is_ok());
    }
}
