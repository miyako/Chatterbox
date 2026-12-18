//! Wire protocol: request validation, JSON Lines events and result envelopes.
//!
//! Every command except `--version` prints one terminal envelope:
//!
//! ```text
//! {"protocol":1,"ok":true,"value":{...}}
//! ```
//!
//! `synthesize` (and `serve`) additionally print one JSON Lines event per state
//! change *before* the terminal envelope. Failures print a single envelope to
//! stderr and exit with a status that names the failure class.

use std::path::PathBuf;

use serde_json::{json, Map, Value};

use crate::engine::SamplingParams;
use crate::error::{CliError, Result};

pub const PROTOCOL: i64 = 1;
pub const MODEL_URI: &str = "hf://ResembleAI/chatterbox-turbo-ONNX";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamingMode {
    None,
    Sentence,
}

impl StreamingMode {
    pub fn as_str(self) -> &'static str {
        match self {
            StreamingMode::None => "none",
            StreamingMode::Sentence => "sentence",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputMode {
    File,
    Device,
    Both,
}

impl OutputMode {
    pub fn as_str(self) -> &'static str {
        match self {
            OutputMode::File => "file",
            OutputMode::Device => "device",
            OutputMode::Both => "both",
        }
    }
}

#[derive(Debug, Clone)]
pub struct OutputRequest {
    pub mode: OutputMode,
    pub file: Option<PathBuf>,
    pub device: Option<String>,
    pub overwrite: bool,
}

#[derive(Debug, Clone)]
pub struct Request {
    pub request_id: String,
    pub text: String,
    pub quantization: String,
    pub streaming: StreamingMode,
    pub output: OutputRequest,
    pub voice: Option<String>,
    pub cache_folder: Option<PathBuf>,
    pub voice_registry: Option<PathBuf>,
    pub max_chunk_chars: usize,
    pub sampling: SamplingParams,
    pub threads: Option<usize>,
}

const KNOWN_FIELDS: &[&str] = &[
    "protocol", "request_id", "operation", "text", "model", "language", "quantization",
    "provider", "voice", "rate", "temperature", "top_k", "top_p", "repetition_penalty",
    "max_new_tokens", "seed", "streaming", "watermark", "output", "cache_folder",
    "voice_registry", "max_chunk_chars", "threads",
];

fn required<T>(value: Option<T>, field: &str) -> Result<T> {
    value.ok_or_else(|| {
        CliError::usage("invalid_request", format!("`{field}` is required"))
            .field(field.to_string())
    })
}

fn type_error(field: &str, expected: &str, found: &Value) -> CliError {
    let found_kind = match found {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    };
    CliError::usage(
        "invalid_request",
        format!("`{field}` must be {expected}, found {found_kind}"),
    )
    .field(field.to_string())
}

fn number(source: &Map<String, Value>, field: &str, minimum: f64, maximum: f64, default: f64) -> Result<f64> {
    match source.get(field) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(value)) => {
            let value = value.as_f64().unwrap_or(default);
            if value < minimum || value > maximum || value.is_nan() {
                return Err(CliError::usage(
                    "invalid_request",
                    format!("`{field}` must be within {minimum}..={maximum}, found {value}"),
                )
                .field(field.to_string()));
            }
            Ok(value)
        }
        Some(other) => Err(type_error(field, "a number", other)),
    }
}

fn integer(source: &Map<String, Value>, field: &str, minimum: i64, maximum: i64, default: i64) -> Result<i64> {
    match source.get(field) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(value)) => {
            let value = value.as_i64().ok_or_else(|| {
                CliError::usage("invalid_request", format!("`{field}` must be an integer, found {value}"))
                    .field(field.to_string())
            })?;
            if value < minimum || value > maximum {
                return Err(CliError::usage(
                    "invalid_request",
                    format!("`{field}` must be within {minimum}..={maximum}, found {value}"),
                )
                .field(field.to_string()));
            }
            Ok(value)
        }
        Some(other) => Err(type_error(field, "an integer", other)),
    }
}

fn text_field<'a>(source: &'a Map<String, Value>, field: &str) -> Result<Option<&'a str>> {
    match source.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.as_str())),
        Some(other) => Err(type_error(field, "a string", other)),
    }
}

impl Request {
    pub fn parse(source: &str) -> Result<Request> {
        let value: Value = serde_json::from_str(source).map_err(|error| {
            CliError::usage("invalid_request", format!("request is not valid JSON: {error}"))
                .field("request".to_string())
        })?;
        let object = value.as_object().ok_or_else(|| {
            CliError::usage("invalid_request", "request must be a JSON object").field("request".to_string())
        })?;
        for key in object.keys() {
            if !KNOWN_FIELDS.contains(&key.as_str()) {
                return Err(CliError::usage(
                    "invalid_request",
                    format!("`{key}` is not a supported request field"),
                )
                .field(key.clone()));
            }
        }
        match object.get("protocol") {
            None => {}
            Some(Value::Number(number)) if number.as_i64() == Some(PROTOCOL) => {}
            Some(Value::Number(number)) => {
                return Err(CliError::usage(
                    "invalid_protocol",
                    format!("unsupported protocol version {}, expected {PROTOCOL}", number),
                )
                .field("protocol".to_string()))
            }
            Some(other) => return Err(type_error("protocol", "an integer", other)),
        }
        if let Some(operation) = text_field(object, "operation")? {
            if operation != "synthesize" {
                return Err(CliError::usage(
                    "unsupported_operation",
                    format!("unsupported operation `{operation}`; expected `synthesize`"),
                )
                .field("operation".to_string()));
            }
        }
        if let Some(language) = text_field(object, "language")? {
            if !language.eq_ignore_ascii_case("en") {
                return Err(CliError::usage(
                    "unsupported_language",
                    format!("unsupported language `{language}`; the Turbo model is English only"),
                )
                .field("language".to_string()));
            }
        }
        if let Some(model) = text_field(object, "model")? {
            if model != MODEL_URI && !model.starts_with("hf://ResembleAI/chatterbox-turbo") {
                return Err(CliError::usage(
                    "unsupported_model",
                    format!("unsupported model `{model}`; only {MODEL_URI} is available"),
                )
                .field("model".to_string()));
            }
        }
        if let Some(provider) = text_field(object, "provider")? {
            if !matches!(provider, "auto" | "cpu") {
                return Err(CliError::usage(
                    "unsupported_provider",
                    format!("provider `{provider}` is not available; use `auto` or `cpu`"),
                )
                .field("provider".to_string()));
            }
        }
        let rate = number(object, "rate", 0.5, 2.0, 1.0)?;
        if (rate - 1.0).abs() > f64::EPSILON {
            return Err(CliError::usage(
                "unsupported_option",
                format!("rate {rate} is not supported; v1 produces identity-rate audio"),
            )
            .field("rate".to_string()));
        }
        if let Some(watermark) = object.get("watermark") {
            match watermark {
                Value::Bool(false) | Value::Null => {}
                Value::Bool(true) => {
                    return Err(CliError::usage(
                        "watermark_unavailable",
                        "watermarking is not implemented in this build; send `watermark: false`",
                    )
                    .field("watermark".to_string()))
                }
                other => return Err(type_error("watermark", "a boolean", other)),
            }
        }
        let quantization = text_field(object, "quantization")?.unwrap_or("q4").to_string();
        let streaming = match text_field(object, "streaming")?.unwrap_or("sentence") {
            "none" => StreamingMode::None,
            "sentence" => StreamingMode::Sentence,
            other => {
                return Err(CliError::usage(
                    "unsupported_option",
                    format!("streaming `{other}` is not supported; use `none` or `sentence`"),
                )
                .field("streaming".to_string()))
            }
        };
        let output = parse_output(object)?;
        let text = text_field(object, "text")?.unwrap_or_default().trim().to_string();
        if text.is_empty() {
            return Err(CliError::usage("invalid_request", "`text` must not be empty")
                .field("text".to_string()));
        }
        if text.chars().count() > 5_000 {
            return Err(CliError::usage(
                "invalid_request",
                format!("`text` has {} characters; the limit is 5000", text.chars().count()),
            )
            .field("text".to_string()));
        }
        let sampling = SamplingParams {
            temperature: number(object, "temperature", 0.0, 2.0, 0.8)? as f32,
            top_k: integer(object, "top_k", 0, 10_000, 1000)? as usize,
            top_p: number(object, "top_p", 0.0, 1.0, 0.95)? as f32,
            repetition_penalty: number(object, "repetition_penalty", 0.5, 3.0, 1.2)? as f32,
            max_new_tokens: integer(object, "max_new_tokens", 1, 4096, 1024)? as usize,
            seed: integer(object, "seed", 0, i64::MAX, 0)? as u64,
        };
        let request_id = text_field(object, "request_id")?.unwrap_or("").to_string();
        Ok(Request {
            request_id,
            text,
            quantization,
            streaming,
            output,
            voice: text_field(object, "voice")?.map(str::to_string),
            cache_folder: text_field(object, "cache_folder")?.map(PathBuf::from),
            voice_registry: text_field(object, "voice_registry")?.map(PathBuf::from),
            max_chunk_chars: integer(object, "max_chunk_chars", 16, 2000, 300)? as usize,
            sampling,
            threads: match object.get("threads") {
                None | Some(Value::Null) => None,
                Some(_) => Some(integer(object, "threads", 1, 256, 1)? as usize),
            },
        })
    }
}

fn parse_output(object: &Map<String, Value>) -> Result<OutputRequest> {
    let Some(Value::Object(output)) = object.get("output") else {
        if let Some(other) = object.get("output") {
            if !other.is_null() {
                return Err(type_error("output", "an object", other));
            }
        }
        return Ok(OutputRequest {
            mode: OutputMode::File,
            file: Some(required_file(object)?),
            device: None,
            overwrite: false,
        });
    };
    for key in output.keys() {
        if !matches!(key.as_str(), "mode" | "file" | "device" | "overwrite") {
            return Err(CliError::usage(
                "invalid_request",
                format!("`output.{key}` is not a supported field"),
            )
            .field(format!("output.{key}")));
        }
    }
    let mode = match output.get("mode") {
        None | Some(Value::Null) => OutputMode::File,
        Some(Value::String(value)) => match value.as_str() {
            "file" => OutputMode::File,
            "device" => OutputMode::Device,
            "both" => OutputMode::Both,
            other => {
                return Err(CliError::usage(
                    "invalid_request",
                    format!("`output.mode` must be file, device or both; found `{other}`"),
                )
                .field("output.mode".to_string()))
            }
        },
        Some(other) => return Err(type_error("output.mode", "a string", other)),
    };
    let file = match output.get("file") {
        None | Some(Value::Null) => None,
        Some(Value::String(value)) if !value.trim().is_empty() => Some(PathBuf::from(value)),
        Some(Value::String(_)) => {
            return Err(CliError::usage("invalid_request", "`output.file` must not be empty")
                .field("output.file".to_string()))
        }
        Some(other) => return Err(type_error("output.file", "a string", other)),
    };
    if mode != OutputMode::Device && file.is_none() {
        return Err(CliError::usage(
            "invalid_request",
            format!("`output.file` is required when `output.mode` is `{}`", mode.as_str()),
        )
        .field("output.file".to_string()));
    }
    let overwrite = match output.get("overwrite") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(value)) => *value,
        Some(other) => return Err(type_error("output.overwrite", "a boolean", other)),
    };
    Ok(OutputRequest {
        mode,
        file,
        device: text_field(output, "device")?.map(str::to_string),
        overwrite,
    })
}

/// `output.file` may also be passed at the top level as `file` for convenience.
fn required_file(object: &Map<String, Value>) -> Result<PathBuf> {
    match object.get("file") {
        Some(Value::String(value)) if !value.trim().is_empty() => Ok(PathBuf::from(value)),
        _ => Err(CliError::usage(
            "invalid_request",
            "`output.file` is required to write audio",
        )
        .field("output.file".to_string())),
    }
}

/// Print one JSON Lines event to stdout.
#[derive(Debug, Clone)]
pub struct Emitter {
    pub job_id: String,
}

impl Emitter {
    pub fn new(job_id: String) -> Self {
        Self { job_id }
    }

    pub fn event(&self, name: &str, extra: Value) {
        let mut event = Map::new();
        event.insert("protocol".into(), PROTOCOL.into());
        event.insert("event".into(), name.into());
        event.insert("job_id".into(), self.job_id.clone().into());
        if let Value::Object(fields) = extra {
            for (key, value) in fields {
                event.insert(key, value);
            }
        }
        println!("{}", Value::Object(event));
        use std::io::Write;
        let _ = std::io::stdout().flush();
    }
}

pub fn success(value: Value) -> String {
    let envelope = json!({"protocol": PROTOCOL, "ok": true, "value": value});
    format!("{envelope}\n")
}

pub fn version_value() -> Value {
    json!({"protocol": PROTOCOL, "version": env!("CARGO_PKG_VERSION")})
}

/// `--version` keeps the template's exact single-object shape.
pub fn version_line() -> String {
    format!("{}\n", version_value())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Result<Request> {
        Request::parse(text)
    }

    #[test]
    fn accepts_a_minimal_request() {
        let request = parse(r#"{"text":"Hello","output":{"file":"/tmp/a.wav"}}"#).expect("valid");
        assert_eq!(request.text, "Hello");
        assert_eq!(request.quantization, "q4");
        assert_eq!(request.output.mode, OutputMode::File);
    }

    #[test]
    fn rejects_unknown_fields_naming_them() {
        let error = parse(r#"{"text":"Hello","nope":1,"output":{"file":"/tmp/a.wav"}}"#).unwrap_err();
        assert_eq!(error.code, "invalid_request");
        assert_eq!(error.field.as_deref(), Some("nope"));
    }

    #[test]
    fn rejects_empty_text_and_missing_file() {
        assert_eq!(parse(r#"{"text":"  "}"#).unwrap_err().code, "invalid_request");
        assert_eq!(parse(r#"{"text":"x"}"#).unwrap_err().field.as_deref(), Some("output.file"));
    }

    #[test]
    fn rejects_unsupported_options_explicitly() {
        let rate = parse(r#"{"text":"x","rate":1.5,"output":{"file":"/tmp/a.wav"}}"#).unwrap_err();
        assert_eq!(rate.code, "unsupported_option");
        let watermark = parse(r#"{"text":"x","watermark":true,"output":{"file":"/tmp/a.wav"}}"#).unwrap_err();
        assert_eq!(watermark.code, "watermark_unavailable");
        let language = parse(r#"{"text":"x","language":"de","output":{"file":"/tmp/a.wav"}}"#).unwrap_err();
        assert_eq!(language.code, "unsupported_language");
    }

    #[test]
    fn rejects_wrong_protocol_types() {
        assert_eq!(parse(r#"{"protocol":true,"text":"x"}"#).unwrap_err().code, "invalid_request");
        assert_eq!(parse(r#"{"protocol":2,"text":"x"}"#).unwrap_err().code, "invalid_protocol");
    }
}
