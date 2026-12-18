//! Error type shared by every CLI command.
//!
//! The CLI reports failures as a single JSON envelope on stderr and exits with a
//! status that tells the caller *why* the run failed:
//!
//! * `0` — success
//! * `2` — the caller's request or argument is invalid (fix the request)
//! * `1` — the environment failed at runtime (missing model, backend error, I/O)
//!
//! Every error names the offending field and, where it is safe to echo, the
//! rejected value, so a 4D caller can diagnose the failure without a debugger.

use std::fmt;

pub type Result<T> = std::result::Result<T, CliError>;

#[derive(Debug, Clone)]
pub struct CliError {
    pub code: &'static str,
    pub message: String,
    pub field: Option<String>,
    pub exit: i32,
}

impl CliError {
    /// A request/argument problem: the caller can fix it.
    pub fn usage(code: &'static str, message: impl Into<String>) -> Self {
        Self { code, message: message.into(), field: None, exit: 2 }
    }

    /// A runtime problem: the request was valid but the environment failed.
    pub fn runtime(code: &'static str, message: impl Into<String>) -> Self {
        Self { code, message: message.into(), field: None, exit: 1 }
    }

    pub fn field(mut self, field: impl Into<String>) -> Self {
        self.field = Some(field.into());
        self
    }

    pub fn envelope(&self) -> String {
        let mut error = serde_json::Map::new();
        error.insert("code".into(), self.code.into());
        error.insert("message".into(), self.message.clone().into());
        if let Some(field) = &self.field {
            error.insert("field".into(), field.clone().into());
        }
        let mut envelope = serde_json::Map::new();
        envelope.insert("protocol".into(), crate::protocol::PROTOCOL.into());
        envelope.insert("error".into(), error.into());
        format!("{}\n", serde_json::Value::Object(envelope))
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for CliError {}

impl From<ort::Error> for CliError {
    fn from(error: ort::Error) -> Self {
        Self::runtime("backend_error", format!("ONNX Runtime: {error}"))
    }
}

impl From<std::io::Error> for CliError {
    fn from(error: std::io::Error) -> Self {
        Self::runtime("io_error", error.to_string())
    }
}

impl From<serde_json::Error> for CliError {
    fn from(error: serde_json::Error) -> Self {
        Self::runtime("invalid_response", error.to_string())
    }
}

impl From<hound::Error> for CliError {
    fn from(error: hound::Error) -> Self {
        Self::usage("unsupported_audio_format", error.to_string())
    }
}

pub fn invalid_arguments(command: &str, expectations: &str) -> CliError {
    let message = format!("`{command}` expects {expectations}");
    CliError::usage("invalid_arguments", message)
}
