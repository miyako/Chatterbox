//! `chatterbox-tts` — Chatterbox Turbo text-to-speech CLI.

mod audio_out;
mod chunker;
mod commands;
mod engine;
mod error;
mod model;
mod protocol;
mod voice;
mod wav;

fn main() {
    let mut arguments = Vec::new();
    for argument in std::env::args_os().skip(1) {
        match argument.into_string() {
            Ok(text) => arguments.push(text),
            Err(_) => {
                // Non UTF-8 arguments cannot address the JSON Lines protocol.
                let error = error::CliError::usage(
                    "invalid_arguments",
                    "arguments must be valid UTF-8; no argument was consumed",
                );
                eprint!("{}", error.envelope());
                std::process::exit(2);
            }
        }
    }
    std::process::exit(commands::run(&arguments));
}
