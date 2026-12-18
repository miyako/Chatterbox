//! `serve`: JSON Lines request loop on stdin/stdout.

use std::collections::VecDeque;
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use serde_json::{json, Value};

use super::synthesize::Synthesizer;
use super::Options;
use crate::error::{CliError, Result};
use crate::protocol::{Emitter, Request};

#[derive(Default)]
struct Shared {
    queue: Mutex<VecDeque<String>>,
    ready: Condvar,
    running: Mutex<Option<(String, Arc<AtomicBool>)>>,
    stop: AtomicBool,
}

pub(super) fn command_serve(options: &Options) -> Result<String> {
    options.restrict("serve", &["cache", "voice-registry"], &[])?;
    let shared = Arc::new(Shared::default());
    let reader_state = shared.clone();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            let Ok(line) = line else { break };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let parsed: Option<Value> = serde_json::from_str(trimmed).ok();
            let operation = parsed
                .as_ref()
                .and_then(|value| value.get("operation"))
                .and_then(|value| value.as_str())
                .unwrap_or("");
            match operation {
                "cancel" => {
                    let requested = parsed
                        .as_ref()
                        .and_then(|value| value.get("request_id"))
                        .and_then(|value| value.as_str())
                        .unwrap_or("");
                    if let Ok(running) = reader_state.running.lock() {
                        if let Some((job, flag)) = running.as_ref() {
                            if requested.is_empty() || requested == job {
                                flag.store(true, Ordering::Relaxed);
                            }
                        }
                    }
                }
                "shutdown" => {
                    reader_state.stop.store(true, Ordering::Relaxed);
                    reader_state.ready.notify_all();
                    return;
                }
                _ => {
                    if let Ok(mut queue) = reader_state.queue.lock() {
                        queue.push_back(trimmed.to_string());
                    }
                    reader_state.ready.notify_all();
                }
            }
        }
        reader_state.stop.store(true, Ordering::Relaxed);
        reader_state.ready.notify_all();
    });

    let mut synthesizer = Synthesizer::new();
    let mut jobs = 0usize;
    loop {
        let next = {
            let mut queue = shared.queue.lock().map_err(|_| {
                CliError::runtime("backend_error", "serve queue is poisoned")
            })?;
            loop {
                if let Some(line) = queue.pop_front() {
                    break Some(line);
                }
                if shared.stop.load(Ordering::Relaxed) {
                    break None;
                }
                queue = shared
                    .ready
                    .wait(queue)
                    .map_err(|_| CliError::runtime("backend_error", "serve queue is poisoned"))?;
            }
        };
        let Some(document) = next else { break };
        let request = match Request::parse(&document) {
            Ok(request) => request,
            Err(error) => {
                // A malformed request is one failed job, not a broken session.
                print!("{}", error.envelope());
                let _ = std::io::stdout().flush();
                continue;
            }
        };
        let job = if request.request_id.trim().is_empty() {
            format!("job-{}", jobs + 1)
        } else {
            request.request_id.clone()
        };
        let cancel = Arc::new(AtomicBool::new(false));
        if let Ok(mut running) = shared.running.lock() {
            *running = Some((job.clone(), cancel.clone()));
        }
        let emitter = Emitter::new(job);
        match synthesizer.run(&request, &cancel, &emitter) {
            Ok(value) => print!("{}", crate::protocol::success(value)),
            Err(error) => print!("{}", error.envelope()),
        }
        let _ = std::io::stdout().flush();
        if let Ok(mut running) = shared.running.lock() {
            *running = None;
        }
        jobs += 1;
    }
    Ok(crate::protocol::success(json!({
        "status": "stopped",
        "jobs": jobs,
    })))
}
