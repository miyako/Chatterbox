//! Audio device enumeration and playback through `cpal`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

use crate::error::{CliError, Result};

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub is_default: bool,
    pub channels: u16,
    pub sample_rate: u32,
}

fn device_name(device: &cpal::Device) -> String {
    device
        .description()
        .map(|description| description.name().to_string())
        .unwrap_or_else(|_| device.to_string())
}

pub fn devices() -> Result<Vec<DeviceInfo>> {
    let host = cpal::default_host();
    let default_name = host.default_output_device().map(|device| device_name(&device));
    let devices = host.output_devices().map_err(|error| {
        CliError::runtime(
            "audio_device_unavailable",
            format!("cannot enumerate output devices: {error}"),
        )
    })?;
    let mut found = Vec::new();
    for device in devices {
        let name = device_name(&device);
        let (channels, sample_rate) = match device.default_output_config() {
            Ok(config) => (config.channels(), config.sample_rate()),
            Err(_) => (0, 0),
        };
        found.push(DeviceInfo {
            is_default: default_name.as_deref() == Some(name.as_str()),
            name,
            channels,
            sample_rate,
        });
    }
    found.sort_by(|left, right| left.name.cmp(&right.name));
    Ok(found)
}

/// Play `samples` (24 kHz mono) synchronously on the selected output device.
pub fn play(samples: &[f32], device_name_filter: Option<&str>) -> Result<String> {
    let host = cpal::default_host();
    let device = match device_name_filter.filter(|name| !name.is_empty()) {
        Some(name) => host
            .output_devices()
            .map_err(|error| CliError::runtime("audio_device_unavailable", error.to_string()))?
            .find(|device| device_name(device) == name)
            .ok_or_else(|| {
                CliError::usage(
                    "audio_device_not_found",
                    format!("no output device named `{name}`"),
                )
                .field("output.device".to_string())
            })?,
        None => host.default_output_device().ok_or_else(|| {
            CliError::runtime("audio_device_unavailable", "no default output device is available")
        })?,
    };
    let name = device_name(&device);
    let supported = device
        .default_output_config()
        .map_err(|error| CliError::runtime("audio_device_unavailable", error.to_string()))?;
    let sample_rate = supported.sample_rate();
    let channels = supported.channels().max(1) as usize;
    let resampled = crate::wav::resample(samples, crate::wav::SAMPLE_RATE, sample_rate);
    let frames = resampled.len();
    let buffer: Vec<f32> = resampled
        .iter()
        .flat_map(|sample| std::iter::repeat_n(*sample, channels))
        .collect();
    let buffer = Arc::new(buffer);
    let cursor = Arc::new(AtomicUsize::new(0));
    let finished = Arc::new(AtomicBool::new(false));
    let error_slot: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let config = cpal::StreamConfig {
        channels: channels as u16,
        sample_rate,
        buffer_size: cpal::BufferSize::Default,
    };
    let stream = build_stream(
        &device,
        config,
        supported.sample_format(),
        buffer.clone(),
        cursor.clone(),
        finished.clone(),
        error_slot.clone(),
    )?;
    stream
        .play()
        .map_err(|error| CliError::runtime("audio_device_unavailable", error.to_string()))?;
    let deadline =
        Instant::now() + Duration::from_millis(500 + frames as u64 * 1000 / sample_rate.max(1) as u64);
    while !finished.load(Ordering::Relaxed) {
        if Instant::now() > deadline {
            break;
        }
        if let Some(message) = error_slot.lock().ok().and_then(|slot| slot.clone()) {
            return Err(CliError::runtime("audio_playback_failed", message));
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let _ = stream.pause();
    Ok(name)
}

fn build_stream(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    format: cpal::SampleFormat,
    buffer: Arc<Vec<f32>>,
    cursor: Arc<AtomicUsize>,
    finished: Arc<AtomicBool>,
    error_slot: Arc<Mutex<Option<String>>>,
) -> Result<cpal::Stream> {

    let stream = match format {
        cpal::SampleFormat::F32 => device.build_output_stream(
            config,
            move |output: &mut [f32], _: &cpal::OutputCallbackInfo| {
                for sample in output.iter_mut() {
                    let index = cursor.fetch_add(1, Ordering::Relaxed);
                    *sample = *buffer.get(index).unwrap_or(&0.0);
                    if index + 1 >= buffer.len() {
                        finished.store(true, Ordering::Relaxed);
                    }
                }
            },
            move |error: cpal::Error| {
                if let Ok(mut slot) = error_slot.lock() {
                    *slot = Some(error.to_string());
                }
            },
            None,
        ),
        cpal::SampleFormat::I16 => device.build_output_stream(
            config,
            move |output: &mut [i16], _: &cpal::OutputCallbackInfo| {
                for sample in output.iter_mut() {
                    let index = cursor.fetch_add(1, Ordering::Relaxed);
                    let value = *buffer.get(index).unwrap_or(&0.0);
                    *sample = (value.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
                    if index + 1 >= buffer.len() {
                        finished.store(true, Ordering::Relaxed);
                    }
                }
            },
            move |error: cpal::Error| {
                if let Ok(mut slot) = error_slot.lock() {
                    *slot = Some(error.to_string());
                }
            },
            None,
        ),
        other => {
            return Err(CliError::runtime(
                "audio_device_unavailable",
                format!("unsupported device sample format {other:?}"),
            ))
        }
    };
    stream.map_err(|error| CliError::runtime("audio_device_unavailable", error.to_string()))
}
