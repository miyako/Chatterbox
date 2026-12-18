//! WAV reading/writing and sample-rate conversion for reference voices.

use std::path::Path;

use crate::error::{CliError, Result};

pub const SAMPLE_RATE: u32 = 24_000;

/// Read a PCM WAV file as mono `f32` samples at the model's 24 kHz rate.
pub fn read_mono_24k(path: &Path) -> Result<Vec<f32>> {
    let reader = hound::WavReader::open(path).map_err(|error| {
        CliError::usage(
            "unsupported_audio_format",
            format!("reference voice must be a PCM WAV file: {error}"),
        )
        .field("voice")
    })?;
    let spec = reader.spec();
    let mut mono: Vec<f32> = Vec::new();
    match spec.sample_format {
        hound::SampleFormat::Float => {
            let samples: std::result::Result<Vec<f32>, _> = reader.into_samples::<f32>().collect();
            let samples = samples.map_err(|error| {
                CliError::usage("unsupported_audio_format", format!("unreadable float samples: {error}"))
            })?;
            if spec.channels <= 1 {
                mono = samples;
            } else {
                for frame in samples.chunks_exact(spec.channels as usize) {
                    mono.push(frame.iter().sum::<f32>() / frame.len() as f32);
                }
            }
        }
        hound::SampleFormat::Int => {
            let samples: std::result::Result<Vec<i32>, _> = reader.into_samples::<i32>().collect();
            let samples = samples.map_err(|error| {
                CliError::usage("unsupported_audio_format", format!("unreadable integer samples: {error}"))
            })?;
            let scale = match spec.bits_per_sample {
                8 => 1.0 / 128.0,
                16 => 1.0 / 32_768.0,
                24 => 1.0 / 8_388_608.0,
                32 => 1.0 / 2_147_483_648.0,
                other => {
                    return Err(CliError::usage(
                        "unsupported_audio_format",
                        format!("unsupported WAV bit depth {other}; use 16, 24 or 32-bit PCM"),
                    ))
                }
            };
            let channels = spec.channels.max(1) as usize;
            let mut frame = Vec::with_capacity(channels);
            for sample in samples {
                frame.push(sample as f32 * scale);
                if frame.len() == channels {
                    mono.push(frame.iter().sum::<f32>() / channels as f32);
                    frame.clear();
                }
            }
        }
    }
    if mono.is_empty() {
        return Err(CliError::usage("empty_reference_audio", "reference voice contains no audio samples"));
    }
    if spec.sample_rate != SAMPLE_RATE {
        mono = resample(&mono, spec.sample_rate, SAMPLE_RATE);
    }
    Ok(mono)
}

/// Windowed-sinc resampling to `to` Hz.
///
/// A 32-tap Blackman-windowed sinc keeps downsampling aliases modest without
/// pulling in a resampling dependency, and is deterministic across platforms.
pub fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || input.is_empty() {
        return input.to_vec();
    }
    const TAPS: i64 = 32;
    let ratio = to as f64 / from as f64;
    let cutoff = if ratio < 1.0 { ratio } else { 1.0 };
    let output_len = ((input.len() as f64) * ratio).round() as usize;
    let mut output = Vec::with_capacity(output_len);
    for index in 0..output_len {
        let center = index as f64 / ratio;
        let base = center.floor() as i64;
        let mut accumulator = 0.0f64;
        let mut weight_sum = 0.0f64;
        for tap in -TAPS..=TAPS {
            let position = base + tap;
            if position < 0 || position as usize >= input.len() {
                continue;
            }
            let distance = center - position as f64;
            let argument = std::f64::consts::PI * cutoff * distance;
            let sinc = if argument.abs() < 1e-9 { 1.0 } else { argument.sin() / argument };
            let window = 0.42
                + 0.5 * (std::f64::consts::PI * distance / (TAPS as f64 + 1.0)).cos()
                + 0.08 * (2.0 * std::f64::consts::PI * distance / (TAPS as f64 + 1.0)).cos();
            let weight = sinc * window;
            accumulator += input[position as usize] as f64 * weight;
            weight_sum += weight;
        }
        let value = if weight_sum.abs() > 1e-9 { accumulator / weight_sum } else { 0.0 };
        output.push(value as f32);
    }
    output
}

/// Write 16-bit PCM mono WAV, creating missing parent folders.
pub fn write_wav(path: &Path, samples: &[f32]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        let scaled = (clamped as f64 * 32_767.0).round() as i32;
        writer.write_sample(scaled.clamp(-32_768, 32_767) as i16)?;
    }
    writer.finalize()?;
    Ok(())
}

pub fn duration_ms(samples: usize) -> u64 {
    (samples as u64 * 1000) / SAMPLE_RATE as u64
}

#[cfg(test)]
mod tests {
    use super::{duration_ms, resample, write_wav, SAMPLE_RATE};

    #[test]
    fn resampling_preserves_duration_and_amplitude() {
        let source: Vec<f32> = (0..4800)
            .map(|index| (index as f32 * 0.01).sin() * 0.5)
            .collect();
        let converted = resample(&source, 48_000, SAMPLE_RATE);
        assert_eq!(converted.len(), 2400);
        let peak = converted.iter().fold(0.0f32, |value, sample| value.max(sample.abs()));
        assert!((0.4..=0.6).contains(&peak), "peak {peak}");
    }

    #[test]
    fn writes_a_readable_wav_round_trip() {
        let directory = std::env::temp_dir().join("chatterbox-tts-wav-test");
        std::fs::create_dir_all(&directory).expect("temp dir");
        let path = directory.join("round-trip.wav");
        let samples: Vec<f32> = (0..2400).map(|index| (index as f32 * 0.01).sin()).collect();
        write_wav(&path, &samples).expect("write");
        let reader = hound::WavReader::open(&path).expect("open");
        assert_eq!(reader.spec().sample_rate, SAMPLE_RATE);
        assert_eq!(reader.len(), 2400);
        assert_eq!(duration_ms(2400), 100);
        let _ = std::fs::remove_file(&path);
    }
}
