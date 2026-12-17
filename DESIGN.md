# Chatterbox Turbo for 4D
## Consolidated Developer Design & Implementation Specification

**Status:** Consolidated engineering proposal derived from six supplied design drafts (`claude.md`, `gemini.md`, `gpt.md`, `grok.md`, `meta.md`, `mistral.md`).  
**Date:** 18 December 2026  
**Target component:** `ChatterboxTTS.4dbase`  
**Public 4D class:** `cs.Chatterbox.TTS`  
**Native executable:** `chatterbox-tts` (`chatterbox-tts.exe` on Windows)  
**Model:** `ResembleAI/chatterbox-turbo-ONNX`  
**Compatibility target:** `miyako/Phonon` `DESIGN.md`, protocol version 1  
**Implementation language/runtime:** Rust + ONNX Runtime; no Python runtime dependency.

> This is a developer-facing specification, not a claim that every model detail has already been independently verified. All graph signatures, asset names, tokenizer behavior, quantization variants, licensing metadata, and numerical constants must be checked against one pinned Hugging Face revision before implementation is considered frozen. Items marked **VERIFY** are release-blocking engineering checks.

---

# 1. Executive summary

Build a CLI-backed 4D component that exposes Chatterbox Turbo as a local text-to-speech service. It should feel like a sibling of PhononTTS: same public usage pattern, process lifecycle, job model, JSON Lines protocol, result envelope, and broad CLI command vocabulary. The implementation is a native Rust executable launched and managed by a thin 4D class layer.

The Turbo-specific capabilities are:

- Zero-shot voice conditioning from a reference audio clip.
- Text-driven paralinguistic effects such as laughter, coughs, sighs, and delivery styles, where supported by the pinned tokenizer/model.
- ONNX inference through four model stages: speech encoder, text-token embedding, autoregressive language model, and conditional audio decoder.
- 24 kHz mono audio output (verify against the pinned graph/config).
- Persistent model/session and reference-voice conditioning caches.

The most important product constraint is that the conditional decoder is described by the supplied drafts as a whole-sequence/single-call decoder, not a frame-streaming decoder. Therefore v1 must promise **sentence/clause chunk streaming**, not true token-to-PCM streaming. The first audio event is emitted after the first chunk has been fully generated and decoded.

The implementation must support three output modes from a single synthesis result:

1. `file` — write a WAV file.
2. `device` — play through an audio output device.
3. `both` — play and write the exact same PCM samples; never run inference twice.

Recommended v1 platforms: macOS universal (arm64 + x86_64) and Windows x64. CPU inference is the baseline acceptance path. CoreML and DirectML may be added as explicitly reported providers after validation.

# 2. Goals, non-goals, and compatibility contract

## 2.1 Goals

1. Provide local, offline-capable TTS after model assets are downloaded or bundled.
2. Provide synchronous WAV synthesis and asynchronous playback/file jobs.
3. Support reference-clip voice conditioning and a small local voice registry.
4. Preserve recognized paralinguistic tags exactly through tokenization.
5. Provide progress, first-audio, completion, failure, and cancellation events.
6. Reuse Phonon’s host-side conventions wherever possible.
7. Keep stdout machine-readable and reserve stderr for diagnostics.
8. Make model revision, quantization, provider, and runtime versions observable.
9. Avoid logging user text or reference audio by default.
10. Keep the Python implementation as a test oracle only, never as a runtime dependency.

## 2.2 Non-goals for v1

- True frame-level/continuous PCM streaming from the language model.
- Token-window incremental decoding unless a prototype proves quality and boundary behavior.
- Multilingual support; Turbo is treated as English-only unless the pinned model proves otherwise.
- Chatterbox original/Multilingual-only controls such as `exaggeration` and `cfg_weight`.
- PerTh watermark embedding or detection until a supported non-Python implementation and licensing are verified.
- Additional codecs beyond WAV.
- Windows ARM64.
- A graphical voice editor or cloud service.

## 2.3 Compatibility contract with Phonon

Retain the same shape and semantics for the following where possible:

- One public class: `cs.Chatterbox.TTS`.
- Constructor options and setter-oriented configuration.
- `synthesize`, `speak`, `speakToFile`, `speakAndRecord`, and optional `play`.
- Job object: `id`, `status()`, `wait()`, `stop()`/`cancel()`, `isFinished()`, `result()`.
- Model/device/voice discovery and diagnostics methods.
- CLI commands: `version`, `synthesize`, `serve`, `voices`, `devices`, `models`, `download-model`, `status`, `doctor`.
- Protocol version 1 JSONL control/events.
- Result envelope `{ok, value, error}` (confirm exact shape and error object fields against Phonon).
- Stable error codes and lifecycle guarantees.

Do not invent a parallel protocol. The developer must compare this document with the current Phonon `DESIGN.md` and reuse exact field names, event conventions, result fields, process startup/shutdown behavior, and error semantics. Any unavoidable differences must be documented in the compatibility table and tests.

# 3. Turbo-specific behavior and design decisions

| Area | Phonon-style expectation | Chatterbox Turbo behavior | v1 decision |
|---|---|---|---|
| Voice | Named model voices | Reference audio conditioning | Voice is a registered reference clip or explicit file; no fictional model voice catalog |
| Audio streaming | Frame-level stream may be available | Decoder is described as whole-sequence | Sentence/clause chunk pipeline only |
| Language | Configurable field | English-only model profile | Accept `en`; reject other languages with `unsupported_language` |
| Rate | Model-native or backend control | No confirmed native rate control | `rate=1.0` is identity; non-1.0 is unsupported in v1 unless a tested time-stretch stage is included |
| Expressiveness | Model controls | Text tags + sampling settings | Pass supported tags unchanged; expose Turbo sampling options |
| Watermark | Not applicable | PerTh is associated with upstream pipeline, not established in ONNX graph | `watermark=false` only in v1; requesting true fails clearly |
| Quantization | Phonon-specific set | Several graph variants are reported | Discover and validate actual graph sets; do not assume every combination works on every provider |
| Output | WAV/device/both | 24 kHz mono expected | Keep same output contract and one-PCM fan-out |
| Runtime | Native executable | Four ONNX sessions plus tokenizer | Persistent worker recommended |

**Decision on defaults:** use `fp16` as the quality/reference baseline during bring-up. Benchmark `q8` and `q4f16` on target machines. Select a smaller default only if it passes quality and performance gates. Do not make `q4f16` the default solely because it is smaller, and do not silently change a user's requested precision.

# 4. Architecture

## 4.1 Process architecture

```text
4D host database
  |
  +-- cs.Chatterbox.TTS
        |
        +-- _CLI / _Process / _WorkerController / _Job
              |
              +-- 4D.SystemWorker
                    |
                    +-- Resources/bin/<platform>/chatterbox-tts
                          |
                          +-- model manager + cache
                          +-- tokenizer
                          +-- ONNX Runtime sessions
                          |     +-- speech_encoder
                          |     +-- embed_tokens
                          |     +-- language_model (KV cache)
                          |     +-- conditional_decoder
                          |
                          +-- chunker + generation scheduler
                          |
                          +-- PCM distributor
                                +-- bounded playback queue -> CPAL
                                +-- WAV writer
```

The 4D layer owns public API ergonomics, process orchestration, job handles, and conversion between 4D values and protocol messages. The Rust executable owns inference, reference audio preprocessing, device playback, WAV writing, model download/validation, and job execution.

## 4.2 Backend modes

- `server` (recommended default): one persistent `serve` process; model sessions, tokenizer, and voice conditioning remain warm.
- `cli`: one process per request for diagnostics, isolation, and simple scripts; slower due to repeated initialization.

Use JSONL for the control plane. If the host process API cannot safely transport binary PCM, keep PCM entirely inside the native executable rather than sending it over stdout. If a separate IPC channel is needed, it must be loopback-only, authenticated with an unpredictable per-process token, and bound to the process lifecycle.

## 4.3 Rust module boundaries

Suggested modules:

- `protocol/`: request, response, event, control-message types; protocol validation.
- `engine/`: model profile, session loading, tokenizer integration, sampling, KV cache.
- `chunker/`: sentence/clause splitting, tag-aware boundaries, token-budget enforcement.
- `voices/`: reference file validation, registry, hashing, conditioning cache.
- `model/`: model download, revision pinning, manifests, checksums, quantization discovery.
- `audio/`: decode/resample/downmix, time stretch if later enabled, PCM fan-out, CPAL, WAV.
- `jobs/`: worker queue, cancellation, job states, cleanup.
- `watermark/`: reserved module only if/when implementation is validated.
- `main.rs`: CLI parsing and process entry point.

# 5. Inference pipeline

The following four-stage flow is the common architecture in the supplied drafts. Exact tensor names, shapes, dtypes, and cache interfaces are **VERIFY** items.

## 5.1 Reference audio conditioning

1. Resolve the selected voice to a reference audio file.
2. Decode the source audio. Support at least WAV in v1; broader formats can be added if the decoder is tested.
3. Convert to mono float32 and resample to the model sample rate (reported as 24,000 Hz).
4. Validate duration and signal quality. The drafts suggest approximately 10 seconds as a useful prompt and 3–30 seconds as a possible validation range; treat those bounds as provisional until checked against the model card/reference implementation.
5. Run `speech_encoder`.
6. Retain its outputs (reported as `cond_emb`, `prompt_token`, `speaker_embeddings`, `speaker_features`) for generation.
7. Cache conditioning in the persistent worker keyed by:
   - reference audio content hash,
   - model repository + pinned revision,
   - model/encoder precision,
   - any preprocessing profile version.

Never key only by path; file contents can change while the path remains the same. Invalidate the cache when the model revision, dtype, or preprocessing profile changes.

Emit a `voice_encoded` event with a `cached` boolean. Do not log audio contents or expose embeddings in normal logs.

## 5.2 Text tokenization

- Load the tokenizer assets shipped with the pinned model revision.
- Verify that the Rust tokenizer produces the same token IDs as the reference implementation for golden inputs.
- Preserve supported paralinguistic tags exactly; do not strip brackets or rewrite them.
- The chunker must never split inside a recognized tag token/sequence.
- Unknown bracketed strings should follow the pinned tokenizer/model behavior; do not claim that all unknown tags are supported as effects.
- Reject empty/whitespace-only text with `empty_text`.

## 5.3 Autoregressive language-model generation

1. Convert token IDs using `embed_tokens`.
2. Add the reference conditioning as required by the model's actual input contract.
3. Initialize attention mask, position IDs, and KV cache.
4. Run the language model autoregressively, selecting one speech token per step.
5. Stop on the model's stop token or `max_new_tokens`.
6. Check cancellation between generation steps.
7. Emit periodic progress with chunk index and generated token count.
8. Apply configured sampling. Greedy mode should be available for parity tests.

Reported constants from the supplied drafts/reference notes (all **VERIFY** against pinned config and graph behavior):

| Constant | Reported value |
|---|---:|
| Sample rate | 24,000 Hz |
| Start speech token | 6561 |
| Stop speech token | 6562 |
| Silence token | 4299 |
| KV heads | 16 |
| Head dimension | 64 |
| Default max new tokens | 1024 |
| Suggested temperature | 0.8 |
| Suggested top-k | 1000 |
| Suggested top-p | 0.95 |
| Suggested repetition penalty | 1.2 |

Do not hard-code architecture values if the model config or verified graph metadata provides them. Create a model profile that records verified graph names, input/output names, tensor dtypes/shapes, layer count, KV-head count, head dimension, special token IDs, and sample rate.

## 5.4 Conditional audio decoding

The supplied drafts describe `conditional_decoder` as decoding the completed speech-token sequence in one call, with `prompt_token`, generated speech tokens, and trailing silence tokens. Verify whether the prompt token is included in the audible output and whether trimming is required. Decoder output should be normalized to a single internal PCM representation (float32, mono, model sample rate).

Do not assume that partial token windows can be decoded independently. That is a later experiment gated by measured audio continuity and speaker/prosody consistency.

## 5.5 Sampling controls

Proposed request fields:

- `temperature`
- `top_k`
- `top_p`
- `repetition_penalty`
- `max_new_tokens`
- `seed`

Defaults in the supplied drafts are `temperature=0.8`, `top_k=1000`, `top_p=0.95`, `repetition_penalty=1.2`, `max_new_tokens=1024`. Treat these as initial defaults, validate against the official reference pipeline, and allow greedy deterministic mode (`temperature=0` or a clearly documented `sampling=greedy` option).

Validate ranges and reject invalid values. A seed is best-effort reproducibility: identical seed/input/voice may still vary across providers, runtime versions, or nondeterministic kernels. Document this honestly.

# 6. Streaming, chunking, and latency semantics

## 6.1 v1 streaming contract

Turbo's decoder is not assumed to emit usable incremental PCM. Therefore the native executable splits text into sentence/clause chunks, synthesizes and decodes each chunk completely, then starts playback as soon as chunk 1 is ready.

This is **chunk-level streaming**, not token-level or frame-level streaming.

- `first_audio` means the first complete chunk has been decoded and is ready for output.
- Time to first audio depends on reference encoding/cache state, first-chunk token generation, and decoder runtime.
- Never promise a fixed latency.
- A persistent worker and cached voice conditioning reduce startup overhead.
- Keep the first chunk short enough to reduce latency without producing unnatural prosody.

## 6.2 Chunking policy

- Split at sentence boundaries first, then clause boundaries where appropriate.
- Initial target size: approximately 120–300 characters, subject to token budget and measured quality.
- Do not split inside a recognized paralinguistic tag.
- Preserve punctuation and whitespace in a deterministic manner.
- Handle abbreviations, decimal numbers, URLs, quotes, Unicode, and text with no punctuation.
- Allow file-only mode to use larger chunks if quality tests show a benefit.
- Enforce `max_new_tokens` per chunk and return `text_too_long` or `generation_limit` rather than silently truncating.

Chunk length is a tunable implementation parameter, not a public guarantee.

## 6.3 Chunk playback and joining

For each chunk:
1. Generate speech tokens.
2. Decode the chunk to PCM.
3. Apply any enabled post-processing (v1 rate should be identity).
4. Feed the exact PCM to the shared distributor.
5. Start playback after chunk 1 is available.
6. Generate/decode the next chunk while the prior chunk is playing when scheduling permits.
7. Append the chunk to the same WAV writer and playback queue.

The drafts suggest that trailing silence tokens may make a crossfade-free join acceptable. This must be tested. Avoid adding arbitrary silence or crossfades until listening tests establish the correct policy. If crossfade or trimming is required, apply the same transformed samples to both outputs.

## 6.4 Output fan-out invariant

In `both` mode there must be one inference result and one post-processed PCM stream. The WAV writer and device playback consume identical samples in identical order. No second synthesis call is permitted.

Use bounded queues and back-pressure. Define behavior when the audio device stalls, disconnects, or fails while WAV output is still valid.

# 7. Voice model and reference-clip library

## 7.1 Voice semantics

Turbo voice selection is reference audio conditioning, not a named speaker catalog. `voice` accepts:

- a registered voice name (e.g. `"narrator"`),
- `"default"` only if a rights-cleared default clip is shipped,
- an absolute path to a reference audio file,
- a 4D `File` object at the public API boundary.

Do not advertise built-in named voices unless the component actually bundles those reference recordings and has rights to distribute them.

## 7.2 Default voice decision

A default reference clip is strongly recommended so the component works immediately after model installation. If no suitable, licensed clip can be bundled, require the caller to supply a reference and fail with `reference_voice_required`. Never include a real person's voice without documented distribution and cloning permissions.

## 7.3 Registry

Suggested registry operations:

- `voices` CLI lists registered references.
- `addVoice(name, file, options)` copies or registers a reference clip.
- `removeVoice(name)` removes registry metadata and, according to explicit policy, optionally the copied audio.
- `listVoices()` returns name, source file, duration, sample rate, and metadata that is safe to expose.
- `setVoice(nameOrFile)` selects a voice for subsequent jobs.

Store registry metadata separately from the model cache. Make retention explicit: the default should not silently copy or retain a user's source audio unless the API says it will.

## 7.4 Validation and privacy

- Validate readable audio, non-empty signal, channel count, sample rate, duration, and decode errors.
- Convert internally to mono float32 at the model sample rate.
- Return `reference_voice_invalid` for invalid/unusable reference material.
- Cache by content hash; do not persist conditioning embeddings unless a documented cache policy and data-protection model exist.
- Never log reference audio, embeddings, or full user text by default.
- Document that the integrator is responsible for obtaining consent and rights to clone a voice.

# 8. Paralinguistic tags and text behavior

The supplied drafts cite examples including:

- Sound/event tags: `[clear throat]`, `[sigh]`, `[shush]`, `[cough]`, `[groan]`, `[sniff]`, `[gasp]`, `[chuckle]`, `[laugh]`.
- Delivery/emotion tags: `[whispering]`, `[angry]`, `[happy]`, `[crying]`, `[fear]`, `[surprised]`, `[sarcastic]`, `[dramatic]`, `[narration]`, `[advertisement]`.

**Important:** this is an illustrative list, not a guaranteed complete or stable API. Before publishing `listTags()`, extract the exact supported token spellings from the pinned tokenizer/model documentation and test each one. Keep the list versioned by model revision.

Rules:
- Preserve recognized tags verbatim.
- Do not strip unknown bracketed text.
- Do not split a recognized tag across chunks.
- Do not promise an audible effect merely because a bracketed phrase appears; behavior is model-dependent.
- Include tag examples in integration docs and tests.

# 9. Speaking rate and post-processing

Turbo is not described as having Phonon's native rate control. To preserve the Phonon-shaped API:

- Keep `rate` in the public API.
- `rate=1.0` is a no-op and must always work.
- In v1, either reject non-1.0 with `unsupported_option`, or implement a tested time-stretch stage and clearly mark `rate_mode: "postprocess"`.
- Do not change playback sample rate to fake speed; that changes pitch.
- If time stretching is implemented, it must occur before fan-out so WAV and playback remain sample-identical.
- Add listening and intelligibility tests across supported rate values.

# 10. Watermark policy

PerTh watermarking is mentioned in the upstream Chatterbox ecosystem, but the supplied drafts do not establish that the official ONNX graphs include watermark embedding. They also identify a non-Python implementation as an unresolved spike.

v1 policy:
- `watermark=false` only.
- If a caller requests `true` or `"perth"`, return `watermark_unavailable` (or the exact compatible error selected from the Phonon contract).
- Do not claim that output is watermarked or detectable.
- Keep watermark support behind an interface so a later implementation can be added without changing the public API.
- Before implementation, verify algorithm availability, license, integration point, chunk behavior, and independent detection.

# 11. Model assets, revisions, quantization, and cache

## 11.1 Model identity

Default model URI:

`hf://ResembleAI/chatterbox-turbo-ONNX`

Every release must pin an immutable repository revision/commit. Do not download from a moving default branch at runtime for a reproducible release.

## 11.2 Asset set

The drafts report four ONNX graphs plus tokenizer/config assets. The exact filenames and external-data companions must be enumerated from the pinned revision.

Expected logical assets:

```text
onnx/
  speech_encoder*.onnx        (+ external data if present)
  embed_tokens*.onnx          (+ external data if present)
  language_model*.onnx        (+ external data if present)
  conditional_decoder*.onnx   (+ external data if present)
tokenizer.json (if present)
tokenizer_config.json (if present)
preprocessor_config.json (if present)
config.json
generation_config.json
other tokenizer vocabulary/merge files required by the pinned revision
```

Do not assume every graph uses the same quantization suffix. Build a manifest from the actual repository listing and test that each selected graph set is complete.

## 11.3 Quantization names

The drafts mention:

| Public name | Reported filename convention |
|---|---|
| `fp32` | no suffix |
| `fp16` | `_fp16` |
| `q8` | `_quantized` |
| `q4` | `_q4` |
| `q4f16` | `_q4f16` |

These mappings are **VERIFY** items. The model manager should discover supported variants from a pinned manifest, not construct filenames blindly. If a requested variant is absent or incompatible with the selected execution provider, fail with `unsupported_quantization`.

## 11.4 Default precision

Use `fp16` as the bring-up/reference path. Benchmark `q8`, `q4`, and `q4f16` where available. A quantized format becomes the default only after:
- graph load and inference pass on all supported target platforms,
- output quality is acceptable in listening tests,
- ASR word error rate or another objective intelligibility measure is within the agreed tolerance,
- real-time factor and memory use justify the tradeoff.

Publish measured results by platform/provider. Do not claim a universal default performance result.

## 11.5 Cache behavior

- Use a component-specific cache folder configurable through `cacheFolder`.
- Set child-process Hugging Face cache environment variables deliberately; avoid surprising global cache mutation.
- `download-model` downloads the complete selected graph set, tokenizer, and config.
- Validate file sizes and SHA-256 checksums; write a manifest only after all assets pass validation.
- Download to a temporary location and atomically promote the complete set to avoid partially valid caches.
- `offline=true` must fail early with `model_not_cached` if required files are missing.
- `models`, `isModelCached`, and `clearModelCache` report/remove only this component's managed assets unless the user explicitly opts into broader cache deletion.
- Do not bundle model weights in the default component package. Offer an optional bundled/air-gapped model folder.

# 12. CLI specification

## 12.1 Executable identity

- macOS: `chatterbox-tts`
- Windows: `chatterbox-tts.exe`
- Resolve the executable from the component's `Resources/bin/<platform>/` directory. Do not rely on `PATH` or an arbitrary system-installed executable.

## 12.2 Commands

| Command | Purpose |
|---|---|
| `version` | Executable, protocol, Rust build, ONNX Runtime version, supported providers |
| `synthesize` | One-shot request; JSON via stdin or `--request <file>` |
| `serve` | Persistent JSONL worker |
| `voices` | List registered/bundled reference voices |
| `devices` | Enumerate audio output devices |
| `models` | List installed models, revisions, and graph variants |
| `download-model` | Download and validate a complete model profile |
| `status` | Report worker/job status where meaningful |
| `doctor` | Validate runtime, model assets, graph loading, provider, tokenizer, and audio subsystem |

## 12.3 CLI grammar examples

The precise flags must follow the Phonon CLI grammar. These examples illustrate intended ergonomics; reconcile exact spelling/order with `Phonon/DESIGN.md`.

```sh
chatterbox-tts version
chatterbox-tts doctor
chatterbox-tts models
chatterbox-tts download-model --model hf://ResembleAI/chatterbox-turbo-ONNX --quantization fp16
chatterbox-tts voices
chatterbox-tts devices

# Request from a JSON file
chatterbox-tts synthesize --request request.json

# Or JSON request from stdin
cat request.json | chatterbox-tts synthesize

# Persistent worker
chatterbox-tts serve
```

Never place long synthesis text directly in command-line arguments; use stdin or a request file to avoid shell quoting and command-line length problems.

# 13. JSON request and JSONL event protocol

## 13.1 Request example

This is a proposed protocol-1 superset. Exact required fields and output structure must be reconciled with Phonon before implementation.

```json
{
  "protocol": 1,
  "request_id": "request-uuid",
  "operation": "synthesize",
  "text": "Oh, that's hilarious! [chuckle] Anyway, how are you?",
  "model": "hf://ResembleAI/chatterbox-turbo-ONNX",
  "language": "en",
  "quantization": "fp16",
  "provider": "auto",
  "voice": "/absolute/path/reference.wav",
  "rate": 1.0,
  "temperature": 0.8,
  "top_k": 1000,
  "top_p": 0.95,
  "repetition_penalty": 1.2,
  "max_new_tokens": 1024,
  "seed": 0,
  "streaming": "sentence",
  "watermark": false,
  "output": {
    "mode": "both",
    "file": "/absolute/path/speech.wav",
    "device": "default",
    "overwrite": true
  }
}
```

Field rules:
- `protocol`: required integer, currently `1`.
- `request_id`: unique caller-generated ID.
- `operation`: `synthesize` or the exact operation names used by Phonon.
- `text`: required non-empty string.
- `model`: model URI or installed model identifier.
- `language`: `"en"` for Turbo v1.
- `quantization`: selected validated graph profile.
- `provider`: `auto` or explicit supported provider (`cpu`, optionally `coreml`, `directml`).
- `voice`: registered name or path; required unless a valid default clip exists.
- `rate`: `1.0` only in v1 unless time stretch is implemented.
- Sampling fields: validated and defaulted as described in §5.5.
- `streaming`: `sentence` or `none` in v1; reserve `window` for experimental future work.
- `watermark`: false in v1.
- `output.mode`: `file`, `device`, or `both`; enforce required `file` and/or `device` fields according to mode.
- `overwrite`: follow the Phonon file overwrite contract.

Unknown optional fields should be handled consistently with Phonon. Do not silently ignore unknown fields that could change output semantics; either preserve Phonon's forward-compatibility rule or return a clear validation error.

## 13.2 JSONL stdout/stderr rule

- stdout: exactly one JSON object per line; no banners, progress text, tracing, or debug output.
- stderr: diagnostics and logs only.
- Flush stdout after each event.
- Every event includes protocol version and job/request correlation ID as defined by Phonon.
- Events are ordered and terminal events are emitted exactly once.

## 13.3 Proposed events

Use Phonon's existing event names and required fields. The following Turbo-specific events are additive only if compatible:

```json
{"protocol":1,"event":"accepted","job_id":"..."}
{"protocol":1,"event":"model_loaded","job_id":"...","model":"ResembleAI/chatterbox-turbo-ONNX","revision":"...","quantization":"fp16","provider":"cpu"}
{"protocol":1,"event":"voice_encoded","job_id":"...","cached":true}
{"protocol":1,"event":"synthesis_started","job_id":"...","chunks":3}
{"protocol":1,"event":"chunk_started","job_id":"...","chunk":0}
{"protocol":1,"event":"progress","job_id":"...","chunk":0,"tokens_generated":128}
{"protocol":1,"event":"first_audio","job_id":"...","elapsed_ms":940}
{"protocol":1,"event":"playing","job_id":"...","device_id":"default"}
{"protocol":1,"event":"chunk_completed","job_id":"...","chunk":0,"audio_duration_ms":2100}
{"protocol":1,"event":"completed","job_id":"...","duration_ms":3400,"output_file":"...","sample_rate":24000,"channels":1}
```

The numbers above are illustrative only, not latency guarantees. `chunk_started` and `chunk_completed` should be optional additive events; clients that do not understand them must continue to function.

Terminal events: `completed`, `cancelled`, `failed`. A terminal event must contain the stable error code/details shape defined by Phonon when applicable.

## 13.4 Cancellation control

Persistent worker receives a JSONL control message on stdin, using the exact Phonon cancellation shape. A proposed form is:

```json
{"protocol":1,"operation":"cancel","job_id":"..."}
```

Cancellation checks:
- between autoregressive LM steps,
- between chunk generation/decoding stages,
- before starting playback,
- during playback where the audio backend permits interruption,
- before finalizing output files.

Define partial-file behavior explicitly. Recommended policy: delete incomplete output by default; optionally retain it only when the caller requests a documented `partialFilePolicy`. A cancelled job must end in `cancelled`, not `failed`.

# 14. Public 4D API

## 14.1 Constructor

Proposed shape, to be matched to Phonon's exact constructor conventions:

```4d
var $tts : cs.Chatterbox.TTS

$tts:=cs.Chatterbox.TTS.new({\
    backend: "server"; \
    model: "hf://ResembleAI/chatterbox-turbo-ONNX"; \
    language: "en"; \
    quantization: "fp16"; \
    provider: "auto"; \
    voice: "default"; \
    rate: 1.0; \
    temperature: 0.8; \
    top_k: 1000; \
    top_p: 0.95; \
    repetition_penalty: 1.2; \
    max_new_tokens: 1024; \
    streaming: "sentence"; \
    watermark: False; \
    threads: 0; \
    cacheFolder: Folder(fk user preferences folder).folder("ChatterboxTTS"); \
    offline: False; \
    timeout: 300\
})
```

If no bundled `default` voice exists, omit that default and require `setVoice`/constructor voice input.

## 14.2 Core synthesis methods

Retain the Phonon-shaped method surface:

- `synthesize(text; file; options)` — synchronous WAV file synthesis.
- `speak(text; options)` — asynchronous playback job.
- `speakToFile(text; file; options)` — asynchronous WAV synthesis job.
- `speakAndRecord(text; file; options)` — playback and WAV from identical PCM.
- `play(file; options)` — optional utility for playing an existing audio file.

## 14.3 Configuration methods

Retain compatible setters where applicable:

- `setModel`
- `setLanguage`
- `setVoice`
- `setRate`
- `setQuantization`
- `setThreads`
- `setDevice`
- `setCacheFolder`
- `setOffline`
- `setBackend`

Turbo-specific setters:
- `setProvider`
- `setTemperature`
- `setTopK`
- `setTopP`
- `setRepetitionPenalty`
- `setMaxNewTokens`
- `setStreaming`
- `setWatermark` (v1 accepts false only)

Do not expose unsupported model parameters such as `exaggeration` or `cfg_weight`.

## 14.4 Voice management

Optional v1 methods if consistent with the Phonon surface:

- `addVoice(name; file; options)`
- `removeVoice(name)`
- `listVoices()`
- `listTags()`

`listTags()` must be generated from the verified model profile, not a hand-maintained unverified list.

## 14.5 Jobs

Job handle should match Phonon's exact behavior:

- `id`
- `status()`
- `wait()`
- `stop()` and/or `cancel()`
- `isFinished()`
- `result()`

Cancellation must be idempotent. `terminate()` must release the worker, ONNX sessions, audio devices, queues, and temporary files; repeated calls must be safe.

## 14.6 Discovery and maintenance

- `listDevices()`
- `listModels()`
- `downloadModel()`
- `isModelCached()`
- `clearModelCache()`
- `version()`
- `doctor()`
- `terminate()`

## 14.7 Example

```4d
var $tts : cs.Chatterbox.TTS
var $job : Object

$tts:=cs.Chatterbox.TTS.new({\
    backend: "server"; \
    model: "hf://ResembleAI/chatterbox-turbo-ONNX"; \
    language: "en"; \
    quantization: "fp16"; \
    voice: Folder(fk desktop folder).file("reference.wav"); \
    cacheFolder: Folder(fk user preferences folder).folder("ChatterboxTTS"); \
    offline: False\
})

$job:=$tts.speakAndRecord(\
    "Hi there [chuckle], have you got one minute to chat?"; \
    Folder(fk desktop folder).file("speech.wav"); \
    {device: "default"; overwrite: True})
```

# 15. Result envelope and error handling

The 4D-facing result should match Phonon's exact `{ok, value, error}` envelope. Do not create a new envelope merely for Turbo.

Suggested additional successful `value` metadata:
- model ID and pinned revision,
- quantization,
- actual execution provider,
- sample rate and channels,
- streaming mode and chunk count,
- output path,
- duration,
- whether voice conditioning was cached,
- rate mode (`identity` or `postprocess`).

Reuse all Phonon error codes with unchanged meaning. Candidate Turbo-specific additions:

| Error code | Meaning |
|---|---|
| `reference_voice_required` | No voice supplied and no usable bundled default exists |
| `reference_voice_invalid` | Reference audio cannot be decoded, is silent, or violates validated constraints |
| `voice_incompatible` | Cached/registered voice conditioning does not match model revision/profile |
| `unsupported_language` | Language is not supported by the Turbo model profile |
| `unsupported_quantization` | Requested graph variant is missing or incompatible |
| `unsupported_provider` | Explicit execution provider is unavailable |
| `unsupported_option` | Valid-looking option cannot be honored by this build (e.g. non-1.0 rate in v1) |
| `watermark_unavailable` | Watermark requested but not implemented in this build |
| `text_too_long` | Text cannot be split into valid chunks within token limits |
| `generation_limit` | Generation reached its token cap without the stop token |

Use `model_load_failed` for invalid/incompatible ONNX sessions and `backend_error` for runtime failures, including provider details. Do not leak sensitive paths or input text in public error messages.

# 16. Platform, providers, and packaging

## 16.1 Platform targets

v1:
- macOS arm64
- macOS x86_64
- Windows x86_64 (MSVC)

Package a universal macOS executable where feasible. Verify whether ONNX Runtime ships a universal shared library; otherwise build per architecture and combine compatible binaries with `lipo`. Sign nested binaries and libraries correctly.

## 16.2 Execution providers

- CPU is the baseline and required acceptance provider.
- CoreML on macOS and DirectML on Windows are optional/experimental until all graph variants are verified.
- `provider=auto` may select a supported provider and fall back, but must report the actual provider.
- An explicitly requested provider must not silently fall back.
- `doctor` reports available providers and the provider actually used by each session.
- Quantization/provider compatibility must be tested per graph, not assumed globally.

## 16.3 Runtime packaging

- Bundle the compatible ONNX Runtime shared library beside the executable.
- Pin the `ort` crate and ONNX Runtime version together.
- Record the runtime version in `version` output.
- Keep `Cargo.lock` committed.
- Include checksums and provenance for downloaded runtime binaries.
- Do not resolve arbitrary runtime libraries from `PATH`.

## 16.4 Suggested dependencies

| Concern | Candidate |
|---|---|
| ONNX Runtime | Rust `ort` crate |
| Tokenizer | `tokenizers` |
| Tensor utilities | `ndarray`, `half` as required |
| CLI | `clap` |
| JSON/protocol | `serde`, `serde_json` |
| Errors | `thiserror`, `anyhow` internally |
| Audio output | `cpal` |
| WAV | `hound` |
| Audio decoding | `symphonia` or a narrower WAV-only implementation |
| Resampling | `rubato` |
| HTTP/model download | `hf-hub` or a controlled HTTP client |
| Hashing | SHA-256 crate |

These are candidate dependencies, not mandatory choices. Minimize dependencies and pin exact versions.

# 17. Repository layout

Mirror the Phonon and 4D component template structure:

```text
chatterbox-turbo-4d/
  Project/
    Sources/
      Classes/
        TTS.4dm
        _CLI.4dm
        _Process.4dm
        _WorkerController.4dm
        _Job.4dm
        _Settings.4dm
      Methods/
        _CaptureError.4dm
        TEST_TTS.4dm
    Resources/
      bin/
        macOS/
          chatterbox-tts
          libonnxruntime.dylib
        Windows/
          chatterbox-tts.exe
          onnxruntime.dll
      models/                 # optional bundled edition only
      voices/
        default.wav           # only if redistribution rights are clear
      licenses/
  rust/
    Cargo.toml
    Cargo.lock
    profiles/
      chatterbox-turbo.toml
    src/
      main.rs
      protocol/
      engine/
      chunker/
      voices/
      model/
      audio/
      jobs/
      watermark/
  Documentation/
    Classes/TTS.md
    Architecture.md
    Troubleshooting.md
    Licensing.md
  tests/
    cli/
    host/
    parity/
  .github/workflows/
  README.md
  LICENSE
```

# 18. Testing and acceptance criteria

## 18.1 Model parity

- Pin model revision and runtime.
- Run the Rust implementation and official Python ONNX reference on the same golden prompts/reference clips.
- In greedy mode, compare generated token IDs exactly where deterministic parity is expected.
- Compare output waveform/sample rate/channel count and document any expected numerical tolerance.
- Verify all graph input/output names, dtypes, dimensions, and dynamic axes.

Python is permitted in CI or a developer validation script as an oracle; it is not shipped or required at runtime.

## 18.2 Tokenizer and tags

- Golden tokenization tests for ordinary text, punctuation, Unicode, whitespace, and every supported tag.
- Compare Rust tokenizer IDs against the reference tokenizer.
- Verify tags survive chunking unchanged.
- Test unknown bracketed text behavior.

## 18.3 Reference audio

Test:
- mono and stereo,
- common sample rates (including 44.1 and 48 kHz),
- silence and near-silence,
- too-short and too-long clips,
- corrupt/unreadable files,
- clipping and unusual amplitude,
- cache hit/miss and invalidation,
- registry add/list/remove,
- changed file contents at same path.

## 18.4 Chunking and streaming

- Sentence and clause boundaries.
- Abbreviations, decimals, URLs, quotes, Unicode, no punctuation.
- Tags never split.
- First chunk produces a valid first-audio event.
- Chunk joins do not produce clicks, abrupt silence, or obvious prosody discontinuity.
- `streaming=none` waits until all chunks complete before output starts, if that is the selected semantics.
- No claim of frame streaming in docs or API.

## 18.5 Audio output

- WAV format matches Phonon (proposed: PCM16, 24 kHz, mono; confirm exact contract).
- `both` mode writes the exact PCM samples sent to playback after all processing.
- Device missing/disconnected behavior.
- Queue back-pressure and shutdown.
- Cancellation during generation, between chunks, and during playback.
- File overwrite and partial-file policy.

## 18.6 Protocol and 4D compatibility

- Re-run Phonon CLI contract tests with only executable/namespace/voice setup changed.
- Re-run 4D host tests.
- Verify stdout contains only JSONL.
- Verify stderr-only diagnostics.
- Verify events are ordered and terminal event emitted once.
- Verify persistent worker handles sequential and concurrent jobs according to the declared scheduling policy.
- Verify clean `terminate()` and idempotent cancellation.

## 18.7 Performance and quality

Measure, do not guess:
- cold and warm model load time,
- voice encoder time and cache benefit,
- first-audio latency,
- real-time factor,
- peak memory,
- CPU utilization,
- quantization quality,
- provider-specific behavior.

Use both listening tests and an objective intelligibility measure such as ASR word error rate. Publish a matrix by OS, CPU, provider, and quantization.

## 18.8 v1 acceptance checklist

A v1 release is acceptable only when:

- [ ] Rust executable runs without Python installed.
- [ ] Pinned Turbo ONNX graph set loads and synthesizes.
- [ ] Tokenizer parity tests pass.
- [ ] Reference audio conditioning works and is cached correctly.
- [ ] WAV output works.
- [ ] Device playback works.
- [ ] `both` mode uses one PCM stream and identical samples.
- [ ] Sentence/chunk streaming emits truthful `first_audio` semantics.
- [ ] Async jobs, progress, cancellation, and shutdown work.
- [ ] JSONL protocol v1 is compatible with Phonon clients.
- [ ] Public 4D class mirrors Phonon's API and result envelope.
- [ ] Offline mode and model cache validation work.
- [ ] `doctor` diagnoses runtime, model, tokenizer, provider, and audio.
- [ ] macOS universal and Windows x64 packaging are tested.
- [ ] License notices and voice-consent documentation are included.
- [ ] No unsupported watermark or frame-streaming claims remain.

# 19. Implementation roadmap

## Phase 0 — Freeze references and verify assets

1. Read the current Phonon `DESIGN.md` in full and extract exact API/protocol/error contracts.
2. Pin the Chatterbox Turbo ONNX repository revision.
3. Enumerate every file in the pinned repository.
4. Determine exact graph sets and quantization suffix mapping.
5. Dump graph input/output metadata for all four graphs.
6. Verify tokenizer assets, added tokens, and token IDs.
7. Verify license metadata and include the required notices.

**Exit gate:** checked-in model profile and asset manifest; no guessed graph names or tensor shapes.

## Phase 1 — Minimal Rust inference proof

1. Load the four ONNX sessions.
2. Decode/preprocess one reference clip.
3. Run speech encoder.
4. Tokenize one short utterance.
5. Run greedy LM generation with KV cache.
6. Decode full sequence.
7. Write a WAV file.

**Exit gate:** output matches the official ONNX reference sufficiently; graph signatures and token IDs are understood.

## Phase 2 — Sampling, voice cache, and chunker

1. Implement sampling controls and seed handling.
2. Implement reference hash/cache invalidation.
3. Implement tag-aware sentence/clause chunking.
4. Compare chunked output quality with unchunked output.
5. Validate generation-limit and text-too-long behavior.

**Exit gate:** stable output and no tag corruption across chunk boundaries.

## Phase 3 — Audio output and jobs

1. Implement WAV writer and CPAL playback.
2. Implement shared PCM fan-out.
3. Implement queue/back-pressure and device failure policy.
4. Add cancellation at safe checkpoints.
5. Implement partial-file cleanup.

**Exit gate:** `file`, `device`, and `both` modes pass sample-identity and cancellation tests.

## Phase 4 — CLI protocol and persistent worker

1. Implement `version`, `doctor`, `models`, `voices`, `devices`.
2. Implement one-shot `synthesize`.
3. Implement JSONL `serve`.
4. Implement progress/events and terminal states.
5. Implement cancellation messages and job status.

**Exit gate:** protocol contract tests pass; stdout is clean JSONL.

## Phase 5 — 4D component integration

1. Create component from the 4D template.
2. Implement `_CLI`, `_Process`, `_WorkerController`, `_Job`, `_Settings`.
3. Implement public `cs.Chatterbox.TTS`.
4. Match Phonon result envelope and error capture.
5. Run host integration tests.

**Exit gate:** Phonon examples/tests can be ported by changing namespace, executable, and voice configuration only.

## Phase 6 — Packaging and release

1. Build macOS arm64 and x86_64; combine where feasible.
2. Build Windows x64 MSVC.
3. Bundle ONNX Runtime libraries and sign/package.
4. Test providers and quantization matrix.
5. Verify offline install and cache behavior.
6. Publish documentation, benchmarks, license notices, and troubleshooting.

**Exit gate:** reproducible release artifacts and complete acceptance checklist.

# 20. Open questions / release-blocking verification list

1. **Graph metadata:** exact input/output names, dtypes, shapes, dynamic dimensions, and external-data files for all graphs.
2. **KV cache:** exact tensor naming, layout, number of layers/heads, and update semantics.
3. **Special tokens:** verify start/stop/silence IDs and whether prompt token is included in decoder input/output.
4. **Decoder output:** verify whether prompt audio must be trimmed and whether trailing silence is already present.
5. **Tokenizer:** verify Rust tokenizer parity and the exact recognized tag set.
6. **Reference audio:** confirm recommended duration, accepted formats, normalization, and preprocessing.
7. **Quantization:** exact graph files per precision and supported ONNX Runtime providers.
8. **Default voice:** determine whether a redistributable, licensed reference clip can be included.
9. **Watermark:** verify whether a non-Python PerTh implementation exists, its license, and whether it applies to this ONNX pipeline.
10. **Rate:** decide whether v1 supports only 1.0 or includes a tested pitch-preserving time-stretch stage.
11. **Streaming:** measure chunk join quality and establish `first_audio` semantics with real data.
12. **Platform runtime:** verify ONNX Runtime shared library packaging, CoreML/DirectML support, and universal macOS packaging.
13. **Phonon compatibility:** reconcile every CLI flag, request field, event, result field, and error with the current Phonon source document.

# 21. Consolidated recommendations

The strongest shared recommendations across the supplied drafts are:

1. **Use a native Rust executable with ONNX Runtime**, not a Python subprocess or Python server.
2. **Mirror Phonon's CLI, JSONL protocol, job lifecycle, and 4D API** rather than designing a new integration surface.
3. **Use a persistent worker by default** to amortize model/session loading and cache voice conditioning.
4. **Treat voice as a reference clip**, not a fictional built-in speaker ID; provide a bundled default only when redistribution rights are clear.
5. **Be honest about streaming**: sentence/clause chunk pipelining is v1; true frame-level streaming is not.
6. **Fan out one PCM stream** to playback and WAV output.
7. **Preserve paralinguistic tags** and make the chunker tag-aware.
8. **Pin model/runtime revisions and verify graph metadata** before coding the full engine.
9. **Benchmark quantization before choosing a default**; use fp16 as the quality baseline.
10. **Defer PerTh watermarking** until a supported, licensed, tested non-Python implementation is established.
11. **Treat offline mode, checksums, cache integrity, and diagnostics as first-class features.**
12. **Use Python only for parity testing**, never as a runtime dependency.

---

## Appendix A — Source reconciliation notes

The six supplied drafts broadly agree on the architecture, CLI identity, four-stage inference pipeline, Phonon compatibility goal, reference-voice semantics, persistent worker, JSONL events, and the need to test chunk-level streaming.

Where the drafts disagreed, this specification chooses the safer implementation contract:

- **Quantization default:** drafts proposed `q8`, `q4f16`, or `fp32`/`fp16`. This document uses `fp16` as the bring-up baseline and requires benchmarks before selecting a smaller default.
- **Streaming:** some drafts loosely suggested token-window or decoder-frame streaming. This document makes only sentence/clause chunk pipelining a v1 promise.
- **Watermark:** drafts alternately proposed optional PerTh, reserved support, or later support. This document disables it in v1 until a non-Python implementation is verified.
- **Rate:** drafts proposed post-processing or mapping rate to generation settings. This document requires `rate=1.0` identity and makes non-1.0 unsupported unless a tested time-stretch implementation is delivered.
- **Voice default:** drafts assume a bundled default clip in some places and make it optional in others. This document requires a rights-cleared bundled clip or explicit caller-supplied reference.
- **Platform acceleration:** CoreML and DirectML are treated as optional until verified; CPU remains the required baseline.

## Appendix B — External source references cited by the supplied drafts

- Chatterbox Turbo ONNX model: https://huggingface.co/ResembleAI/chatterbox-turbo-ONNX
- Chatterbox upstream repository: https://github.com/resemble-ai/chatterbox
- Phonon design contract: https://github.com/miyako/Phonon/blob/main/DESIGN.md

The supplied drafts report MIT licensing for the model/code and the constants listed above. Re-verify those claims against the pinned source revision and repository metadata before shipping.
