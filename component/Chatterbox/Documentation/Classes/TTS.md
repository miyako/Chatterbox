# TTS

`cs.Chatterbox.TTS.new({target : Text})` is the component's text-to-speech API.
It drives the bundled `chatterbox-tts` executable synchronously, in-process
with respect to the host method that calls it. The namespace is configured
independently of the repository name; inside the component the class is
`cs.TTS`.

`target` may be omitted on macOS (universal). On Windows, pass
`"Windows-x64"`. Other target values produce `unsupported_architecture`; no
processor-name heuristic is used.

## Methods

| Method | Purpose |
| --- | --- |
| `version() : Object` | Bundled CLI version; fails with `version_mismatch` when it does not match this class |
| `doctor(options : Object) : Object` | Runtime, cache, model, voice and audio-device diagnosis |
| `models(options : Object) : Object` | Pinned model revision, quantization sizes and cache state |
| `downloadModel(quantization : Text; options : Object) : Object` | Download one quantization into the cache folder |
| `voices(options : Object) : Object` | Registered reference voices |
| `devices() : Object` | Audio output devices |
| `status(options : Object) : Object` | Cache and running-job summary |
| `synthesize(request : Object) : Object` | Generate speech from text and a reference voice |
| `synthesizeToFile(text; voice; output) : Object` | Convenience wrapper for `synthesize` |

Every method returns
`{ok:Boolean, stdout:Text, stderr:Text, exitCode:Integer, value:Object, events:Collection, error:Object}`.
`events` holds the JSON Lines progress events the CLI emits before its terminal
envelope, so callers can report progress after the process finishes. Failures
keep the CLI's error envelope in `error` (`{code,message{,field,details}}`).

## CLI contract

The class speaks the bundled CLI's versioned JSON protocol. A version probe
prints the component version on one line:

```json
{"protocol":1,"version":"21.0.1"}
```

Successful commands print one terminal envelope on stdout:

```json
{"ok":true,"protocol":1,"value":{}}
```

Failures print the same shape on stderr with `ok:false` and
`error:{code,message{,field,details}}`; the process exits `2` for a request
error and `1` for a runtime error. The class rejects a version that differs from
its own, so a component and its CLI must always ship together.

## Synthesis request


```4d
var $tool : cs.Chatterbox.TTS
var $result : Object
$tool:=cs.Chatterbox.TTS.new("macOS-universal")
$result:=$tool.synthesize(New object( \
  "text"; "Hello from 4D."; \
  "voice"; Folder("/VOICES").file("narrator.wav"); \
  "output"; New object("file"; Folder("/OUTPUT").file("hello.wav"); "overwrite"; True); \
  "quantization"; "q4f16"; \
  "cacheFolder"; Folder("/CACHE/chatterbox"); \
  "timeoutSeconds"; 600))
If ($result.ok)
  var $audio : Object
  $audio:=$result.value.audio
  // $audio.path, $audio.duration_ms, $audio.sha256
End if
```

Accepted keys: `text`, `voice`, `output:{file,mode,device,overwrite}`,
`quantization`, `cacheFolder`, `voiceRegistry`, `streaming`, `temperature`,
`topK`, `topP`, `repetitionPenalty`, `maxNewTokens`, `seed`, `threads`,
`requestId`, `timeoutSeconds`. Path values may be Text, `4D.File` or
`4D.Folder`; the class converts them to native paths and never builds a shell
command. `voice` also accepts a registered voice name.

`value` mirrors the CLI document: `{job_id, status, audio:{path,format,
sample_rate,channels,samples,duration_ms,sha256}, text:{characters,chunks,tokens},
voice:{name,file,sha256,duration_ms}, model:{uri,revision,quantization,
sample_rate}, playback, timing:{elapsed_ms,audio_real_time_factor}, streaming}`.

The first synthesis of a quantization downloads the pinned model revision
(about 0.56 GB for `q4f16`) unless `downloadModel` already populated the cache.
`quote` mode is unsupported; a reference voice is mandatory because the model is
zero-shot conditioned (`reference_voice_required`).

## Errors

Codes raised by the class itself: `invalid_request`, `version_mismatch`,
`invalid_protocol`, `cli_error`. Codes raised by the CLI and passed through
include `invalid_arguments`, `invalid_request`, `unsupported_quantization`,
`reference_voice_required`, `voice_not_found`, `voice_file_not_found`,
`file_exists`, `model_not_cached`, `watermark_unavailable`, `backend_error`.

## Process behaviour

The component launches `Resources/bin/<platform>/chatterbox-tts` through
`4D.SystemWorker`, closing stdin, hiding the window and waiting for a finite
timeout (default 30 s for metadata commands, 300 s for synthesis, 3600 s for
model downloads). Standard output is parsed as JSON Lines; a malformed line,
missing terminal envelope or non-numeric protocol version is `invalid_protocol`,
never a silent success. Temporary request files are written in the system
temporary folder and deleted after the call.
