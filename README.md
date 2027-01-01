# Chatterbox for 4D

A **4D component** that turns English text into speech with
[Chatterbox Turbo](https://huggingface.co/ResembleAI/chatterbox-turbo-ONNX),
using a short reference recording to set the voice (zero-shot cloning). Install
it like any Dependency Manager component; call it from host code with three
lines:

```4d
var $tts : cs.Chatterbox.TTS
$tts:=cs.Chatterbox.TTS.new("macOS-universal")
$done:=$tts.synthesizeToFile("Hello from 4D."; Folder("/VOICES").file("narrator.wav"); Folder("/OUTPUT").file("hello.wav")).ok
```

No plug-in, no Python, no web service, no account: the component ships its own
native `chatterbox-tts` executable and runs it as a child process, so it works in
4D Server, 4D Developer and merges alike (macOS and Windows x64).

* **Input** — English text plus a reference WAV (a registered voice name also works).
* **Output** — 24 kHz mono WAV on disk, or straight to an output device.
* **Model** — downloaded once on first synthesis (pinned revision, 0.56–3.3 GB
  depending on quantization) into a cache folder you choose.
* **Cost** — about 0.1–0.6× real time per synthesized second on an M-series Mac.

## Install

Add the dependency in the host's Dependency Manager (**GitHub**, tag `0.1.0`),
or declare it:

```json
{
  "version": 2100,
  "dependencies": {
    "Chatterbox": {"github": "miyako/Chatterbox", "tag": "0.1.0"}
  }
}
```

Manual install: unzip the release asset and copy `Chatterbox.4dbase` into the
host's `Components/` folder. The classes appear as `cs.Chatterbox.*`; the
namespace is fixed by the component, so host code always uses
`cs.Chatterbox.TTS`.

Component tags are **prefix-free**: `0.1.0`, not `v0.1.0` (see
[Release versions and Dependency Manager tags](#release-versions-and-dependency-manager-tags)).

`0.1.0` is the current release: the macOS executable and its ONNX Runtime
library are Developer ID signed and notarized (the DMG is stapled), so the
component installs and runs without a Gatekeeper override. The Windows x64
executable is unsigned until this repository is enrolled in central
Authenticode signing. The standalone CLI is released separately as
`cli-0.1.0`.

## First call

```4d
var $tts : cs.Chatterbox.TTS
var $result : Object
var $target : Text

$target:="macOS-universal"
If (Is Windows)
	$target:="Windows-x64"
End if
$tts:=cs.Chatterbox.TTS.new($target)

// 1. Check that the runtime, cache folder and audio device are usable.
$result:=$tts.doctor(New object("cacheFolder"; Folder("/CACHE/chatterbox")))
If (Not($result.value.ok))
	// $result.value.checks lists what failed, with details.
End if

// 2. Fetch the smallest quantization once (566 MB). Skip it to let the first
//    synthesize call download implicitly.
$result:=$tts.downloadModel("q4f16"; New object("cacheFolder"; Folder("/CACHE/chatterbox")))

// 3. Synthesize.
$result:=$tts.synthesize(New object( \
	"text"; "The quick brown fox jumps over the lazy dog."; \
	"voice"; Folder("/VOICES").file("narrator.wav"); \
	"output"; New object("file"; Folder("/OUTPUT").file("fox.wav"); "overwrite"; True); \
	"cacheFolder"; Folder("/CACHE/chatterbox"); \
	"quantization"; "q4f16"; \
	"timeoutSeconds"; 600))
If ($result.ok)
	// $result.value.audio.path, .duration_ms, .sha256
	// $result.value.timing.audio_real_time_factor
Else
	ALERT($result.error.code+": "+$result.error.message)
End if
```

Calls block the calling 4D process. Run long syntheses with `CALL WORKER` (or in
a preemptive worker) so the user interface stays responsive; the defaults allow
five minutes of synthesis and one hour for a model download.

### Reference voices

`voice` accepts a WAV file (8 kHz and up, mono or stereo, PCM 16/24/32-bit or
float) or the name of a registered voice. Registering copies the audio into the
cache so later calls reference a stable file. The class API deliberately exposes
only synthesis and metadata; manage the registry with the bundled executable
(or `chatterbox-tts` from the CLI release):

```sh
chatterbox-tts add-voice --name narrator --file narrator.wav --voice-registry /CACHE/voices
chatterbox-tts voices --voice-registry /CACHE/voices
chatterbox-tts remove-voice --name narrator --voice-registry /CACHE/voices
```

5–10 seconds of clean speech is enough; longer references cost conditioning time
but do not necessarily improve fidelity. The model is English-only.

## API at a glance

Full contract: [TTS class documentation](component/Chatterbox/Documentation/Classes/TTS.md).

| Method | Returns | Use it for |
| --- | --- | --- |
| `new(target)` | `cs.Chatterbox.TTS` | `"macOS-universal"` or `"Windows-x64"` |
| `version()` | `{ok,value,error}` | Confirm the bundled executable matches the component |
| `doctor(options)` | `{ok,value,error}` | Diagnose runtime, cache, model, voices, audio output |
| `models(options)` | `{ok,value,error}` | Model revision, quantization sizes, cache state |
| `downloadModel(quantization;options)` | `{ok,value,error}` | Pre-fetch `q4f16`, `q8`, `fp16`, `fp32` or `q4` |
| `voices(options)` | `{ok,value,error}` | List registered voices |
| `devices()` | `{ok,value,error}` | Enumerate audio output devices |
| `status(options)` | `{ok,value,error}` | Cache and job summary |
| `synthesize(request)` | `{ok,value,events,error}` | Everything, including streaming to a device |
| `synthesizeToFile(text;voice;output)` | `{ok,value,events,error}` | The common case |

Every result carries `ok`, `stdout`, `stderr`, `exitCode`, `events` and `error`.
`events` holds the JSON Lines progress stream the CLI emitted before its final
envelope, in case you want a progress bar after the call returns.

`request` keys: `text`, `voice`, `output:{file,mode,device,overwrite}`,
`quantization`, `cacheFolder`, `voiceRegistry`, `streaming`, `temperature`,
`topK`, `topP`, `repetitionPenalty`, `maxNewTokens`, `seed`, `threads`,
`requestId`, `timeoutSeconds`. Paths may be Text, `4D.File` or `4D.Folder`; the
class converts them, never builds a shell command and never touches `PATH`.

### Failure codes worth handling

| Code | Meaning |
| --- | --- |
| `reference_voice_required` | The model is zero-shot; a voice must be supplied |
| `voice_not_found` / `voice_file_not_found` | Named voice unregistered, or the WAV is missing |
| `model_not_cached` | No model in `cacheFolder` and downloads were disabled |
| `unsupported_quantization` | Unknown quantization name |
| `file_exists` | Output file exists and `overwrite` was not requested |
| `invalid_request` / `invalid_arguments` | Malformed request; `field` names the offender |
| `version_mismatch` | Component and bundled executable versions disagree |
| `unsupported_architecture` | Target string does not match the host platform |
| `missing_executable` / `launch_failed` | Bundled binary missing or could not start |
| `invalid_protocol` | The executable produced output that is not JSON Lines protocol 1 |

## Requirements

| Surface | Specification |
| --- | --- |
| 4D | Project compatibility 2060 (4D 20.7 LTS); Dependency Manager GitHub support 20 R6+ |
| macOS | macOS 12+, universal (Apple Silicon + Intel). The CLI ships with `Resources/bin/macOS/libonnxruntime.dylib`, which must stay beside the executable |
| Windows | Windows 10+, **x64 only**; pass `"Windows-x64"` explicitly, Windows ARM64 is not supported. The bundled executable needs the Microsoft Visual C++ 2015-2022 Redistributable (x64) |
| Disk | 566 MB (`q4f16`) to 3.3 GB (`fp32`) per downloaded quantization, plus outputs |
| Memory | About 1.5 GB resident while synthesizing with `q4f16` |
| Audio output | Any CoreAudio/WASAPI output device for `streaming` and `playback` |

The component is MIT. The model weights are downloaded from Hugging Face under
their own MIT license and are not redistributed here; see
[bundled notices](component/Chatterbox/Resources/licenses/NOTICE.md).

## How it works

```text
Chatterbox.4dbase/
  Project/Sources/Classes/
    TTS.4dm                     the public feature API (cs.Chatterbox.TTS)
    _CLI.4dm                    resolves Resources/bin and validates the target
    _Process.4dm                quoting, SystemWorker, timeouts, exit status
  Resources/bin/macOS/chatterbox-tts         universal, uses the adjacent dylib
  Resources/bin/macOS/libonnxruntime.dylib   ONNX Runtime 1.29, universal
  Resources/bin/Windows/chatterbox-tts.exe   x64, static ONNX Runtime (/MD CRT)
```

`TTS` writes a temporary JSON request, runs
`chatterbox-tts synthesize --request <file>`, parses the JSON Lines reply and
deletes the temporary file. There is no server, no port, no daemon and no
background process: if the host stops, nothing is left running. Model inference
happens inside the child process, which is why a synthesis call should run off
the user's main process.

The executable speaks protocol 1 on both platforms, LF line endings, UTF-8:

| Invocation | Status | stdout |
| --- | --- | --- |
| `chatterbox-tts --version` | 0 | `{"protocol":1,"version":"21.0.0"}` |
| `chatterbox-tts models --cache DIR` | 0 | `{"protocol":1,"ok":true,"value":{...}}` |
| `chatterbox-tts synthesize --request FILE` | 0 | progress events, then `{"protocol":1,"ok":true,"value":{...}}` |
| any invalid argument/request | 2 | empty; `{"protocol":1,"error":{...}}` on stderr |

Every command already emits exactly one machine-readable stream, so the class
never scrapes prose; human-readable diagnostics go to stderr.

## Troubleshooting

* **`invalid_protocol` right after install** — the release archive was modified
  or partially extracted. Reinstall; the class checks the executable version on
  the first `version()` call.
* **`reference_voice_required`** — pass `voice`. Silence is not a valid
  reference; use 5–10 s of real speech.
* **First call is slow** — that run downloads and verifies the model. Pre-fetch
  with `downloadModel` during installation, or ship a warm cache folder.
* **`unsupported_architecture`** — pass `"Windows-x64"` on Windows and
  `"macOS-universal"` (or nothing) on macOS.
* **Garbled or clipped audio** — check the device name reported by `devices()`
  and the `sample_rate` the CLI selected; WAV output is always 24 kHz mono.
* **Antivirus latency on Windows** — the executable is a single 26 MB binary;
  add the component folder to the scanner's exclusions if first launch is slow.
* **`backend_error` naming `libonnxruntime.dylib`** — the macOS CLI loads ONNX
  Runtime from its own directory. Keep the dylib beside the executable when
  copying the CLI out of the component.

## Release versions and Dependency Manager tags

Use **prefix-free component versions and tags**: `0.1.0`, not `v0.1.0`. Version
metadata, the release tag and any signing proof must agree exactly; Build
publishes stable `X.Y.Z` tags and a release display title cannot repair a
prefixed tag.

The official [Follow 4D version guide](https://blog.4d.com/follow-4d-version-a-smarter-way-to-manage-your-dependencies/)
describes a separate **host-version-aligned** scheme: LTS `x.y.p` (for example
`20.2.3` for the 4D 20.2 line) and R releases `xRy.p` (`20R3.2`). An ordinary
component release such as `0.1.0` does **not** imply Follow4D compatibility, and
this pipeline does not publish `20R3.2`-style tags. Choose one scheme per
component.

Existing `vX.Y.Z` tags stay intact; the planner reads them as history so a new
release cannot go backwards, and emits only prefix-free tags for new builds.

## Maintainer reference

This repository is a 4D CLI component: a Rust CLI plus a thin 4D wrapper. The
canonical implementation and acceptance playbook is [AGENTS.md](AGENTS.md).

```sh
python3 -m pip install -r tooling/requirements-workflow.txt   # YAML validator
python3 scripts/workflow_contract.py --root .                  # offline contract check
python3 scripts/doctor.py --root .                             # tools/platform report
python3 -m unittest discover -s tests -v                       # Python + native CLI tests
python3 scripts/build_cli.py --root . --target macos-arm64     # or macos-x64, windows-x64
python3 scripts/ci_config.py download-tool4d --root .          # free headless 4D 20.7
python3 scripts/accept_local.py --root . --repository miyako/Chatterbox \
  --tool4d .tools/tool4d.app/Contents/MacOS/tool4d
```

`build_cli.py` records `build/<target>/build-manifest.json` binding source
inputs, commit and binary hash; `ci_config.py assemble` builds the macOS
universal binary with `lipo` and refuses mixed or stale manifests.
`accept_local.py` runs the real source-host test, compiles the component with
tool4d, packs `dist/Chatterbox.zip` and re-tests the unpacked compiled package.
Local results are always `release_ready:false`; hosted Windows/macOS Intel and
Windows 4D remain separate observations.

Exactly three workflows exist: nonpublishing **CI** (`ci.yml`), combined
**Build** (`build.yml`) and the manual **Windows signing canary** (`windows-signing.yml`) that proves this
repository's executable can be signed by the central service without publishing
anything. Keep them; `workflow-contract.json` pins their semantics.
Build publishes `Chatterbox.zip` after downloading and re-verifying every native
artifact, compiling, and loading the unpacked package in a real 4D host.

The CLI itself is released separately from the component (assets
`chatterbox-tts-cli-macos-universal.zip` and `-windows-x64.zip`), built by CI and
published manually. When the version is listed in `release-policy.json`, the
macOS asset is repacked from the accepted, stapled component DMG, so it carries
the same Developer ID-signed, notarized executable and dylib; a ZIP cannot hold
a stapled ticket, so Gatekeeper validates the notarization online on first
launch.

ONNX Runtime is pinned per platform. Windows links 1.28 statically, so the asset
is one executable. macOS cannot: Microsoft stopped publishing x86_64 macOS
runtimes after 1.22, and only 1.25+ carries the `GatherBlockQuantized` kernel the
pinned q4 model graphs need, so the universal CLI loads the pinned universal
`libonnxruntime.dylib` (1.29) that `package.json.runtime.macOS` downloads and
verifies by SHA256, and the macOS assets ship it next to the executable
(notarized releases carry the same library plus a codesignature). The
same gap is why there is no Windows ARM64 CLI asset: ONNX Runtime would print a
cpuinfo diagnostic on Snapdragon hosts and corrupt the stderr protocol.

### Optional signing/notarization

Both platforms are signed for every release. The current policy is
`{"schema":1,"apple_notarized_versions":["*"],"windows_authenticode_versions":["*"]}`:
`apple_notarized_versions` lists the exact component versions (no `v`) that must be
Apple-notarized, and `windows_authenticode_versions` lists the versions that must
carry a central Authenticode signature; `["*"]` means every version, and both
lists are empty by default in the template. Windows signing stages only
`chatterbox-tts.exe` through `miyako/4d-windows-signing`, which allowlists this
repository's [Windows signing canary](.github/workflows/windows-signing.yml) and
[Build](.github/workflows/build.yml); the canary must pass before a release
relies on it. Register the six Apple secret names using the
[user-owned credential setup guide](AGENTS.md#user-owned-credential-setup-and-reuse)
and [scripts/set-release-secrets.sh](scripts/set-release-secrets.sh), which the
user runs; agents never handle credential values. Signing happens after
compilation, and the final ZIP is unpacked and host-tested again before
publication.

## Icons and licensing

`assets/logo.png` (512×512 RGBA) and `assets/logo.svg` (PNG-in-SVG) are copied
into `Resources/` by the build; `python3 scripts/generate_icons.py --check`
fails when the committed copies are stale. The master artwork is
`assets/logo-source.png`: replace it and run
`python3 scripts/generate_icons.py --from-source` to rebuild both derived icons
with their `Resources/` copies (that authoring step needs Pillow locally; the
build and `--check` do not). Commit the master and both derived files together.

The scaffold, CLI and tests are MIT ([LICENSE](LICENSE)). ONNX Runtime and the
model carry their own MIT notices, bundled in
`component/Chatterbox/Resources/licenses/`. 4D and tool4d are separately
licensed vendor products.


## Component package layout and releases

The authoritative component version is stored in the root `Info.plist` and is
synchronized with `package.json`, `template.json`, CLI metadata, documentation
and host contracts. Release archives contain `<repository>.4dbase/Contents/`
with `Contents/Info.plist` and the component resources under `Contents/`.

For tool4d 20.8 host acceptance only, `scripts/test_4d.py` stages a temporary
exact-byte runtime view with the archived `.4DZ`, `Resources`, and `Libraries`
adjacent to one another. This view is test-only and is never substituted for the
strict `Contents/`-based release ZIP.

Run **Build** on `main` with the optional semantic `mode` input (patch is the
default). One dispatch bumps and synchronizes the plist and other version
surfaces, commits the prepared source, validates that exact commit, and uses
the bumped version as the prefix-free tag. The former standalone version-bump
workflow is no longer used. Existing tags, releases and signing policy entries
are not rewritten.
