# Third-party notices

The component itself is MIT (see `LICENSE` in the repository root).

## Bundled native executable

`Resources/bin/macOS/chatterbox-tts` and `Resources/bin/Windows/chatterbox-tts.exe`
are built from this repository's Rust CLI (`cli/`). ONNX Runtime is distributed
under the MIT license (`ONNXRuntime-LICENSE-MIT.txt`). The Rust standard library
notice is `Rust-LICENSE-MIT.txt`.

The Windows executable statically links ONNX Runtime 1.28.0 and uses the dynamic
MSVC C/C++ runtime (`VCRUNTIME140.dll`, `MSVCP140.dll` from the Microsoft Visual
C++ 2015-2022 Redistributable), because the prebuilt static ONNX Runtime archives
are compiled against it; these Microsoft runtime DLLs are neither modified nor
redistributed here.

The macOS executable links its own C/C++ runtime statically and loads the
unmodified universal `Resources/bin/macOS/libonnxruntime.dylib` (ONNX Runtime
1.29.0, Intel and Apple Silicon). `package.json.runtime.macOS` pins that library
by commit URL and SHA256; it is redistributed here under the same MIT license and
the macOS executable cannot run without it beside the executable.

Crates linked into the executable (all MIT/Apache-2.0) include `ort`/`ort-sys`,
`tokenizers`, `serde`/`serde_json`, `clap`, `ureq`, `cpal`, `hound`, `sha2`,
`half` and `memmap2`. Their license texts are available in each crate's package
metadata; run `cargo metadata` in `cli/` for the exact resolved set.

## Model weights

Weights are **not** bundled. The user downloads them on first use from
`https://huggingface.co/ResembleAI/chatterbox-turbo-ONNX` at revision
`d21799bd0354adb85e348b8a0442a8405110a2cf`, which is MIT licensed
(`Chatterbox-model-LICENSE-MIT.txt`). Nothing is redistributed by this
repository or by the release archive.

## 4D

4D and tool4d are separately licensed vendor products and are not part of this
MIT component.
