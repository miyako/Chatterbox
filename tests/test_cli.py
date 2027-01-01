"""Native CLI tests for `chatterbox-tts`.

The suite builds the configured Rust CLI and drives the real executable, so it
covers argument quoting, the JSON Lines protocol, registry round trips and the
offline subcommands. Model-dependent synthesis is covered by the 4D host
contract, which downloads the pinned revision once per run.
"""

import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ort_runtime as runtime  # noqa: E402
REVISION = "d21799bd0354adb85e348b8a0442a8405110a2cf"
QUANTIZATIONS = {"fp16": 1664664315, "fp32": 3322678903, "q4": 724921295,
                 "q4f16": 565370537, "q8": 1123739879}


def envelope_bytes(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def write_tone(path, seconds=1.0, sample_rate=24000):
    """Write a mono PCM16 harmonic tone; no third-party audio is redistributed."""
    samples = int(seconds * sample_rate)
    data = bytearray()
    for index in range(samples):
        phase = 2.0 * 3.141592653589793 * 120.0 * index / sample_rate
        value = int(round(8200 * __import__("math").sin(phase)))
        data += struct.pack("<h", value)
    header = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt "
    header += struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)
    header += b"data" + struct.pack("<I", len(data))
    path.write_bytes(header + bytes(data))
    return path


class CLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        selected = os.environ.get("TEST_CLI_LANGUAGE")
        if selected not in (None, "none", "rust"):
            raise unittest.SkipTest("TEST_CLI_LANGUAGE selects " + selected)
        if selected == "none":
            raise unittest.SkipTest("CLI toolchains disabled by TEST_CLI_LANGUAGE=none")
        missing = [tool for tool in ("cargo", "rustc") if shutil.which(tool) is None]
        if missing:
            raise unittest.SkipTest("unavailable toolchain: " + ", ".join(missing))
        config = json.loads((ROOT / "template.json").read_text(encoding="utf-8"))
        executable_name = config["cli"] + (".exe" if os.name == "nt" else "")
        scratch = tempfile.TemporaryDirectory(prefix=".cli test 世界 ", dir=ROOT / "tests")
        cls.addClassCleanup(scratch.cleanup)
        root = Path(scratch.name)
        source = root / "source"
        shutil.copytree(ROOT / "cli", source)
        environment = os.environ.copy()
        environment.pop("CARGO_BUILD_TARGET", None)
        # Reuse the workspace target directory so dependency builds stay incremental.
        target = Path(environment.get("CARGO_TARGET_DIR") or ROOT / "cli" / "target")
        environment["CARGO_TARGET_DIR"] = str(target)
        built = target / "release" / executable_name
        result = subprocess.run(["cargo", "build", "--release", "--locked"], cwd=source,
                                env=environment, capture_output=True, timeout=3600)
        if result.returncode:
            raise RuntimeError("cargo build failed:\n"
                               + result.stdout.decode("utf-8", "replace")
                               + result.stderr.decode("utf-8", "replace"))
        execution = root / "executables with spaces 世界"
        execution.mkdir()
        cls.executable = execution / executable_name
        shutil.copy2(built, cls.executable)
        if os.name != "nt":
            # The macOS CLI loads the pinned universal ONNX Runtime beside itself.
            shutil.copy2(runtime.ensure(ROOT), execution / runtime.NAME)
            (execution / runtime.NAME).chmod(0o755)
        cls.workspace = root

    def run_cli(self, arguments, timeout=120, cwd=None):
        return subprocess.run([os.fspath(self.executable), *arguments], capture_output=True,
                              timeout=timeout, cwd=str(cwd or ROOT))

    def value(self, arguments, **kwargs):
        result = self.run_cli(arguments, **kwargs)
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["protocol"], 1)
        self.assertIs(payload["ok"], True)
        return payload["value"]

    def failure(self, arguments, code, status=2, **kwargs):
        result = self.run_cli(arguments, **kwargs)
        self.assertEqual(result.returncode, status, result.stderr)
        self.assertEqual(result.stdout, b"")
        payload = json.loads(result.stderr)
        self.assertEqual(payload["protocol"], 1)
        self.assertEqual(payload["error"]["code"], code)
        self.assertIn("message", payload["error"])
        return payload["error"]

    # -- protocol ---------------------------------------------------------
    def test_version_flag(self):
        result = self.run_cli(["--version"])
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, b'{"protocol":1,"version":"21.0.1"}\n')
        self.assertEqual(result.stderr, b"")

    def test_no_arguments_report_version(self):
        self.assertEqual(self.run_cli([]).stdout, b'{"protocol":1,"version":"21.0.1"}\n')

    def test_version_command(self):
        value = self.value(["version"])
        self.assertEqual(value["cli"], "chatterbox-tts")
        self.assertEqual(value["version"], "21.0.1")
        self.assertEqual(value["protocol_version"], 1)
        self.assertEqual(value["model"]["revision"], REVISION)
        self.assertEqual(sorted(value["model"]["quantizations"]), sorted(QUANTIZATIONS))
        self.assertIn(value["runtime"]["platform"], ("macos", "windows", "linux"))
        self.assertTrue(value["runtime"]["onnxruntime"])

    # -- metadata ---------------------------------------------------------
    def test_models_reports_pinned_quantizations(self):
        cache = self.workspace / "cache with spaces 世界"
        value = self.value(["models", "--cache", str(cache)])
        self.assertEqual(value["cache_folder"], str(cache))
        model = value["model"]
        self.assertEqual(model["revision"], REVISION)
        self.assertEqual(model["uri"], "hf://ResembleAI/chatterbox-turbo-ONNX")
        self.assertEqual(model["default_quantization"], "q4f16")
        self.assertTrue(model["folder"].endswith(REVISION))
        for name, total in QUANTIZATIONS.items():
            entry = model["quantizations"][name]
            self.assertEqual(entry["files"], 13)
            self.assertEqual(entry["total_bytes"], total)
            self.assertEqual(entry["present"], 0)
            self.assertEqual(entry["kv_cache_dtype"], "f16" if name in ("fp16", "q4f16") else "f32")

    def test_status_reports_empty_cache(self):
        cache = self.workspace / "empty cache"
        value = self.value(["status", "--cache", str(cache)])
        self.assertEqual(value["jobs"], [])
        self.assertEqual(value["voices"], 0)
        self.assertEqual(value["model"]["cached_quantizations"], [])
        self.assertEqual(value["model"]["revision"], REVISION)

    def test_devices_lists_objects(self):
        value = self.value(["devices"])
        self.assertEqual(value["count"], len(value["devices"]))
        for device in value["devices"]:
            self.assertIsInstance(device["name"], str)
            self.assertIsInstance(device["channels"], int)
            self.assertIsInstance(device["sample_rate"], int)
            self.assertIsInstance(device["default"], bool)

    def test_doctor_exits_zero_with_checks(self):
        cache = self.workspace / "doctor cache"
        value = self.value(["doctor", "--cache", str(cache)])
        names = [check["name"] for check in value["checks"]]
        for expected in ("cli", "onnxruntime", "cache_folder", "model", "chunker"):
            self.assertIn(expected, names)
        self.assertEqual(value["cache_folder"], str(cache))
        self.assertEqual(value["model_revision"], REVISION)
        self.assertIsInstance(value["ok"], bool)
        model = next(check for check in value["checks"] if check["name"] == "model")
        self.assertIn(model["status"], ("passed", "skipped", "failed"))

    # -- voices -----------------------------------------------------------
    def test_voice_registry_round_trip(self):
        registry = self.workspace / "voices 世界"
        tone = write_tone(self.workspace / "reference tone.wav", seconds=1.0)
        added = self.value(["add-voice", "--name", "host-fixture", "--file", str(tone),
                            "--voice-registry", str(registry)])
        self.assertEqual(added["voice"]["name"], "host-fixture")
        self.assertEqual(added["voice"]["sample_rate"], 24000)
        self.assertGreaterEqual(added["voice"]["duration_ms"], 900)
        listed = self.value(["voices", "--voice-registry", str(registry)])
        self.assertEqual(listed["count"], 1)
        self.assertEqual(listed["voices"][0]["name"], "host-fixture")
        removed = self.value(["remove-voice", "--name", "host-fixture",
                              "--voice-registry", str(registry)])
        self.assertEqual(removed["removed"], "host-fixture")
        self.assertEqual(self.value(["voices", "--voice-registry", str(registry)])["count"], 0)

    def test_add_voice_rejects_missing_file(self):
        registry = self.workspace / "voices empty"
        self.failure(["add-voice", "--name", "missing", "--file", str(self.workspace / "absent.wav"),
                      "--voice-registry", str(registry)], "voice_file_not_found")

    # -- failures ---------------------------------------------------------
    def test_unknown_command(self):
        error = self.failure(["unknown-command"], "invalid_arguments")
        self.assertEqual(error["field"], "command")
        self.assertIn("unknown-command", error["message"])

    def test_missing_option_value(self):
        self.failure(["models", "--cache"], "invalid_arguments")
        self.failure(["synthesize", "--voice"], "invalid_arguments")

    def test_unknown_option(self):
        error = self.failure(["models", "--bogus", "value"], "invalid_arguments")
        self.assertIn("--bogus", error["message"])

    def test_unsupported_quantization(self):
        error = self.failure(["download-model", "--quantization", "bogus"],
                             "unsupported_quantization")
        self.assertEqual(error["field"], "quantization")

    def test_synthesis_requires_text(self):
        error = self.failure(["synthesize", "--output", str(self.workspace / "out.wav")],
                             "invalid_request")
        self.assertEqual(error["field"], "text")

    def test_synthesis_requires_existing_voice(self):
        missing = self.workspace / "missing reference.wav"
        self.failure(["synthesize", "--text", "Hello", "--voice", str(missing),
                      "--output", str(self.workspace / "out.wav")], "voice_not_found")

    def test_synthesis_refuses_to_overwrite(self):
        existing = write_tone(self.workspace / "keep me.wav", seconds=1.0)
        tone = write_tone(self.workspace / "reference.wav", seconds=1.0)
        error = self.failure(["synthesize", "--text", "Hello", "--voice", str(tone),
                              "--output", str(existing), "--cache", str(self.workspace / "cache")],
                             "file_exists")
        self.assertEqual(error["field"], "output.file")
        self.assertEqual(existing.read_bytes()[:4], b"RIFF")

    def test_request_file_mode_reports_missing_text(self):
        request = self.workspace / "request.json"
        request.write_text(json.dumps({"output": {"file": str(self.workspace / "out.wav")}}),
                           encoding="utf-8")
        error = self.failure(["synthesize", "--request", str(request)], "invalid_request")
        self.assertEqual(error["field"], "text")

    def test_request_file_must_be_json_object(self):
        request = self.workspace / "scalar.json"
        request.write_text("[]", encoding="utf-8")
        self.failure(["synthesize", "--request", str(request)], "invalid_request")

    def test_serve_rejects_malformed_request(self):
        result = subprocess.run([os.fspath(self.executable), "serve"], input=b"not json\nshutdown\n",
                                capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = [json.loads(line) for line in result.stdout.decode("utf-8").splitlines() if line]
        self.assertEqual(lines[0]["error"]["code"], "invalid_request")
        self.assertEqual(lines[-1]["value"]["status"], "stopped")

    @unittest.skipUnless(os.name == "posix", "raw byte arguments require POSIX")
    def test_malformed_utf8_arguments(self):
        for arguments in ([b"models", b"--cache", b"\xff"], [b"\x80"], [b"--version", b"\xff"]):
            result = subprocess.run([os.fspath(self.executable).encode(), *arguments],
                                    capture_output=True, timeout=60)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, b"")
            payload = json.loads(result.stderr)
            self.assertEqual(payload["error"]["code"], "invalid_arguments")


if __name__ == "__main__":
    unittest.main()
