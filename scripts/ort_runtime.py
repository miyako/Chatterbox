#!/usr/bin/env python3
"""Provisions the pinned universal macOS ONNX Runtime shared library.

The Rust CLI links ONNX Runtime statically on Windows. macOS instead loads a
pinned ``libonnxruntime.dylib`` from its own directory, because Microsoft stopped
publishing x86_64 macOS runtimes after 1.22 and only 1.25+ ships the
``GatherBlockQuantized`` kernel that the pinned q4 model graphs need. The
library is a universal (Intel + Apple Silicon) build, so one bundled copy serves
both macOS slices of the universal CLI.

The pin lives in ``package.json.runtime.macOS``: an exact HTTPS URL on a commit
SHA, a SHA256 digest and the ONNX Runtime version used by the notices.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import stat
import struct
import sys
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
NAME = "libonnxruntime.dylib"
DOWNLOAD_HOSTS = {"raw.githubusercontent.com", "objects.githubusercontent.com"}
MAXIMUM_BYTES = 256 * 1024 * 1024
CPU_TYPES = {"x86_64": 0x01000007, "arm64": 0x0100000C}


def spec(root=ROOT):
    """Return the pinned macOS runtime descriptor from package.json."""
    root = Path(root)
    config = json.loads((root / "package.json").read_text(encoding="utf-8"))
    runtime = config.get("runtime")
    mac = runtime.get("macOS") if isinstance(runtime, dict) else None
    if not isinstance(mac, dict):
        raise ValueError("package.json.runtime.macOS must pin the bundled ONNX Runtime")
    url = mac.get("url")
    digest = mac.get("sha256")
    version = mac.get("version")
    parsed = urllib.parse.urlsplit(url or "")
    parts = [part for part in parsed.path.split("/") if part]
    if (parsed.scheme != "https" or parsed.hostname not in DOWNLOAD_HOSTS
            or parsed.username or parsed.password or parsed.port not in (None, 443)
            or parsed.query or parsed.fragment
            or parts[:2] != ["miyako", "onnx-genai"]
            or parts[3:] != ["cpp", "macOS", NAME]
            or not is_sha1(parts[2] if len(parts) > 2 else "")):
        raise ValueError("runtime.macOS.url must pin a commit SHA on the documented HTTPS origin")
    if not is_hex(digest):
        raise ValueError("runtime.macOS.sha256 must be a 64-hex digest")
    if not isinstance(version, str) or not version:
        raise ValueError("runtime.macOS.version must name the bundled ONNX Runtime release")
    return {"version": version, "url": url, "sha256": digest.lower(), "commit": parts[2]}


def declared(root=ROOT):
    """Return the pin, or None when a package declares no bundled runtime.

    A missing ``runtime`` block is legitimate for synthetic fixtures and for
    components whose CLI links every dependency statically; a malformed block
    still fails closed through ``spec()``.
    """
    config = json.loads((Path(root) / "package.json").read_text(encoding="utf-8"))
    if "runtime" not in config:
        return None
    return spec(root)


def is_hex(value):
    return (isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdefABCDEF" for character in value))


def is_sha1(value):
    return (isinstance(value, str) and len(value) == 40
            and all(character in "0123456789abcdefABCDEF" for character in value))


def checked_url(url):
    parsed = urllib.parse.urlsplit(url)
    if (parsed.scheme != "https" or parsed.hostname not in DOWNLOAD_HOSTS
            or parsed.username or parsed.password or parsed.port not in (None, 443)):
        raise ValueError("ONNX Runtime download left the pinned HTTPS origin")
    return url


class PinnedRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, newurl):
        checked_url(newurl)
        return super().redirect_request(request, response, code, message, headers, newurl)


def cached_path(root=ROOT):
    return Path(root).resolve() / "build" / "runtime" / "macOS" / NAME


def download(root=ROOT):
    """Download the pinned library into ``build/runtime/macOS`` and verify it."""
    descriptor = spec(root)
    destination = cached_path(root)
    if any(path.is_symlink() for path in [destination, *destination.parents]):
        raise ValueError("runtime cache path must not traverse symlinks")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".download")
    sha = hashlib.sha256()
    size = 0
    try:
        opener = urllib.request.build_opener(PinnedRedirectHandler())
        with opener.open(checked_url(descriptor["url"]), timeout=120) as response, \
                temporary.open("wb") as output:
            checked_url(response.geturl())
            while chunk := response.read(1024 * 1024):
                size += len(chunk)
                if size > MAXIMUM_BYTES:
                    raise ValueError("ONNX Runtime download exceeds the accepted size")
                sha.update(chunk)
                output.write(chunk)
        if sha.hexdigest().lower() != descriptor["sha256"]:
            raise ValueError("ONNX Runtime SHA-256 mismatch")
        verify(temporary, descriptor)
        temporary.chmod(0o755)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def verify(path, descriptor=None, root=ROOT):
    """Fail unless ``path`` is the pinned universal Mach-O library."""
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"missing regular ONNX Runtime library: {path}")
    descriptor = descriptor or spec(root)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != descriptor["sha256"]:
        raise ValueError("bundled ONNX Runtime does not match the pinned SHA256")
    data = path.read_bytes()
    if data[:4] != b"\xca\xfe\xba\xbe":
        raise ValueError("bundled ONNX Runtime must be a universal 64-bit Mach-O")
    count = struct.unpack_from(">I", data, 4)[0]
    if count != 2 or len(data) < 8 + count * 20:
        raise ValueError("bundled ONNX Runtime must contain Intel and ARM slices")
    architectures = set()
    for index in range(count):
        position = 8 + index * 20
        cpu = struct.unpack_from(">I", data, position)[0]
        offset, size = struct.unpack_from(">II", data, position + 8)
        if (offset < 8 + count * 20 or size < 32 or offset + size > len(data)
                or data[offset:offset + 4] != b"\xcf\xfa\xed\xfe"
                or struct.unpack_from("<I", data, offset + 4)[0] != cpu):
            raise ValueError("invalid Mach-O slice header or bounds in the bundled ONNX Runtime")
        architectures.add(cpu)
    if architectures != set(CPU_TYPES.values()):
        raise ValueError("bundled ONNX Runtime must carry x86_64 and arm64 slices")
    return descriptor


def apply_mode(path):
    mode = stat.S_IMODE(Path(path).stat().st_mode)
    if mode != 0o755:
        Path(path).chmod(0o755)


def ensure(root=ROOT):
    """Return the cached pinned library, downloading it once when necessary."""
    path = cached_path(root)
    if path.is_file() and not path.is_symlink():
        try:
            verify(path, root=root)
        except ValueError:
            path.unlink()
        else:
            apply_mode(path)
            return path
    return download(root)


def stage(root, destination):
    """Copy the pinned library into ``destination`` for a component or build."""
    destination = Path(destination)
    if destination.is_symlink():
        raise ValueError("ONNX Runtime staging destination must not be a symlink")
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / NAME
    if target.is_symlink():
        raise ValueError("staged ONNX Runtime must not be a symlink")
    shutil.copyfile(ensure(root), target)
    target.chmod(0o755)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--destination", type=Path,
                        help="copy the pinned library into this directory")
    arguments = parser.parse_args()
    try:
        if arguments.destination is None:
            print(ensure(arguments.root))
        else:
            print(stage(arguments.root, arguments.destination))
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(f"ONNX Runtime provisioning failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
