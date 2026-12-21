"""Checkpoint path compatibility, file fingerprints and atomic record writes."""
import hashlib
import json
from pathlib import Path
from uuid import uuid4


def file_sha256(path):
    """Hash file contents in 1 MiB chunks so model checkpoints need no extra full-size buffer."""
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def verify_checksum(path, expected):
    if file_sha256(path) != expected:
        raise ValueError(f"Checkpoint checksum mismatch: {path}")


def write_text_atomic(path, text):
    """Publish a complete file even when several job attempts write concurrently."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        temporary.write_text(text)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write(path, value):
    """Publish a JSON measurement record with a trailing newline."""
    write_text_atomic(path, json.dumps(value, indent=2) + "\n")


def checkpoint_hashes(directory):
    """Load bundle-relative checksums, keeping machine-local manifests outside Git."""
    result = {}
    for name in ("SHA256SUMS", "HEADSTART_SHA256SUMS"):
        path = directory / name
        if not path.is_file():
            continue
        for line in path.read_text().splitlines():
            digest, relative = line.split(maxsplit=1)
            if result.setdefault(relative, digest) != digest:
                raise ValueError(f"Conflicting checkpoint checksums for {relative}")
    return result
