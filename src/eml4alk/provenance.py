"""Run metadata and content hashes for reproducible analysis records."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Iterable, Sequence


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of one file without loading it all at once."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _git_commit(project_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def build_run_metadata(
    *,
    project_root: Path,
    command: Sequence[str],
    hashed_files: Iterable[Path],
    run_id: str,
) -> dict[str, object]:
    """Build a JSON-serializable record of code, environment, and inputs."""

    hashes: dict[str, str] = {}
    for path in sorted({item.resolve() for item in hashed_files}):
        if not path.is_file():
            continue
        try:
            key = str(path.relative_to(project_root.resolve()))
        except ValueError:
            key = str(path)
        hashes[key] = sha256_file(path)
    return {
        "schema_version": 1,
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": list(command),
        "git_commit": _git_commit(project_root),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            name: _package_version(name)
            for name in ("numpy", "pandas", "scipy", "matplotlib", "PyYAML")
        },
        "sha256": hashes,
    }


def write_run_metadata(path: Path, metadata_value: dict[str, object]) -> None:
    """Write run metadata atomically as formatted JSON."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(metadata_value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
