from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

MANIFEST_FILENAME = "file_manifest.json"


@dataclass(frozen=True)
class FileSyncPlan:
    unchanged_files: list[Path]
    added_files: list[Path]
    modified_files: list[Path]
    deleted_sources: list[str]
    current_hashes: dict[str, str]

    @property
    def files_to_ingest(self) -> list[Path]:
        """Files that need to be parsed, chunked, and embedded."""
        return sorted(self.added_files + self.modified_files)

    @property
    def sources_to_delete(self) -> list[str]:
        """Source filenames whose stale chunks must be removed before upserting."""
        modified_names = {path.name for path in self.modified_files}
        return sorted(modified_names | set(self.deleted_sources))


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file in 64 KiB chunks."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while block := handle.read(65536):
            hasher.update(block)
    return hasher.hexdigest()


def resolve_manifest_path(
    persist_directory: Path,
    collection_name: str,
) -> Path:
    """Locate the JSON manifest tracking ingested file hashes for a collection."""
    safe_col = "".join(c if c.isalnum() or c in {"_", "-"} else "_" for c in collection_name)
    return persist_directory / f"{safe_col}_{MANIFEST_FILENAME}"


def load_manifest(manifest_path: Path) -> dict[str, str]:
    """Load `{source_name: sha256}` mapping from disk if present."""
    if not manifest_path.exists():
        return {}
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k): str(v) for k, v in raw.items()}
    except (OSError, json.JSONDecodeError):
        return {}
    return {}


def save_manifest(manifest_path: Path, hashes: dict[str, str]) -> None:
    """Atomically write updated `{source_name: sha256}` manifest to disk."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(dict(sorted(hashes.items())), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp_path.replace(manifest_path)


def clear_manifest(manifest_path: Path) -> None:
    """Delete the file hash manifest if it exists."""
    if manifest_path.exists():
        manifest_path.unlink()


def build_sync_plan(files: list[Path], manifest_path: Path) -> FileSyncPlan:
    """Compare current files in TrainData against saved SHA-256 manifest."""
    previous = load_manifest(manifest_path)
    current_hashes: dict[str, str] = {}

    unchanged: list[Path] = []
    added: list[Path] = []
    modified: list[Path] = []

    for file_path in sorted(files):
        digest = compute_file_sha256(file_path)
        source_name = file_path.name
        current_hashes[source_name] = digest

        if source_name not in previous:
            added.append(file_path)
        elif previous[source_name] == digest:
            unchanged.append(file_path)
        else:
            modified.append(file_path)

    deleted_sources = sorted(set(previous.keys()) - set(current_hashes.keys()))

    return FileSyncPlan(
        unchanged_files=unchanged,
        added_files=added,
        modified_files=modified,
        deleted_sources=deleted_sources,
        current_hashes=current_hashes,
    )
