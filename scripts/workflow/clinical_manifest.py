"""Common contracts for protected clinical inputs."""
import hashlib
import json
from pathlib import Path
import stat


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bound_file(root, filename, digest):
    if (not isinstance(filename, str) or Path(filename).name != filename
            or not isinstance(digest, str) or len(digest) != 64):
        raise ValueError("Invalid protected file reference")
    path = root / filename
    info = path.lstat()
    if (path.resolve(strict=True) != path or not path.is_file()
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError("Protected file is redirected or unavailable")
    if sha(path) != digest:
        raise ValueError("Protected file digest mismatch")
    return path


def load_manifest(root, name, digest, *, stage):
    manifest = json.loads(bound_file(root, name, digest).read_text(encoding="utf-8"))
    fields = {"schema_version", "stage", "receipts", "code_sha256", "budget", "inputs"}
    if set(manifest) != fields or manifest["schema_version"] != 1 or manifest["stage"] != stage:
        raise ValueError("Invalid clinical manifest version or stage")
    receipts = manifest["receipts"]
    required = {"partition", "preprocessing", "source_snapshot", "selection_protocol", "retention_approval"}
    if set(receipts) != required:
        raise ValueError("Clinical and governance receipts are required")
    for item in receipts.values():
        bound_file(root, item["filename"], item["sha256"])
    return manifest


def shared_budget(budget):
    keys = {"updates", "batch_size", "cadence", "minimum_support"}
    if set(budget) != keys or any(type(v) is not int or v < 1 for v in budget.values()):
        raise ValueError("Invalid positive integer training budget")
    if budget["cadence"] > budget["updates"]:
        raise ValueError("Checkpoint cadence exceeds the common update budget")
    return budget
