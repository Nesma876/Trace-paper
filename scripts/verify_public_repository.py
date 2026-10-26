"""Fail closed on common accidental exposures in the public TRACE repository."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_PARTS = {".git", ".venv", "__pycache__", ".pytest_cache", "tmp", "checkpoints", "logs", "data", "data_external"}
FORBIDDEN_SUFFIXES = {".pt", ".pth", ".ckpt", ".psv", ".parquet", ".feather", ".pem", ".key", ".pfx"}
FORBIDDEN_NAME_FRAGMENTS = {"patient_split", "patient-level", "patient_level"}
REQUIRED = {
    "README.md", "LICENSE", "DATA_AVAILABILITY.md", "REPRODUCIBILITY_SCOPE.md",
    "RESULTS_VERIFICATION.csv", "manuscript/TRACE_IMU_final.tex",
    "manuscript/TRACE_IMU_final.pdf", "scripts/verify_release.py",
}
SECRET_PATTERNS = (
    re.compile(rb"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----"),
    re.compile(rb"AKIA[0-9A-Z]{16}"),
    re.compile(rb"(?i)(?:api[_-]?key|client[_-]?secret|password|passwd)\s*[:=]\s*['\"][^'\"\s]{8,}"),
    re.compile(rb"(?i)(?:C:\\Users\\|/home/[^/\s]+/)"),
)
MAX_FILE_BYTES = 50 * 1024 * 1024


def candidate_files() -> list[str]:
    output = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT
    )
    return [item.decode("utf-8") for item in output.split(b"\0") if item]


def main() -> None:
    files = candidate_files()
    problems: list[str] = []
    problems.extend(f"required file missing: {name}" for name in sorted(REQUIRED) if not (ROOT / name).is_file())
    for name in files:
        path = ROOT / name
        parts = {part.lower() for part in Path(name).parts}
        lower_name = name.lower()
        if parts & FORBIDDEN_PARTS:
            problems.append(f"forbidden path: {name}")
            continue
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            problems.append(f"forbidden file type: {name}")
            continue
        if any(fragment in lower_name for fragment in FORBIDDEN_NAME_FRAGMENTS):
            problems.append(f"possible patient-level artifact: {name}")
            continue
        if not path.is_file():
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            problems.append(f"file exceeds 50 MiB: {name}")
            continue
        data = path.read_bytes()
        # This verifier necessarily contains the detection regex literals themselves.
        if name != "scripts/verify_public_repository.py" and any(pattern.search(data) for pattern in SECRET_PATTERNS):
            problems.append(f"possible secret or private workstation path: {name}")
    if problems:
        raise SystemExit("PUBLIC REPOSITORY CHECK FAILED\n- " + "\n- ".join(problems))
    print(f"PUBLIC REPOSITORY CHECK PASSED: {len(files)} files checked.")


if __name__ == "__main__":
    main()
