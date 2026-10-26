#!/usr/bin/env python3
"""Verify the redistribution-cleared TRACE reviewer artifacts."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIGURES = (
    "pipeline.pdf",
    "figure2_rollout_fidelity.pdf",
    "figure3_temporal_dynamics.pdf",
    "figure4_interval_coverage.pdf",
    "figure5_observation_density.pdf",
)


def emit(status: str, item: str, detail: str) -> None:
    print(f"{status:5} {item}: {detail}")


def main() -> int:
    failed = False
    verification = ROOT / "RESULTS_VERIFICATION.csv"
    try:
        with verification.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        bad = [row for row in rows if row.get("status") != "MATCH"]
        ok = len(rows) == 59 and not bad
        emit("PASS" if ok else "FAIL", "numerical reconciliation", f"{len(rows)} rows; {len(bad)} non-matches")
        failed |= not ok
    except Exception as exc:
        emit("FAIL", "numerical reconciliation", str(exc))
        failed = True

    config = ROOT / "configs" / "INTERNAL_MODELLING.json"
    try:
        json.loads(config.read_text(encoding="utf-8"))
        emit("PASS", "configuration", "valid JSON")
    except Exception as exc:
        emit("FAIL", "configuration", str(exc))
        failed = True

    for name in FIGURES:
        candidates = (ROOT / "figures" / name, ROOT / "manuscript" / "figures" / name)
        valid = all(path.is_file() and path.stat().st_size > 1000 for path in candidates)
        emit("PASS" if valid else "FAIL", name, "aggregate and manuscript copies present" if valid else "missing or empty")
        failed |= not valid

    manuscript = ROOT / "manuscript" / "TRACE_IMU_final.pdf"
    manuscript_ok = manuscript.is_file() and manuscript.stat().st_size > 100_000
    emit("PASS" if manuscript_ok else "FAIL", "reviewer manuscript", f"{manuscript.stat().st_size} bytes" if manuscript.exists() else "missing")
    failed |= not manuscript_ok
    print("PASS" if not failed else "FAIL")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
