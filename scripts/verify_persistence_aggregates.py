"""Verify released strong-reference aggregates and paired score accounting."""
import csv
from pathlib import Path
import math

ROOT = Path(__file__).resolve().parents[1] / "results" / "probabilistic_persistence"

def read(name):
    with (ROOT / (name + ".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))

def main():
    cmp = read("probabilistic_baseline_comparisons")
    adj = read("probabilistic_baseline_multiplicity")
    records = read("probabilistic_score_decomposition")
    key = lambda r, name: (r["partition"], name, r["horizon"], r["metric"])
    score = {key(r,r["model"]):float(r["score"]) for r in records}
    assert len(cmp) == 192 and len(adj) == 16 and len(score) == 176
    assert sum(float(r["simultaneous_ci_low"]) > 0 for r in adj) == 5
    assert sum(float(r["simultaneous_ci_high"]) < 0 for r in adj) == 0
    for r in cmp:
        for name, field in (("model", "model_score"), ("reference", "reference_score")):
            assert math.isclose(score[key(r,r[name])],float(r[field]),rel_tol=1e-6,abs_tol=1e-7)
        assert int(r["finite_draws"]) == 2000
    for r in adj:
        assert int(r["finite_draws"]) == 50000
    print("Verified all 192 comparisons, 16 adjusted contrasts and 176 score decompositions.")

if __name__ == "__main__":
    main()
