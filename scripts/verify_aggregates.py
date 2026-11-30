"""Verify public aggregate results and headline manuscript values."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT/"results"/name).open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    for line in (ROOT/"results/SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ",1)
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name
    ref = json.loads((ROOT/"results/predictive_fit/prespecified_comparisons.json").read_text())
    assert round(ref["primary"]["difference"],5)==.00360
    assert [round(x,5) for x in ref["primary"]["ci"]]==[-.04242,.06224]
    assert [round(x,5) for x in ref["secondary"]["ci"]]==[.00148,.00585]
    assert ref["secondary"]["finite"]==1999
    det=read("deterministic/adjusted_48h_comparisons.csv")
    assert len(det)==16 and all(float(r["adjusted_low"])>0 for r in det)
    assert all(math.isclose(float(r["learned"])-float(r["persistence"]), float(r["difference"]),
                            rel_tol=1e-10) for r in det)
    prob=read("probabilistic/probabilistic_comparisons.csv")
    assert len(prob)==160 and all(int(r["finite"])==2000 for r in prob)
    against=[r for r in prob if r["model"]!="linear_ar" and r["reference"]=="persistence"]
    assert len(against)==48 and all(float(r["ci_high"])<0 for r in against)
    assert all(int(r["selected_patients"])==64 for r in prob)
    native=read("native_units/native_unit_results.csv")
    assert len(native)==280 and len({r["variable"] for r in native})==7
    fitted={r["model"]:r for r in native if (r["partition"],r["variable"],r["horizon"])==("internal","MAP","48")}
    assert round(float(fitted["transformer"]["model_mae"]),2)==11.62
    assert round(float(fitted["gru"]["model_mae"]),2)==11.80
    assert round(float(fitted["transformer"]["persistence_mae"]),2)==12.82
    patients=read("cohort_robustness/patient_balanced_sensitivity.csv")
    r=next(r for r in patients if r["threshold"]=="100")
    assert round(float(r["difference"]),5)==-.00186 and float(r["ci_low"])<0<float(r["ci_high"])
    print("Verified aggregate hashes, 16 adjusted contrasts, 160 stochastic comparisons and 280 native-unit rows.")


if __name__=="__main__":
    main()
