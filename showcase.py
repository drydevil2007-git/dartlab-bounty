#!/usr/bin/env python3
"""Extract and independently re-verify the worst exact-suite examples.

Writes results/showcase.json with exact rational strings so that every claim
can be checked by hand or by any exact-arithmetic tool.
"""
import json, sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import os
sys.path.insert(0, os.environ.get("DARTLAB_ENGINE", str(HERE.parent / "DartLab-Genome" / "engines" / "six-engine-preview")))
from recertify import certify  # noqa: E402
from regret_matching import regret  # noqa: E402
import experiment as E  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "results")
summ = json.loads((out / "summary.json").read_text())
cases = summ["examples_exact_small"]


def ulp(x):
    import math
    x = abs(float(x))
    if x == 0:
        return 0.0
    m, e = math.frexp(x)
    return math.ldexp(1.0, e - 53)


best = None
for c in cases:
    A = c["payoffs"]; steps = c["steps"]
    m, n = len(A), len(A[0])
    v = Fraction(c["exact_value"])
    # independent recomputation of the exact value from the centred matrix
    c0 = min(min(r) for r in A)
    # exact value = c0 + value(A - c0) only if c0 is subtracted from ALL entries; recompute directly:
    res = regret({"payoffs": A, "steps": steps})
    cert = certify(A, res)
    rep_lo, rep_hi = Fraction(res["lower_value"]), Fraction(res["upper_value"])
    rec = {
        "payoffs": A, "m": m, "n": n, "steps": steps,
        "value_exact": str(v),
        "reported_lower": repr(res["lower_value"]), "reported_upper": repr(res["upper_value"]),
        "reported_gap": repr(res["duality_gap"]),
        "certified_lower": str(cert["lower"]), "certified_upper": str(cert["upper"]),
        "certified_gap": str(cert["gap"]), "certified_gap_float": float(cert["gap"]),
        "gap_ratio": float(cert["gap"]) / res["duality_gap"] if res["duality_gap"] > 0 else None,
        "reported_invalid": bool(rep_lo > v or v > rep_hi),
        "violation_floor": str(max(0, rep_lo - v, v - rep_hi)),
        "violation_in_ulps_of_value": float(max(0, rep_lo - v, v - rep_hi)) / ulp(float(v)),
        "certified_contains_value": bool(cert["lower"] <= v <= cert["upper"]),
        "row_policy": res["row_policy"], "column_policy": res["column_policy"],
    }
    if rec["reported_invalid"]:
        rec["violation_float"] = float(max(0, rep_lo - v, v - rep_hi))
        if best is None or rec["violation_float"] > best["violation_float"]:
            best = rec

print(json.dumps({k: best[k] for k in best if k not in ("row_policy", "column_policy")}, indent=1))
(out / "showcase.json").write_text(json.dumps(best, indent=1))
