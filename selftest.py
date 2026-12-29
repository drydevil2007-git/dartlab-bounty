#!/usr/bin/env python3
"""Fast deterministic checks (stdlib only, no LP).  Run: python3 selftest.py"""
import json
import os
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.environ.get("DARTLAB_ENGINE", str(HERE.parent / "DartLab-Genome" / "engines" / "six-engine-preview")))
from recertify import certify, certify_bounds, solve_and_certify  # noqa: E402
from regret_matching import regret  # noqa: E402

# 1) non-normalised policies are renormalised before evaluation
lo, hi, sp, sq = certify_bounds([[1, -1], [-1, 1]], [0.3, 0.3], [0.1, 0.4])
assert abs(float(sp) - 0.6) < 1e-15 and lo == 0 <= hi and hi == Fraction(3, 5), (lo, hi)
assert abs(float(sq) - 0.5) < 1e-15

# 2) showcase stored in results/showcase.json: the printed lower bound is above
#    the exact value, the certified bracket is not.
ex = json.loads((HERE / "results" / "showcase.json").read_text())
A, steps, v = ex["payoffs"], ex["steps"], Fraction(ex["value_exact"])
res = regret({"payoffs": A, "steps": steps})
cert = certify(A, res)
assert Fraction(res["lower_value"]) > v, "expected the printed lower bound to exceed v"
assert cert["lower"] <= v <= cert["upper"]
assert float(cert["gap"]) / res["duality_gap"] > 3.4

# 3) tolerance handling of solve_and_certify
_, c1, ok1 = solve_and_certify([[3, 0], [0, 1]], 1000, 0.5)
_, c2, ok2 = solve_and_certify([[3, 0], [0, 1]], 1000, 1e-6)
assert ok1 is True and ok2 is False and c1["gap"] == c2["gap"]

# 4) degenerate policies are rejected
try:
    certify_bounds([[1, 2]], [0.0], [0.5, 0.5])
    raise AssertionError("expected ValueError")
except ValueError:
    pass

print("selftest ok")
