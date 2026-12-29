#!/usr/bin/env python3
"""Repair ladder on the exact-value suite (seed identical to experiment.py).

Regenerates suite `exact_small` (it is the first consumer of the RNG stream)
and compares three ways of obtaining the duality bracket from the SAME engine
run:
  (0) engine as shipped: printed lower_value / upper_value / duality_gap
  (1) caller-side float repair: p,q renormalised to sum 1 in binary64, bounds
      recomputed with math.fsum, everything else unchanged
  (2) exact rational re-certification (recertify.py)
For every variant the bracket is tested against the exact rational game value
(unfeigned, no tolerance).  Also attributes the printed-bound error to
(a) policy normalisation drift and (b) fsum rounding of the dot products.
"""
import json, math, random, sys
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
rng = random.Random(20261229)
dims = [(2, 2), (2, 3), (3, 2), (3, 3), (2, 4), (4, 2)]
offsets = [0, 10 ** 6, 990000000]
steps_list = [100, 1000, 10000]
res_rows = []
for (m, n) in dims:
    for _ in range(5):
        B = [[rng.randint(-2, 2) for _ in range(n)] for _ in range(m)]
        vB = E.exact_game_value(B)
        if vB is None:
            continue
        for c in offsets:
            A = [[int(b) + c for b in row] for row in B]
            v = Fraction(c) + vB
            for t in steps_list:
                r = regret({"payoffs": A, "steps": t})
                p, q = r["row_policy"], r["column_policy"]
                cert = certify(A, r)
                L0, U0 = Fraction(r["lower_value"]), Fraction(r["upper_value"])
                inv0 = (L0 > v) or (v > U0)
                # (1) float renormalisation + fsum
                sp = math.fsum(p); sq = math.fsum(q)
                pn = [x / sp for x in p]; qn = [x / sq for x in q]
                cols = list(zip(*A))
                L1 = min(math.fsum(a * b for a, b in zip(col, pn)) for col in cols)
                U1 = max(math.fsum(a * b for a, b in zip(row, qn)) for row in A)
                inv1 = (Fraction(L1) > v) or (v > Fraction(U1))
                inv2 = (cert["lower"] > v) or (v > cert["upper"])
                # attribution of the printed bound error vs the exact normalised bound
                P = [Fraction(x) for x in p]; Q = [Fraction(x) for x in q]
                spE, sqE = cert["sum_p"], cert["sum_q"]
                dots = [math.fsum(a * b for a, b in zip(col, p)) for col in cols]
                j = min(range(len(cols)), key=lambda k: dots[k])
                unnorm_L = sum(P[i] * Fraction(A[i][j]) for i in range(m))
                norm_L = unnorm_L / spE
                rowsq = [math.fsum(a * b for a, b in zip(row, q)) for row in A]
                i = max(range(m), key=lambda k: rowsq[k])
                unnorm_U = sum(Q[k] * Fraction(A[i][k]) for k in range(n))
                norm_U = unnorm_U / sqE
                rec = {"offset": c, "steps": t, "m": m, "n": n,
                       "inv_shipped": inv0, "inv_float_renorm": inv1, "inv_exact_cert": inv2,
                       "v": str(v), "sum_p_minus_1": float(spE - 1), "sum_q_minus_1": float(sqE - 1),
                       "lower": {"printed_minus_exact": float(L0 - norm_L),
                                 "rounding": float(L0 - unnorm_L),
                                 "norm_shift": float(unnorm_L - norm_L)},
                       "upper": {"printed_minus_exact": float(U0 - norm_U),
                                 "rounding": float(U0 - unnorm_U),
                                 "norm_shift": float(unnorm_U - norm_U)}}
                if inv0:
                    # which side is violated and which error component dominates there
                    side = "lower" if L0 > v else "upper"
                    d = rec[side]
                    rec["violated_side"] = side
                    rec["violation_floor"] = float(max(L0 - v, v - U0))
                    rec["dominant"] = "norm_shift" if abs(d["norm_shift"]) > abs(d["rounding"]) else "rounding"
                res_rows.append(rec)
allrows = res_rows
N = 234
inv = [r for r in allrows if r["inv_shipped"]]
print("suite:", len(allrows), "shipped invalid:", len(inv),
      "float-renorm invalid:", sum(r["inv_float_renorm"] for r in allrows),
      "exact-cert invalid:", sum(r["inv_exact_cert"] for r in allrows))
print("dominant component on violated side:", {k: sum(1 for r in inv if r["dominant"] == k) for k in ("norm_shift", "rounding")})
print("violated side:", {k: sum(1 for r in inv if r["violated_side"] == k) for k in ("lower", "upper")})
print("max |sum_p-1|:", max(abs(r["sum_p_minus_1"]) for r in allrows), "max |sum_q-1|:", max(abs(r["sum_q_minus_1"]) for r in allrows))
for r in inv:
    print(r["offset"], r["steps"], r["m"], r["n"], r["violated_side"], r["dominant"], "floor", r["violation_floor"], r["v"])
(out / "repair_ladder.json").write_text(json.dumps({"n_suite": len(allrows), "records": allrows}, indent=1))
