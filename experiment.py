#!/usr/bin/env python3
"""Census: the duality gap that regret_matching prints vs. the gap it can prove.

For every game the unmodified DartLab preview engine (pinned commit below) is
called; its policies are re-certified in exact rational arithmetic
(recertify.py) and the printed interval is compared against an independent
value bracket (exact rational support enumeration for small games, otherwise
an LP bracket whose two float strategies are evaluated exactly).

Usage:
    python3 experiment.py --engine-dir ../DartLab-Genome/engines/six-engine-preview \
                          --out results [--quick]

Needs: Python 3.11+ (tested 3.11.2), numpy, scipy (only for the LP bracket).
The engine itself is stdlib-only and is NOT modified.
"""
import argparse
import itertools
import json
import math
import random
import statistics
import sys
import time
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from recertify import certify  # noqa: E402

ENGINE_PIN = "9bab6d8b9c9c9438a350b01e2e650684dedfdf34"  # DartLab-Genome, tag v0.1.0-preview
regret = None  # set in main()


# --------------------------------------------------------------------------
# exact and certified value brackets
# --------------------------------------------------------------------------
def rref_solve(rows, nvars):
    """Exact Gauss-Jordan on an augmented matrix of Fractions.

    Returns the unique solution list, or None if inconsistent/underdetermined.
    """
    M = [list(r) for r in rows]
    nrows = len(M)
    piv_cols = []
    r = 0
    for c in range(nvars):
        piv = next((i for i in range(r, nrows) if M[i][c] != 0), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        pv = M[r][c]
        M[r] = [x / pv for x in M[r]]
        for i in range(nrows):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[r])]
        piv_cols.append(c)
        r += 1
    for i in range(r, nrows):
        if all(M[i][c] == 0 for c in range(nvars)) and M[i][nvars] != 0:
            return None  # inconsistent
    if len(piv_cols) < nvars:
        return None  # underdetermined: skip this support pair
    x = [Fraction(0)] * nvars
    for i, c in enumerate(piv_cols):
        x[c] = M[i][nvars]
    return x


def exact_game_value(B):
    """Exact value of a small zero-sum game with Fraction entries.

    Support enumeration: for every pair of supports (I, J) solve the
    equilibrium equations exactly; the first feasible solution certifies v.
    Returns a Fraction or None (degenerate/underdetermined -> caller falls
    back to an LP bracket).
    """
    m, n = len(B), len(B[0])
    for k in range(1, min(m, n) + 1):
        for I in itertools.combinations(range(m), k):
            for J in itertools.combinations(range(n), k):
                nvars = 2 * k + 1  # p_I (k), q_J (k), v
                rows = []
                for j in J:
                    row = [Fraction(0)] * (nvars + 1)
                    for a, i in enumerate(I):
                        row[a] = B[i][j]
                    row[2 * k] = Fraction(-1)
                    rows.append(row)
                row = [Fraction(0)] * (nvars + 1)
                for a in range(k):
                    row[a] = Fraction(1)
                row[nvars] = Fraction(1)
                rows.append(row)
                for i in I:
                    row = [Fraction(0)] * (nvars + 1)
                    for b, j in enumerate(J):
                        row[k + b] = B[i][j]
                    row[2 * k] = Fraction(-1)
                    rows.append(row)
                row = [Fraction(0)] * (nvars + 1)
                for b in range(k):
                    row[k + b] = Fraction(1)
                row[nvars] = Fraction(1)
                rows.append(row)
                sol = rref_solve(rows, nvars)
                if sol is None:
                    continue
                p = dict(zip(I, sol[:k]))
                q = dict(zip(J, sol[k:2 * k]))
                v = sol[2 * k]
                if any(x < 0 for x in p.values()) or any(x < 0 for x in q.values()):
                    continue
                ok = (all(sum(q[j] * B[i][j] for j in J) <= v for i in range(m))
                      and all(sum(p[i] * B[i][j] for i in I) >= v for j in range(n)))
                if ok:
                    return v
    return None


def _norm_exact(xs):
    F = [Fraction(x) for x in xs]
    s = sum(F)
    if s <= 0:
        return None
    return [x / s for x in F]


def lp_bracket(B, factor=1, offset=0):
    """LP strategies -> *exact* bracket on the value of A = factor*B + offset.

    The strategies p, q come from floating-point LP on B; they are turned into
    exact probability vectors and evaluated with Fractions against B, so the
    returned [low, high] is a rigorous bracket for the value of B (and hence
    for factor*B + offset, when factor > 0).  Width reflects LP precision.
    """
    import numpy as np
    from scipy.optimize import linprog
    m, n = len(B), len(B[0])
    Bn = np.array([[float(x) for x in row] for row in B], dtype=float)
    scale = float(np.max(np.abs(Bn))) or 1.0
    Bs = Bn / scale
    # row player: max v  s.t.  p^T Bs[:,j] >= v
    c1 = np.zeros(m + 1); c1[-1] = -1.0
    A_ub = np.hstack([-Bs.T, np.ones((n, 1))])
    A_eq = np.zeros((1, m + 1)); A_eq[0, :m] = 1.0
    r1 = linprog(c1, A_ub=A_ub, b_ub=np.zeros(n), A_eq=A_eq, b_eq=[1.0],
                 bounds=[(0, 1)] * m + [(None, None)], method="highs")
    # column player: min w  s.t.  Bs q <= w
    c2 = np.zeros(n + 1); c2[-1] = 1.0
    A_ub2 = np.hstack([Bs, -np.ones((m, 1))])
    A_eq2 = np.zeros((1, n + 1)); A_eq2[0, :n] = 1.0
    r2 = linprog(c2, A_ub=A_ub2, b_ub=np.zeros(m), A_eq=A_eq2, b_eq=[1.0],
                 bounds=[(0, 1)] * n + [(None, None)], method="highs")
    if not (r1.success and r2.success):
        return None
    P = _norm_exact([max(0.0, float(x)) for x in r1.x[:m]])
    Q = _norm_exact([max(0.0, float(x)) for x in r2.x[:n]])
    if P is None or Q is None:
        return None
    Bf = [[Fraction(x) for x in row] for row in B]
    low = min(sum(P[i] * Bf[i][j] for i in range(m)) for j in range(n))
    high = max(sum(Q[j] * Bf[i][j] for j in range(n)) for i in range(m))
    f, o = Fraction(factor), Fraction(offset)
    return low * f + o, high * f + o


# --------------------------------------------------------------------------
# one-game evaluation
# --------------------------------------------------------------------------
def evaluate(A, steps, truth=None, shift=0, factor=1, suite=""):
    """Run the engine, re-certify exactly, and compare with `truth`.

    truth: ('exact', Fraction v) or ('lp', (low, high)) or None.
    shift/factor are only bookkeeping for LP runs (see suites).
    """
    res = regret({"payoffs": A, "steps": steps})
    cert = certify(A, res)
    rec = {
        "suite": suite, "m": len(A), "n": len(A[0]), "steps": steps,
        "shift": shift, "factor": factor,
        "rep_lower": res["lower_value"], "rep_upper": res["upper_value"],
        "rep_gap": res["duality_gap"],
        "cert_gap": float(cert["gap"]),
        "understated": bool(cert["gap"] > Fraction(res["duality_gap"])),
        "gap_zero": res["duality_gap"] == 0.0,
        "false_zero": bool(cert["false_zero"]),
    }
    # policy normalisation drift (exactly measured as Fraction, reported as float)
    rec["norm_dev_p"] = float(cert["sum_p"] - 1)
    rec["norm_dev_q"] = float(cert["sum_q"] - 1)
    if truth is not None:
        kind, tv = truth
        low, high = tv if kind == "lp" else (tv, tv)
        rep_lo, rep_hi = Fraction(res["lower_value"]), Fraction(res["upper_value"])
        rec["invalid"] = bool(rep_hi < low or rep_lo > high)
        rec["confirmed"] = bool(rep_lo <= low and rep_hi >= high)
        if rec["invalid"]:
            rec["violation_floor"] = float(max(low - rep_hi, rep_lo - high))
        if kind == "exact":
            rec["v"] = float(tv)
        else:
            rec["v_low"] = float(low); rec["v_high"] = float(high)
            rec["v_width"] = float(high - low)
        # certified bracket must overlap any true bracket (implementation self-check)
        assert not (cert["upper"] < low or cert["lower"] > high), "certified bracket contradicted truth bracket"
    return rec, res, cert


# --------------------------------------------------------------------------
# suites
# --------------------------------------------------------------------------
def suite_exact_small(rng, quick):
    dims = [(2, 2), (2, 3), (3, 2), (3, 3), (2, 4), (4, 2)]
    offsets = [0, 10 ** 6, 990000000]
    steps_list = [100, 1000, 10000]
    games = 2 if quick else 5
    rows, examples = [], []
    stats = {"fallbacks_lp": 0, "degenerate_va": 0}
    for (m, n) in dims:
        for _ in range(games):
            B = [[rng.randint(-2, 2) for _ in range(n)] for _ in range(m)]
            vB = exact_game_value(B)
            if vB is None:
                stats["fallbacks_lp"] += 1
                continue
            for c in offsets:
                A = [[int(b) + c for b in row] for row in B]
                v = Fraction(c) + vB
                for t in steps_list:
                    rec, res, cert = evaluate(A, t, ("exact", v), shift=c, suite="exact_small")
                    rows.append(rec)
                    if rec.get("invalid") or rec.get("false_zero"):
                        examples.append({"payoffs": A, "steps": t, "reported_lower": rec["rep_lower"],
                                         "reported_upper": rec["rep_upper"], "reported_gap": rec["rep_gap"],
                                         "exact_value": str(v), "certified_lower": str(cert["lower"]),
                                         "certified_upper": str(cert["upper"]), "exact_gap": str(cert["gap"]),
                                         "violation_floor": rec.get("violation_floor")})
    stats["examples"] = examples[:12]
    return rows, stats


def suite_random(rng, quick):
    rows = []
    offsets = [0, 10 ** 3, 10 ** 6, 10 ** 8, 990000000]
    for c in offsets:
        for _ in range(20 if quick else 120):
            m = rng.randint(2, 16) if c == 0 else rng.randint(2, 8)
            n = rng.randint(2, 16) if c == 0 else rng.randint(2, 8)
            B = [[rng.randint(-10, 10) for _ in range(n)] for _ in range(m)]
            br = lp_bracket(B, factor=1, offset=c)
            if br is None:
                continue
            A = [[b + c for b in row] for row in B] if c else B
            t = rng.choice([100, 1000, 10000])
            rec, _, _ = evaluate(A, t, ("lp", br), shift=c, suite="offset" if c else "uniform_random")
            rec["offset"] = c
            rows.append(rec)
    return rows, {}


def suite_mixed(rng, quick):
    rows = []
    for _ in range(60 if quick else 300):
        m, n = rng.randint(2, 6), rng.randint(2, 6)
        A = []
        for _i in range(m):
            row = []
            for _j in range(n):
                b = rng.randint(-9, 9)
                k = rng.choice([-6, -3, 0, 0, 3, 6, 8])
                row.append(b * (10 ** k) if k >= 0 else b / (10 ** (-k)))
            A.append(row)
        br = lp_bracket(A)
        if br is None:
            continue
        t = rng.choice([100, 1000, 10000])
        rec, _, _ = evaluate(A, t, ("lp", br), suite="mixed_magnitude")
        rows.append(rec)
    return rows, {}


def suite_scale(rng, quick):
    rows = []
    for s in [100, 100000, 100000000]:
        for _ in range(40 if quick else 100):
            m, n = rng.randint(2, 8), rng.randint(2, 8)
            B = [[rng.randint(-9, 9) for _ in range(n)] for _ in range(m)]
            br = lp_bracket(B, factor=s, offset=0)
            if br is None:
                continue
            A = [[b * s for b in row] for row in B]
            assert all(abs(x) <= 1e9 for row in A for x in row)
            t = rng.choice([100, 1000, 10000])
            rec, _, _ = evaluate(A, t, ("lp", br), factor=s, suite="scale")
            rows.append(rec)
    return rows, {}


def suite_stopping(rng, quick, eps_list=(0.1, 0.05, 0.01, 0.005)):
    cps = [25, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
    out = {"games": 0, "by_eps": {}}
    details = []
    for g in range(12 if quick else 60):
        m, n = rng.randint(4, 12), rng.randint(4, 12)
        c = rng.choice([0, 0, 10 ** 6, 990000000])
        B = [[rng.randint(-10, 10) for _ in range(n)] for _ in range(m)]
        br = lp_bracket(B, factor=1, offset=c)
        if br is None:
            continue
        A = [[b + c for b in row] for row in B]
        out["games"] += 1
        trace = {}
        for t in cps:
            res = regret({"payoffs": A, "steps": t})
            cert = certify(A, res)
            rep_lo, rep_hi = Fraction(res["lower_value"]), Fraction(res["upper_value"])
            trace[t] = {"g_rep": res["duality_gap"], "g_cert": cert["gap"],
                        "invalid": bool(rep_hi < br[0] or rep_lo > br[1])}
        for eps in eps_list:
            e = Fraction(eps)
            t_rep = next((t for t in cps if trace[t]["g_rep"] <= eps), None)
            t_cert = next((t for t in cps if trace[t]["g_cert"] <= e), None)
            if t_rep is None:
                cls = "no_reported_stop"
            elif t_cert is None:
                cls = "premature_never_certified"
            elif t_rep < t_cert:
                cls = "premature"
            elif t_rep == t_cert:
                cls = "aligned"
            else:
                cls = "conservative"
            d = out["by_eps"].setdefault(str(eps), {"reported_stop": 0, "premature": 0, "premature_never_certified": 0,
                                                    "aligned": 0, "conservative": 0, "no_reported_stop": 0,
                                                    "reported_stop_invalid": 0, "ratios": []})
            d[cls] += 1
            if t_rep is not None:
                d["reported_stop"] += 1
                if trace[t_rep]["invalid"]:
                    d["reported_stop_invalid"] += 1
                if t_cert is not None and t_cert > t_rep:
                    d["ratios"].append(t_cert / t_rep)
        details.append({"payoffs": A if m * n <= 64 else None, "steps": cps,
                        "g_rep": [trace[t]["g_rep"] for t in cps],
                        "g_cert": [float(trace[t]["g_cert"]) for t in cps],
                        "invalid": [trace[t]["invalid"] for t in cps]})
    for d in out["by_eps"].values():
        rs = d.pop("ratios")
        d["ratio_median"] = statistics.median(rs) if rs else None
        d["ratio_max"] = max(rs) if rs else None
    out["trace_examples"] = details[:3]
    return out


# --------------------------------------------------------------------------
# summaries
# --------------------------------------------------------------------------
def q(vals, p):
    vals = sorted(vals)
    if not vals:
        return None
    k = (len(vals) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def summarize(rows):
    s = {"games": len(rows)}
    if not rows:
        return s
    rep_inv = [r for r in rows if r.get("invalid")]
    s["reported_invalid_proven"] = len(rep_inv)
    s["reported_invalid_rate"] = round(len(rep_inv) / len(rows), 4)
    s["violation_floor_max"] = max([r.get("violation_floor", 0.0) for r in rows], default=0.0)
    s["reported_confirmed_contains_truth_bracket"] = sum(1 for r in rows if r.get("confirmed"))
    s["ambiguous_overlap_only"] = len(rows) - len(rep_inv) - s["reported_confirmed_contains_truth_bracket"]
    s["reported_gap_zero"] = sum(1 for r in rows if r["gap_zero"])
    s["false_zero_gap"] = sum(1 for r in rows if r["false_zero"])
    s["gap_understated"] = sum(1 for r in rows if r["understated"])
    s["gap_understated_rate"] = round(s["gap_understated"] / len(rows), 4)
    ratios = [r["cert_gap"] / r["rep_gap"] for r in rows if r["rep_gap"] > 0]
    s["gap_ratio_median"] = round(q(ratios, 0.5), 4) if ratios else None
    s["gap_ratio_p95"] = round(q(ratios, 0.95), 4) if ratios else None
    s["gap_ratio_max"] = round(max(ratios), 4) if ratios else None
    s["gap_understated_max_abs"] = max([r["cert_gap"] - r["rep_gap"] for r in rows if r["understated"]], default=0.0)
    s["median_reported_gap"] = statistics.median([r["rep_gap"] for r in rows])
    s["median_certified_gap"] = statistics.median([r["cert_gap"] for r in rows])
    s["max_abs_norm_dev_p"] = max(abs(r["norm_dev_p"]) for r in rows)
    s["max_abs_norm_dev_q"] = max(abs(r["norm_dev_q"]) for r in rows)
    if any("v_width" in r for r in rows):
        ws = [r["v_width"] for r in rows if "v_width" in r]
        s["truth_bracket_width_median"] = q(ws, 0.5)
        s["truth_bracket_width_max"] = max(ws)
        s["truth_bracket_vs_gap_median_ratio"] = q([r["v_width"] / r["cert_gap"] for r in rows if r.get("cert_gap", 0) > 0 and "v_width" in r], 0.5)
    return s


def main():
    global regret
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-dir", default=str(HERE.parent / "DartLab-Genome" / "engines" / "six-engine-preview"))
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    sys.path.insert(0, args.engine_dir)
    import regret_matching
    regret = regret_matching.regret
    import numpy, scipy, platform
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    t0 = time.time()
    rows = {}
    extra = {}

    r, st = suite_exact_small(rng, args.quick); rows["exact_small"] = r; extra["exact_small"] = st
    print("exact_small", len(r), round(time.time() - t0, 1), flush=True)
    r, _ = suite_random(rng, args.quick)
    rows["uniform_random"] = [x for x in r if x["suite"] == "uniform_random"]
    rows["offset"] = [x for x in r if x["suite"] == "offset"]
    print("random+offset", len(r), round(time.time() - t0, 1), flush=True)
    r, _ = suite_mixed(rng, args.quick); rows["mixed_magnitude"] = r
    print("mixed", len(r), round(time.time() - t0, 1), flush=True)
    r, _ = suite_scale(rng, args.quick); rows["scale"] = r
    print("scale", len(r), round(time.time() - t0, 1), flush=True)
    stop = suite_stopping(rng, args.quick)
    print("stopping", stop["games"], round(time.time() - t0, 1), flush=True)

    summary = {k: summarize(v) for k, v in rows.items()}
    summary["exact_small"]["exact_value_fallbacks"] = extra["exact_small"]["fallbacks_lp"]
    meta = {
        "engine_commit": ENGINE_PIN,
        "engine_tag": "v0.1.0-preview",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": numpy.__version__, "scipy": scipy.__version__,
        "seed": args.seed, "quick": args.quick,
        "elapsed_seconds": round(time.time() - t0, 1),
        "definitions": {
            "reported_gap": "engine result['duality_gap'] = max(0, upper_value - lower_value), binary64",
            "certified_gap": "exact rational upper-lower of the returned policies after exact renormalisation",
            "invalid": "printed [lower_value, upper_value] disjoint from the independent value bracket",
            "understated": "certified_gap > Fraction(reported_gap)",
            "false_zero": "reported_gap == 0.0 while certified_gap > 0",
        },
    }
    (outdir / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary, "stopping": stop,
                                                     "examples_exact_small": extra["exact_small"]["examples"]},
                                                    indent=1, default=str))
    (outdir / "games.json").write_text(json.dumps({"meta": meta, "rows": [x for v in rows.values() for x in v]}, default=str))
    print(json.dumps(summary, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items()} for k, v in stop["by_eps"].items()}, indent=1))
    print("total seconds", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
