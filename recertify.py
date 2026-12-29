"""recertify.py -- exact rational re-certification of regret_matching output.

Stdlib only (fractions).  The module does not modify or replace the DartLab
engine; it takes the row/column policies the engine *already returned* and
evaluates the two duality bounds in exact rational arithmetic.

Theorem used (weak duality, elementary):
    For any probability vector p over rows and q over columns,
        min_j (A^T p)_j  <=  v(A)  <=  max_i (A q)_i
    where v(A) is the value of the zero-sum game A.
    Proof: let q* be optimal for the column player.  For every j,
    (A^T p)_j <= p^T A q* <= v(A); taking the min over j gives the left
    inequality.  The right inequality is symmetric using an optimal p*.
    The engine's returned policies are float *approximations* of probability
    vectors (their entries need not sum to 1 exactly), so they are first
    renormalised in exact arithmetic (p_i / sum(P), q_j / sum(Q)); the theorem
    then applies verbatim.

Consequence: the pair (lower_exact, upper_exact) brackets v(A) for *every*
input the engine accepts, independent of payoff offset, scale or conditioning.
The engine's own printed duality_gap is a float evaluation of the same idea
and is not covered by that guarantee.
"""
from fractions import Fraction

__all__ = ["certify_bounds", "certify", "solve_and_certify"]


def _frac(x):
    """Exact Fraction for a finite int/float (no rounding, no float division)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise TypeError("non-numeric entry: %r" % (type(x),))
    if isinstance(x, float):
        if x != x or x in (float("inf"), float("-inf")):
            raise ValueError("non-finite entry")
        return Fraction(x)  # exact binary value
    return Fraction(x)


def _matrix(payoffs):
    rows = [_frac(x) for row in payoffs for x in row]
    m, n = len(payoffs), len(payoffs[0])
    return [rows[i * n:(i + 1) * n] for i in range(m)], m, n


def certify_bounds(payoffs, row_policy, column_policy):
    """Return exact (lower, upper, sum_p, sum_q) as Fractions.

    lower = min_j sum_i P_i A_ij / sum(P)   (P = exact values of row_policy)
    upper = max_i sum_j Q_j A_ij / sum(Q)   (Q = exact values of column_policy)
    """
    A, m, n = _matrix(payoffs)
    if len(row_policy) != m or len(column_policy) != n:
        raise ValueError("policy shape does not match payoffs")
    P = [_frac(x) for x in row_policy]
    Q = [_frac(x) for x in column_policy]
    sp, sq = sum(P), sum(Q)
    if sp <= 0 or sq <= 0:
        raise ValueError("policies must carry positive mass")
    lower = min(sum(P[i] * A[i][j] for i in range(m)) for j in range(n)) / sp
    upper = max(sum(Q[j] * A[i][j] for j in range(n)) for i in range(m)) / sq
    return lower, upper, sp, sq


def certify(payoffs, result):
    """Certify an engine result dict; returns a JSON-friendly dict + Fractions."""
    lower, upper, sp, sq = certify_bounds(
        payoffs, result["row_policy"], result["column_policy"])
    gap = upper - lower
    rep_gap = result["duality_gap"]
    return {
        "lower": lower, "upper": upper, "gap": gap,
        "sum_p": sp, "sum_q": sq,
        "reported_lower": result["lower_value"],
        "reported_upper": result["upper_value"],
        "reported_gap": rep_gap,
        "gap_understated": gap > Fraction(rep_gap),   # exact gap larger than printed gap
        "false_zero": (rep_gap == 0.0 and gap > 0),
        "gap_ratio": (float(gap) / rep_gap) if rep_gap > 0 else None,
        "reported_overlaps_exact": not (Fraction(result["upper_value"]) < lower
                                        or Fraction(result["lower_value"]) > upper),
    }


def solve_and_certify(payoffs, steps, tolerance=None, regret=None):
    """Convenience wrapper: run the unmodified engine, then re-certify.

    Returns (engine_result, certificate, ok).  ok is True iff the exact
    certified gap is <= tolerance (exact comparison; tolerance may be float,
    int, str or Fraction).  If tolerance is None, ok is always True.
    """
    if regret is None:
        from regret_matching import regret  # tested DartLab preview engine
    res = regret({"payoffs": payoffs, "steps": int(steps)})
    cert = certify(payoffs, res)
    ok = True if tolerance is None else cert["gap"] <= _frac(tolerance) if not isinstance(tolerance, str) else cert["gap"] <= Fraction(tolerance)
    return res, cert, ok
