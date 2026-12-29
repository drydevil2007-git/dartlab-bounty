# Re-certifying the `regret_matching` duality gap in exact arithmetic

**Bounty target.** DartLab Genome preview, engine `regret_matching` (`engines/six-engine-preview/regret_matching.py`),
pinned at `main` = commit `9bab6d8b9c9c9438a350b01e2e650684dedfdf34` (2026-12-20, verified against the remote on 2026-12-29; the
`v0.1.0-preview` tag points to the earlier release commit `31a25e2`, and `regret_matching.py` is byte-identical at both
- blob `c64f94d43e4c1c1c24992cc468cd0d7a4b937578`).
Both preview bounties ask for a *reproducible* investigation of the six engines; this repository is a submission to
that call. The engine source is **not** copied here and was **not** modified.

## One-paragraph summary

`regret_matching` returns, together with the average policies `p` and `q`, a printed duality bracket
`[lower_value, upper_value]` and `duality_gap = max(0, upper_value - lower_value)`.
That printed bracket is a floating-point *evaluation* of weak duality, not a guarantee: over 1,434 legal games it
excludes the game value in 13 cases (0.9%), and the printed gap is strictly smaller than the gap the *same returned
policies* actually prove in 710 games (49.5%), by up to 3.4x. The failures concentrate where payoffs are large
(offsets 1e6-1e9). The returned policies themselves are fine: re-evaluating them in exact rational arithmetic
(`fractions.Fraction`) always produces a valid bracket - 0 failures in all 1,434 games, and this is a theorem, not an
observation. `recertify.py` implements that re-certification (stdlib only, about 90 lines with docstrings) at 0.3-1.9% of the
engine's runtime; `showcase.json` is a 3x3 game where the printed lower bound is 991 ulps *above* the exact game value, while
the certified bracket contains it.

## The defect, minimally

```python
from regret_matching import regret
from recertify import certify
A = [[989999999, 990000002, 989999998],
     [990000002, 989999999, 989999998],
     [990000002, 989999999, 989999998]]
res = regret({"payoffs": A, "steps": 10000})
# exact game value is 989999998  (row 1 guarantees it, column 3 caps it at it)
res["lower_value"]   # 989999998.0001181    <-- above the value
res["duality_gap"]   # 4.851818084716797e-05
cert = certify(A, res)
float(cert["gap"])   # 0.00016666666666666666 = 1/6000  (3.435x larger)
cert["lower"] <= 989999998 <= cert["upper"]   # True (exact Fractions)
```

Mechanism (measured, `results/repair_ladder.json`): the engine forms `p = rows / steps` from accumulated per-step
policies and never renormalises it, so `sum(p)` can differ from 1 by up to 1.2e-13; multiplied by a payoff near 1e9
that is a 1.2e-4 shift of the bound. On the 12 invalid games of the exact suite the dominant error component on the
violated side was this normalisation drift in 7 cases and `fsum` rounding of the products in 5. Violations by offset:
3 at offset 0 (all <= 9.1e-15, i.e. last-bit dust), 5 at 1e6 (max 1.2e-7), 4 at 9.9e8 (max 1.18e-4).

## Method

* **Engine call.** `regret({"payoffs": A, "steps": t})` exactly as shipped. Seeds: one `random.Random(20261229)`
  stream, suite order fixed (see `experiment.py`).
* **Printed certificate.** `L_rep = lower_value`, `U_rep = upper_value`, `G_rep = duality_gap` (binary64).
* **Certified bracket.** `recertify.certify(A, res)` turns every float of `p`, `q` into its exact `Fraction`
  (`Fraction(float)` is exact), renormalises `P/sum(P)`, `Q/sum(Q)` in exact arithmetic and evaluates
  `L* = min_j (P^T A)_j / sum(P)`, `U* = max_i (A Q)_i / sum(Q)`.
  *Validity:* for any probability vectors `p,q`, `min_j (A^T p)_j <= v(A) <= max_i (A q)_i` (weak duality,
  elementary proof in `recertify.py`). Hence `G* = U* - L*` is a true upper bound on the distance from `v(A)`
  to either endpoint — independent of offset, scale or conditioning. `certify()` also checks that the certified
  bracket overlaps the independent truth bracket in every game (assertion never fired).
* **Truth bracket.**
  - `exact_small`: exact rational game value by support enumeration (`exact_game_value`), exact `Fraction`
    comparisons, **no tolerance**. 4 of 30 sampled matrices were degenerate (no unique basic equilibrium) and skipped.
  - the other four suites: `lp_bracket` solves both players' LP with scipy HiGHS, then evaluates the resulting
    float strategies **exactly** with Fractions, giving a rigorous bracket `[low, high]` (median width 1e-15..6e-6
    depending on suite, see `summary.json`). `invalid` means `[L_rep, U_rep]` is **disjoint** from `[low, high]`
    (a proof of invalidity); `confirmed` means it contains the whole truth bracket; `ambiguous` = overlap only.
* **Suites** (`--seed 20261229`):

| suite | games | construction | steps | truth |
|---|---|---|---|---|
| `exact_small` | 234 | dims 2x2..4x2, entries `c + B`, `B` in {-2..2}, `c` in {0, 1e6, 9.9e8} | 100 / 1000 / 10000 | exact value |
| `uniform_random` | 120 | dims 2..16, integer entries in [-10, 10], offset 0 | 100 / 1000 / 10000 | LP bracket |
| `offset` | 480 | dims 2..8, `c + B`, `B` int in [-10, 10], `c` in {1e3, 1e6, 1e8, 9.9e8} | 100 / 1000 / 10000 | LP bracket (LP run on centred `B`, shifted exactly) |
| `mixed_magnitude` | 300 | dims 2..6, entries `b * 10^k`, `k` in {-6,-3,0,3,6,8} | 100 / 1000 / 10000 | LP bracket |
| `scale` | 300 | dims 2..8, `s * B`, `s` in {1e2, 1e5, 1e8} | 100 / 1000 / 10000 | LP bracket (LP on `B`, scaled exactly) |

* **Stopping-signal suite** (`stopping` in `summary.json`): 60 games (dims 4..12, offsets 0 / 1e6 / 9.9e8),
  checkpoints 25..10000, asking whether a caller that stops as soon as `G_rep <= eps` stops before the exact gap
  `G*` is below `eps`.

## Results

### 1. Census (`results/summary.json`, `results/games.json`)

| suite | games | printed bracket invalid (proven) | ambiguous | certified invalid | `G* > G_rep` | max `G* - G_rep` | max `G* / G_rep` | median `G_rep` |
|---|---|---|---|---|---|---|---|---|
| `exact_small` | 234 | **12** (5.1%) | 0 | **0** | 122 (52.1%) | 1.18e-4 | **3.435** | 2.60e-3 |
| `uniform_random` | 120 | 0 | 0 | 0 | 57 (47.5%) | 4.8e-15 | 1.000 | 0.235 |
| `offset` | 480 | **1** (0.2%) | 0 | 0 | 244 (50.8%) | 2.58e-6 | 1.0002 | 0.138 |
| `mixed_magnitude` | 300 | 0 | 16 | 0 | 153 (51.0%) | 1.58e-7 | 1.000 | 2.0e5 |
| `scale` | 300 | 0 | 0 | 0 | 134 (44.7%) | 3.75e-5 | 1.000 | 1.2e4 |
| **all** | **1434** | **13** (0.9%) | 16 | **0** | **710** (49.5%) | | | |

* Reported `duality_gap == 0.0` occurred **0** times, so the "false zero certificate" could not be reproduced in
  this sample; every understatement here is a small absolute amount (up to 1.18e-4), but it can be a *large relative*
  one when the true gap is tiny (3.435x in `showcase.json`).
* `mixed_magnitude` has 16 ambiguous games because the LP bracket itself is wide there (max width 21.0 on payoffs up
  to 9e8) - we do not claim invalidity for those.
* Printed gap was *overstated* (conservative) in the remaining games; exact equality of `G*` and `G_rep` is rare.

### 2. Repair ladder on the exact suite (234 games, `results/repair_ladder.json`)

| bracket source (same engine run) | invalid brackets | remark |
|---|---|---|
| engine as shipped | **12 / 234** | cannot be trusted as a certificate |
| caller renormalises `p,q` in float and recomputes bounds with `fsum` (2 lines) | 5 / 234 | removes the normalisation-drift part only |
| `recertify.certify()` (exact Fractions) | **0 / 234** | valid by weak duality, for every input |

### 3. Does the printed stopping signal fire too early? (`summary.json -> stopping`)

60 games, 4 thresholds: `eps = 0.1` -> 40 games had a first reported stop (all identical to the exact-gap stop),
`eps = 0.05` -> 7 (aligned), `eps = 0.01` -> 0, `eps = 0.005` -> 0. **No premature stop and no invalid bracket at a
reported stop was observed.** So the understatement is real but small enough that, in this sample, stopping on the
printed gap never crossed a threshold one checkpoint early. We report this as a negative result: the defect matters
for the *validity of the printed bound* and for gap values close to the noise floor, not for coarse stopping rules.
At `eps = 0.01` the printed gap never got below the threshold within 10,000 steps in any of the 60 games, even though
`exact_small` contains certified gaps of 2.6e-3 (median) - iteration count, not certificate precision, is the binding
constraint there.

### 4. Cost (`results/overhead.json`, median of 15 runs, Linux container, CPython 3.11.2)

| engine call | engine | `certify()` | overhead |
|---|---|---|---|
| 4x4, steps 1000 | 5.9 ms | 0.11 ms | 1.9% |
| 8x8, steps 10000 | 129 ms | 0.39 ms | 0.3% |
| 16x16, steps 10000 | 340 ms | 1.23 ms | 0.36% |

## Use it

```python
from recertify import solve_and_certify
res, cert, ok = solve_and_certify(payoffs, steps=10000, tolerance=0.01)  # ok = exact gap <= tolerance
```

`cert["gap"]` is a `Fraction`; compare it, not `res["duality_gap"]`, whenever the gap is being used as a certificate.
If a float is wanted, `float(cert["gap"])` is a faithful upper bound up to one rounding of the output.

Optional upstream hardening (not applied here, engine untouched): renormalise `p` and `q` before the final `lower`/
`upper` computation (`p = [x / fsum(p) for x in p]`), and document that the printed interval is a float estimate,
not a certificate.

## What is / is not claimed

* Claimed: (a) a caller-side, engine-agnostic, provably sound re-certification (`recertify.py`); (b) a measured census
  of when the printed bracket and gap disagree with it (13 invalid brackets in 1,434 games, worst 3.4x gap
  understatement, worst absolute bound violation 1.18e-4 in the exact suite); (c) an attribution of the invalid
  cases to policy-normalisation drift (7) and dot-product rounding (5); (d) a repair ladder showing that float
  renormalisation alone leaves 5/12 invalid; (e) a negative result for stopping-rule risk and 0 observed false zeros.
* Relation to prior discussion: payoff-offset translation has been raised before in the bounty discussion; this
  repository does not claim to be the first to notice float trouble in offset games. Its contribution is the exact
  re-certification of the *same returned policies* (a guarantee, not a patch), the exact-value census, and the
  repair-ladder measurement.
* Not claimed: no bug in the minimax iterations themselves; no test on Windows; no test of Python 3.12/3.13
  (local interpreter is 3.11.2 while the preview targets 3.12/3.13, so cross-version digits may differ); the LP truth
  bracket on `mixed_magnitude` is imprecise for 16 games; `exact_small` skips 4 degenerate matrices.

## Reproduce

```bash
git clone https://github.com/ivxxbeats/DartLab-Genome
git -C DartLab-Genome checkout 9bab6d8b9c9c9438a350b01e2e650684dedfdf34   # main on 2026-12-29
git clone https://github.com/drydevil2007-git/dartlab-bounty
cd dartlab-bounty
python3 selftest.py                                     # ~0.1 s, stdlib only, expects "selftest ok"
DARTLAB_ENGINE=../DartLab-Genome/engines/six-engine-preview \
  python3 experiment.py --engine-dir ../DartLab-Genome/engines/six-engine-preview --out results --seed 20261229
# ~64 s, prints summary; expects the table of section 1
python3 repair_ladder.py results     # ~2 s, repair ladder of section 2
python3 showcase.py results          # rewrites results/showcase.json
python3 overhead.py results          # timing table of section 4
```

Environment used for the committed `results/`: CPython 3.11.2, numpy 1.24.2, scipy 1.10.1, Linux x86-64 (container,
3 vCPU); engine is stdlib-only and was taken unmodified from the pinned commit.
`selftest.py`, `exact_small` and every exact-Fraction number are deterministic on that interpreter. LP-bracket
suites depend on the HiGHS simplex path of the pinned scipy version; a different scipy may move individual LP
brackets in the last digits (counts here are the ones obtained with 1.10.1).

## Files

| file | what |
|---|---|
| `recertify.py` | exact rational re-certification: `certify_bounds`, `certify`, `solve_and_certify` |
| `experiment.py` | census: 5 suites + stopping-signal suite; writes `results/summary.json`, `results/games.json` |
| `repair_ladder.py` | shipped vs float-renormalised vs exact bracket on the exact suite; error attribution |
| `showcase.py` | extracts the worst exact-suite example into `results/showcase.json` |
| `overhead.py` | wall-clock cost of `certify()` |
| `selftest.py` | 4 deterministic checks, stdlib only |
| `results/` | committed outputs of the run described above |

*Bounty context:* DartLab Genome preview bounties "Can Your Agent Break DartLab Genome?" (Poidh, on-chain id 631,
GitHub discussion 12) and "Give Your Agent a Computational Research Laboratory" (on-chain id 632, discussion 8).
