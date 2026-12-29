#!/usr/bin/env python3
"""Wall-clock cost of exact re-certification relative to the engine call."""
import json, statistics, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); import os
sys.path.insert(0, os.environ.get("DARTLAB_ENGINE", str(HERE.parent / "DartLab-Genome" / "engines" / "six-engine-preview")))
from recertify import certify
from regret_matching import regret
import random
rng = random.Random(7)
out = []
for (m, n, steps) in [(4, 4, 1000), (8, 8, 10000), (16, 16, 10000)]:
    A = [[rng.randint(-10**8, 10**8) for _ in range(n)] for _ in range(m)]
    te, tc = [], []
    for _ in range(15):
        t0 = time.perf_counter(); r = regret({"payoffs": A, "steps": steps}); te.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); certify(A, r); tc.append(time.perf_counter() - t0)
    out.append({"m": m, "n": n, "steps": steps, "engine_ms": round(1000 * statistics.median(te), 2),
                "certify_ms": round(1000 * statistics.median(tc), 3),
                "ratio_pct": round(100 * statistics.median(tc) / statistics.median(te), 2)})
    print(out[-1])
Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "results", "overhead.json").write_text(json.dumps(out, indent=1))
