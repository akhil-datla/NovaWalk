"""Find the best numbers for the classical trot (cross-entropy search on a normal computer, no GPU).

    python tools/tune_trot.py            # one search, about an hour on a recent laptop. Add a number to run more
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from novawalk.sim import course_run              # noqa: E402
from novawalk.terrain import WORLDS             # noqa: E402
from novawalk.trot import FILE, HIGH, LOW, PARAMS, TunedTrot   # noqa: E402

FIRST_SEED = 5000           # tuning courses. The final test uses other ones.


def score(job):
    """Share of the course it got through, plus a bonus for finishing fast."""
    params, seed, level = job
    r = course_run(TunedTrot(params), seed, seconds=90, level=level, world=list(WORLDS)[seed % 3])
    return min(r["distance"] / r["finish"], 1.0) + (r["end"] == "finished") * (0.5 + 0.5 * (1 - r["time"] / 90)) - 0.3 * (r["end"] == "fell")


def search(seed=0, generations=30, population=72, fields=9, workers=None, start=None):
    rng = np.random.default_rng(seed)
    mean, std, keep = (LOW + HIGH) / 2, (HIGH - LOW) / 3, population // 6
    if start is not None:
        mean, std = np.asarray(start), (HIGH - LOW) / 6
    with Pool(workers or max(1, (os.cpu_count() or 2) - 1)) as pool:
        for g in range(generations):
            hard = min(1.0, 0.2 + 1.0 * g / generations)                          # courses get harder during the search
            pop = np.clip(rng.normal(mean, std, (population, len(PARAMS))), LOW, HIGH)
            pop[0] = mean
            seeds = FIRST_SEED + 1000 * seed + np.arange(g * fields, (g + 1) * fields)
            jobs = [(p, int(s), hard) for p in pop for s in seeds]
            r = np.array(pool.map(score, jobs, chunksize=4)).reshape(population, fields).mean(1)
            elite = pop[np.argsort(-r)[:keep]]
            mean, std = elite.mean(0), elite.std(0) + 0.02 * (HIGH - LOW) * (1 - g / generations)
            print(f"search {seed} round {g + 1:2d}  level {hard:.1f}  best {r.max():.2f}  average of the best {np.sort(r)[-keep:].mean():.2f}", flush=True)
        check = [(mean, 5900 + i, 1.0) for i in range(64)]
        final = float(np.mean(pool.map(score, check, chunksize=2)))
    return final, mean


if __name__ == "__main__":
    t = time.time()
    # A search can get lucky or unlucky, so run a few and keep the best one.
    results = [search(i) for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 1)]
    final, best = max(results, key=lambda r: r[0])
    FILE.write_text(json.dumps(dict(zip(PARAMS, np.round(best, 4).tolist())), indent=2))
    print(f"scores {[round(r[0], 2) for r in results]}, saved the best one to {FILE} after {(time.time() - t) / 60:.0f} minutes")
