import argparse
import collections
import csv
import itertools
import time

import numpy as np

from algorithms import ALGORITHMS
from benchmarks import MM1Queue, SSInventory

PROBLEMS = {
    "mm1": MM1Queue,
    "inventory_sS": SSInventory,
    # add more here
}

FIELDS = ["problem", "algorithm", "n_reps", "crn", "antithetic", "run",
          "budget_used", "x_best", "f_est_best", "true_cost_best", "gap"]


def true_cost_of(problem, x):
    if hasattr(problem, "true_cost"):
        return float(problem.true_cost(x))
    return float(problem.evaluate(x, seed=987654321, n_reps=200))


def checkpoints(budget, n=20, first=10):
    pts = np.geomspace(min(first, budget), budget, n)
    return sorted(set(int(round(p)) for p in pts) | {budget})


def run_all(runs, budget, n_reps_list, crn_list, anti_list, seed, out_path,
            problem_names, algorithm_names):
    t0 = time.time()
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()

        for p_i, (p_name, p_cls) in enumerate(PROBLEMS.items()):
            if p_name not in problem_names:
                continue
            problem = p_cls()
            f_star = problem.optimum[1] if hasattr(problem, "optimum") else float("nan")

            for a_i, (a_name, a_cls) in enumerate(ALGORITHMS.items()):
                if a_name not in algorithm_names:
                    continue
                settings = itertools.product(n_reps_list, crn_list, anti_list)
                for n_reps, crn, anti in settings:
                    algo = a_cls(n_reps=n_reps, crn=crn, antithetic=anti)
                    for run in range(runs):
                        rng = np.random.default_rng([seed, p_i, a_i, n_reps, run])
                        hist = algo.optimize(problem, budget, rng)
                        for b in checkpoints(budget):
                            inc = hist.best_at(b)
                            if inc is None:
                                continue
                            x, f_est = inc
                            tc = true_cost_of(problem, x)
                            writer.writerow({
                                "problem": p_name, "algorithm": a_name,
                                "n_reps": n_reps, "crn": int(crn),
                                "antithetic": int(anti), "run": run,
                                "budget_used": b,
                                "x_best": ";".join(f"{v:.6g}" for v in x),
                                "f_est_best": f"{f_est:.6f}",
                                "true_cost_best": f"{tc:.6f}",
                                "gap": f"{tc - f_star:.6f}",
                            })
                    print(f"done: {p_name} / {a_name} / n_reps={n_reps} / "
                          f"crn={int(crn)} / antithetic={int(anti)}  "
                          f"({time.time() - t0:.0f}s)")
    print(f"\nWrote {out_path}")


def print_summary(out_path):
    final = {}
    last_budget = {}
    with open(out_path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        key = (r["problem"], r["algorithm"], r["n_reps"], r["crn"],
               r["antithetic"], r["run"])
        b = int(r["budget_used"])
        if b >= last_budget.get(key, -1):
            last_budget[key] = b
            final[key] = float(r["gap"])
    agg = collections.defaultdict(list)
    for (p, a, n, c, t, _), g in final.items():
        agg[(p, a, n, c, t)].append(g)
    print(f"\n{'problem':<14}{'algorithm':<22}{'n_reps':>7}{'crn':>5}{'anti':>6}"
          f"{'runs':>6}{'mean gap':>11}{'std err':>10}")
    for (p, a, n, c, t), gs in sorted(agg.items()):
        gs = np.array(gs)
        se = gs.std(ddof=1) / np.sqrt(len(gs)) if len(gs) > 1 else float("nan")
        print(f"{p:<14}{a:<22}{n:>7}{c:>5}{t:>6}{len(gs):>6}{gs.mean():>11.4f}{se:>10.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--budget", type=int, default=400, help="replications per run")
    ap.add_argument("--n-reps", type=int, nargs="+", default=[4])
    ap.add_argument("--crn", nargs="+", choices=["on", "off"], default=["off", "on"])
    ap.add_argument("--antithetic", nargs="+", choices=["on", "off"], default=["off", "on"])
    ap.add_argument("--problems", nargs="+", default=list(PROBLEMS))
    ap.add_argument("--algorithms", nargs="+", default=list(ALGORITHMS))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="results.csv")
    args = ap.parse_args()

    run_all(args.runs, args.budget, args.n_reps,
            [c == "on" for c in args.crn], [a == "on" for a in args.antithetic],
            args.seed, args.out, args.problems, args.algorithms)
    print_summary(args.out)
