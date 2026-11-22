from __future__ import annotations

import argparse
import csv
import math
import os
from dataclasses import dataclass

import numpy as np
from scipy import stats

from benchmark_mm1 import MM1Queue, exp_stream
from benchmarks import SSInventory, inverse_transform


def ks_exponential_test(samples, rate, alpha=0.05, label="sample"):
    x = np.asarray(samples, dtype=float)
    if rate <= 0:
        raise ValueError("rate must be positive")
    if x.ndim != 1 or len(x) < 2:
        raise ValueError("samples must be a 1-D array with at least 2 values")
    if not np.all(np.isfinite(x)) or np.any(x < 0):
        raise ValueError("exponential samples must be finite and nonnegative")

    result = stats.kstest(x, "expon", args=(0.0, 1.0 / rate))
    return {
        "label": label,
        "n": int(len(x)),
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "alpha": float(alpha),
        "passed": bool(result.pvalue >= alpha),
    }


def chi_square_poisson_test(samples, lam, alpha=0.05, label="sample"):
    x = np.asarray(samples, dtype=int)
    n = len(x)
    if lam <= 0:
        raise ValueError("lam must be positive")
    if n < 50 or np.any(x < 0):
        raise ValueError("need at least 50 nonnegative integer samples")

    kmax = int(lam + 10 * math.sqrt(lam) + 20)
    ks = np.arange(kmax + 1)
    probs = stats.poisson.pmf(ks, lam)
    probs[-1] += stats.poisson.sf(kmax, lam)
    observed = np.bincount(np.minimum(x, kmax), minlength=kmax + 1).astype(float)
    expected = n * probs

    groups_o, groups_e = [], []
    acc_o = acc_e = 0.0
    for o, e in zip(observed, expected):
        acc_o += o
        acc_e += e
        if acc_e >= 5.0:
            groups_o.append(acc_o)
            groups_e.append(acc_e)
            acc_o = acc_e = 0.0
    if acc_e > 0:
        groups_o[-1] += acc_o
        groups_e[-1] += acc_e

    groups_o = np.array(groups_o)
    groups_e = np.array(groups_e)
    statistic = float(np.sum((groups_o - groups_e) ** 2 / groups_e))
    df = len(groups_o) - 1
    p_value = float(stats.chi2.sf(statistic, df))
    return {
        "label": label,
        "n": int(n),
        "statistic": statistic,
        "p_value": p_value,
        "alpha": float(alpha),
        "passed": bool(p_value >= alpha),
        "df": int(df),
    }


def _exp_samples(rate, seed, n, flip):
    stream = exp_stream(np.random.default_rng(seed), rate, flip=flip)
    return np.fromiter((next(stream) for _ in range(n)), dtype=float, count=n)


def validate_exponential_streams(lam=4.0, mu=8.0, n_samples=5000,
                                 seed=2026, alpha=0.05):
    rng = np.random.default_rng(seed)
    s_arr, s_srv = (int(v) for v in rng.integers(0, 2**32, size=2))
    out = []
    for flip in (False, True):
        tag = " (antithetic)" if flip else ""
        out.append(ks_exponential_test(_exp_samples(lam, s_arr, n_samples, flip),
                                       lam, alpha, "Interarrival times" + tag))
        out.append(ks_exponential_test(_exp_samples(mu, s_srv, n_samples, flip),
                                       mu, alpha, "Service times" + tag))
    return out


def validate_poisson_streams(lam=10.0, n_samples=5000, seed=2026, alpha=0.05):
    out = []
    for flip in (False, True):
        rng = np.random.default_rng(seed)
        draws = np.array([inverse_transform(lam, rng, flip) for _ in range(n_samples)])
        tag = " (antithetic)" if flip else ""
        out.append(chi_square_poisson_test(draws, lam, alpha, "Demand per period" + tag))
    return out


def simulate_mm1_population_trace(lam, mu, horizon, dt, rng):
    if lam <= 0 or mu <= lam:
        raise ValueError("Require 0 < lam < mu for a stable M/M/1 queue")
    if horizon <= 0 or dt <= 0:
        raise ValueError("horizon and dt must be positive")

    sample_times = np.arange(0.0, horizon, dt)
    trace = np.zeros(len(sample_times), dtype=float)

    clock = 0.0
    n_system = 0
    next_arrival = float(rng.exponential(1.0 / lam))
    next_departure = math.inf

    for i, sample_time in enumerate(sample_times):
        while min(next_arrival, next_departure) <= sample_time:
            if next_arrival < next_departure:
                clock = next_arrival
                n_system += 1
                next_arrival = clock + float(rng.exponential(1.0 / lam))
                if n_system == 1:
                    next_departure = clock + float(rng.exponential(1.0 / mu))
            else:
                clock = next_departure
                n_system -= 1
                if n_system > 0:
                    next_departure = clock + float(rng.exponential(1.0 / mu))
                else:
                    next_departure = math.inf
        trace[i] = n_system

    return trace


@dataclass
class WarmupResult:
    warmup_index: int | None
    warmup_time: float | None
    dt: float
    tail_mean: float
    tolerance: float
    stable_fraction_required: float
    smoothed_mean: list


def welch_warmup(traces, dt=1.0, smoothing_window=25, tail_fraction=0.20,
                 tolerance=0.10, stable_fraction=0.90):
    data = np.asarray(traces, dtype=float)
    if data.ndim != 2 or data.shape[0] < 2 or data.shape[1] < 2:
        raise ValueError("traces must be a 2-D array with at least 2 rows and columns")
    if not np.all(np.isfinite(data)):
        raise ValueError("traces contain non-finite values")
    if not (0 < tail_fraction < 1):
        raise ValueError("tail_fraction must be between 0 and 1")
    if tolerance <= 0 or not (0 < stable_fraction <= 1):
        raise ValueError("tolerance must be positive and stable_fraction in (0, 1]")

    mean_trace = data.mean(axis=0)
    window = min(int(smoothing_window), len(mean_trace))
    if window < 1:
        raise ValueError("smoothing_window must be at least 1")

    smoothed = np.convolve(mean_trace, np.ones(window, dtype=float) / window, mode="valid")
    tail_start = max(0, int((1.0 - tail_fraction) * len(smoothed)))
    tail_mean = float(np.mean(smoothed[tail_start:]))
    scale = max(abs(tail_mean), float(np.std(smoothed)), 1e-12)
    within = np.abs(smoothed - tail_mean) <= tolerance * scale

    warmup_index = None
    for i in range(len(smoothed)):
        if float(np.mean(within[i:])) >= stable_fraction:
            warmup_index = i
            break

    return WarmupResult(
        warmup_index=warmup_index,
        warmup_time=None if warmup_index is None else warmup_index * dt,
        dt=float(dt),
        tail_mean=tail_mean,
        tolerance=float(tolerance),
        stable_fraction_required=float(stable_fraction),
        smoothed_mean=smoothed.tolist(),
    )


def run_warmup_check(lam=4.0, mu=8.0, replications=30, horizon=500.0,
                     dt=1.0, seed=2026, smoothing_window=25):
    if mu <= lam:
        raise ValueError("mu must be greater than lambda")

    child_seeds = np.random.SeedSequence(seed).spawn(replications)
    traces = np.vstack([
        simulate_mm1_population_trace(lam, mu, horizon, dt, np.random.default_rng(child))
        for child in child_seeds
    ])
    return welch_warmup(traces, dt=dt, smoothing_window=smoothing_window), traces


def save_warmup_plot(result, lam, mu, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    smoothed = np.asarray(result.smoothed_mean)
    t = np.arange(len(smoothed)) * result.dt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t, smoothed, label="Smoothed mean N(t)")
    ax.axhline(result.tail_mean, color="gray", linestyle="--", label="Tail mean")
    if result.warmup_time is not None:
        ax.axvline(result.warmup_time, color="red", linestyle=":",
                   label=f"Warm-up = {result.warmup_time:.0f}")
    ax.set_xlabel("Simulation time")
    ax.set_ylabel("Number in system")
    ax.set_title(f"Welch warm-up analysis (lambda={lam}, mu={mu})")
    ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def mean_confidence_interval(samples, confidence=0.95):
    x = np.asarray(samples, dtype=float)
    if x.ndim != 1 or len(x) < 2:
        raise ValueError("At least two independent replication results are needed")
    if not np.all(np.isfinite(x)):
        raise ValueError("samples contain non-finite values")
    if not (0 < confidence < 1):
        raise ValueError("confidence must be between 0 and 1")

    n = len(x)
    mean = float(np.mean(x))
    standard_error = float(np.std(x, ddof=1) / math.sqrt(n))
    critical_value = float(stats.t.ppf((1.0 + confidence) / 2.0, df=n - 1))
    half_width = critical_value * standard_error
    return {
        "n": int(n),
        "mean": mean,
        "standard_error": standard_error,
        "confidence": float(confidence),
        "lower": mean - half_width,
        "upper": mean + half_width,
        "half_width": half_width,
    }


def confidence_interval_check(problem, x, n_reps=30, confidence=0.95, seed=2026):
    if not hasattr(problem, "true_cost"):
        raise ValueError("This check requires problem.true_cost(x) as a reference")

    rng = np.random.default_rng(seed)
    observations = np.array([problem.simulate(x, rng) for _ in range(n_reps)], dtype=float)
    ci = mean_confidence_interval(observations, confidence)
    truth = float(problem.true_cost(x))
    ci["analytical_value"] = truth
    ci["contains_analytical_value"] = bool(ci["lower"] <= truth <= ci["upper"])
    ci["absolute_error"] = abs(ci["mean"] - truth)
    return ci, observations


def repeated_ci_coverage_check(problem, x, n_reps=30, n_intervals=100,
                               confidence=0.95, seed=2027):
    if n_intervals < 1:
        raise ValueError("n_intervals must be at least 1")

    intervals = []
    for child in np.random.SeedSequence(seed).spawn(n_intervals):
        ci, _ = confidence_interval_check(problem, x, n_reps=n_reps,
                                          confidence=confidence,
                                          seed=int(child.generate_state(1)[0]))
        intervals.append(ci)

    return {
        "n_intervals": int(n_intervals),
        "n_reps_per_interval": int(n_reps),
        "nominal_confidence": float(confidence),
        "empirical_coverage": float(np.mean([i["contains_analytical_value"] for i in intervals])),
    }


def print_tests(title, results, stat_name):
    print(f"\n{title}")
    for r in results:
        status = "PASS" if r["passed"] else "FLAG"
        print(f"  {r['label']:<36} {status}: {stat_name}={r['statistic']:.4f}, "
              f"p={r['p_value']:.4f}, n={r['n']}")
    print("  p < alpha flags a statistically detectable mismatch.")


def report_warmup(rows, name, lam, mu, horizon, args, fig_dir, benchmark_warmup):
    result, _ = run_warmup_check(lam=lam, mu=mu, replications=args.warmup_reps,
                                 horizon=horizon, dt=args.warmup_dt, seed=args.seed + 1)
    print(f"\n  Case {name}: lambda={lam}, mu={mu}, horizon={horizon:.0f}")
    if result.warmup_time is None:
        print("    No stable warm-up point was identified.")
        rows.append({"check": "warmup", "item": name, "statistic": "", "p_value": "",
                     "passed": False, "detail": f"none found; tail_mean={result.tail_mean:.4f}"})
    else:
        customers = result.warmup_time * lam
        covered = customers <= benchmark_warmup
        print(f"    Suggested warm-up: {result.warmup_time:.1f} time units "
              f"(about {customers:.0f} customers)")
        print(f"    Benchmark discards {benchmark_warmup} customers: "
              f"{'covers it' if covered else 'TOO SHORT'}")
        rows.append({"check": "warmup", "item": name, "statistic": f"{result.warmup_time:.2f}",
                     "p_value": "", "passed": covered,
                     "detail": f"customers~{customers:.0f}; tail_mean={result.tail_mean:.4f}"})
    print(f"    Estimated tail mean N(t): {result.tail_mean:.4f}")
    path = os.path.join(fig_dir, f"warmup_{name}.png")
    print(f"    Plot saved to {path}" if save_warmup_plot(result, lam, mu, path)
          else "    matplotlib not installed, plot skipped")


def report_ci(rows, name, problem, x, args):
    ci, _ = confidence_interval_check(problem, x, n_reps=args.ci_reps,
                                      confidence=0.95, seed=args.seed + 2)
    status = "PASS" if ci["contains_analytical_value"] else "FLAG"
    print(f"\n  {name}")
    print(f"    95% CI: [{ci['lower']:.4f}, {ci['upper']:.4f}]")
    print(f"    Simulation mean: {ci['mean']:.4f}")
    print(f"    Analytical cost: {ci['analytical_value']:.4f}")
    print(f"    Analytical value inside interval: {status}")
    rows.append({"check": "ci", "item": name, "statistic": f"{ci['mean']:.4f}", "p_value": "",
                 "passed": ci["contains_analytical_value"],
                 "detail": f"lower={ci['lower']:.4f}; upper={ci['upper']:.4f}; "
                           f"analytical={ci['analytical_value']:.4f}"})

    cov = repeated_ci_coverage_check(problem, x, n_reps=args.ci_reps,
                                     n_intervals=args.ci_intervals, confidence=0.95,
                                     seed=args.seed + 3)
    print(f"    Empirical coverage: {cov['empirical_coverage']:.1%} "
          f"({cov['n_intervals']} intervals, nominal 95%)")
    rows.append({"check": "ci_coverage", "item": name,
                 "statistic": f"{cov['empirical_coverage']:.4f}", "p_value": "",
                 "passed": 0.88 <= cov["empirical_coverage"] <= 1.0,
                 "detail": f"{cov['n_intervals']} intervals of {cov['n_reps_per_interval']} reps"})


def main():
    parser = argparse.ArgumentParser(description="Simulation validation checks")
    parser.add_argument("--lambda-rate", type=float, default=4.0)
    parser.add_argument("--mu", type=float, default=8.0)
    parser.add_argument("--hard-mu", type=float, default=5.0)
    parser.add_argument("--ks-samples", type=int, default=5000)
    parser.add_argument("--warmup-reps", type=int, default=30)
    parser.add_argument("--warmup-horizon", type=float, default=500.0)
    parser.add_argument("--hard-horizon", type=float, default=2000.0)
    parser.add_argument("--warmup-dt", type=float, default=1.0)
    parser.add_argument("--ci-reps", type=int, default=30)
    parser.add_argument("--ci-intervals", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", default="validation_results.csv")
    parser.add_argument("--fig-dir", default="figures")
    parser.add_argument("--skip-ks", action="store_true")
    parser.add_argument("--skip-warmup", action="store_true")
    parser.add_argument("--skip-ci", action="store_true")
    args = parser.parse_args()

    if args.mu <= args.lambda_rate or args.hard_mu <= args.lambda_rate:
        parser.error("--mu and --hard-mu must be greater than --lambda-rate")

    rows = []

    if not args.skip_ks:
        exp_results = validate_exponential_streams(
            lam=args.lambda_rate, mu=args.mu, n_samples=args.ks_samples, seed=args.seed)
        print_tests("1. K-S TESTS: EXPONENTIAL INPUT STREAMS", exp_results, "D")
        demand_lam = SSInventory().demand_lambda
        poi_results = validate_poisson_streams(
            lam=demand_lam, n_samples=args.ks_samples, seed=args.seed)
        print_tests("1b. CHI-SQUARE TESTS: POISSON DEMAND", poi_results, "chi2")
        for r in exp_results + poi_results:
            rows.append({"check": "ks" if "Demand" not in r["label"] else "chi_square",
                         "item": r["label"], "statistic": f"{r['statistic']:.4f}",
                         "p_value": f"{r['p_value']:.4f}", "passed": r["passed"],
                         "detail": f"n={r['n']}"})

    if not args.skip_warmup:
        print("\n2. WELCH-STYLE WARM-UP ANALYSIS")
        bench = MM1Queue().warmup
        report_warmup(rows, "typical", args.lambda_rate, args.mu,
                      args.warmup_horizon, args, args.fig_dir, bench)
        report_warmup(rows, "heavy_traffic", args.lambda_rate, args.hard_mu,
                      args.hard_horizon, args, args.fig_dir, bench)

    if not args.skip_ci:
        print("\n3. CONFIDENCE-INTERVAL CHECKS")
        mm1 = MM1Queue(lam=args.lambda_rate, n_customers=5000, warmup=500)
        report_ci(rows, "mm1", mm1, np.array([args.mu], dtype=float), args)
        inventory = SSInventory()
        best_x, _ = inventory.optimum
        report_ci(rows, "inventory_sS", inventory, best_x, args)

    if rows:
        with open(args.out, "w", newline="") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=["check", "item", "statistic", "p_value", "passed", "detail"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
