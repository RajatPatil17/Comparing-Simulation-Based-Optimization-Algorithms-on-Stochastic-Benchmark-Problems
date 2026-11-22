import math

import numpy as np

from benchmark_mm1 import MM1Queue


def inverse_transform(lam, rng, flip=False):
    u = rng.uniform(0.0, 1.0)
    if flip:
        u = 1.0 - u
    p = math.exp(-lam)
    cdf = p
    k = 0
    while u > cdf:
        k += 1
        p *= lam / k
        cdf += p
        if k > 10 * lam + 200:
            break
    return k


def simulate_sS(x, h, b, K, demand_lambda, warmup_periods, run_periods, sim_rng, flip=False):
    s, S = x
    if S <= s:
        return math.inf

    inv = 0
    total_holding = 0.0
    total_backorder = 0.0
    order_count = 0
    total_periods = warmup_periods + run_periods

    for t in range(total_periods):
        d = inverse_transform(demand_lambda, sim_rng, flip)
        inv -= d

        if t >= warmup_periods:
            if inv > 0:
                total_holding += h * inv
            else:
                total_backorder += b * (-inv)

        if inv <= s:
            inv = S
            if t >= warmup_periods:
                order_count += 1

    total_cost = total_holding + total_backorder + K * order_count
    return total_cost / run_periods


class SSInventory:
    def __init__(self, h=1.0, b=9.0, K=40.0, demand_lambda=10.0,
                 s_bounds=(0, 40), S_bounds=(10, 100), step_range=5,
                 warmup_periods=100, run_periods=1000):
        self.h, self.b, self.K = h, b, K
        self.demand_lambda = demand_lambda
        self.s_low, self.s_high = s_bounds
        self.S_low, self.S_high = S_bounds
        self.step_range = step_range
        self.warmup_periods = warmup_periods
        self.run_periods = run_periods
        self.dim = 2
        self.sa_T0 = 0.25
        self._exact = {}
        self._optimum = None

    def clip(self, x):
        s = int(round(float(np.asarray(x, dtype=float).reshape(-1)[0])))
        S = int(round(float(np.asarray(x, dtype=float).reshape(-1)[1])))
        s = min(max(s, self.s_low), self.s_high)
        S = min(max(S, self.S_low), self.S_high)
        if S <= s:
            S = min(s + 1, self.S_high)
        if S <= s:
            s = S - 1
        return np.array([s, S])

    def sample_initial(self, rng):
        while True:
            s0 = int(rng.integers(self.s_low, self.s_high + 1))
            S0 = int(rng.integers(self.S_low, self.S_high + 1))
            if S0 > s0:
                return np.array([s0, S0])

    def neighbor(self, x, rng):
        s_curr, S_curr = int(x[0]), int(x[1])
        while True:
            s_new = s_curr + int(rng.integers(-self.step_range, self.step_range + 1))
            S_new = S_curr + int(rng.integers(-self.step_range, self.step_range + 1))
            if (self.s_low <= s_new <= self.s_high
                    and self.S_low <= S_new <= self.S_high and S_new > s_new):
                return np.array([s_new, S_new])

    def _run(self, x, seed, flip):
        s, S = self.clip(x)
        return simulate_sS((s, S), self.h, self.b, self.K, self.demand_lambda,
                           self.warmup_periods, self.run_periods,
                           np.random.default_rng(seed), flip)

    def simulate(self, x, rng):
        seed = int(rng.integers(0, 2**32))
        return self._run(x, seed, False)

    def simulate_pair(self, x, rng):
        seed = int(rng.integers(0, 2**32))
        return 0.5 * (self._run(x, seed, False) + self._run(x, seed, True))

    def replicate(self, x, n_reps=5, rng=None, seed=None, antithetic=False):
        if rng is None:
            rng = np.random.default_rng(seed)
        if antithetic and n_reps >= 2:
            units = [self.simulate_pair(x, rng) for _ in range(n_reps // 2)]
            ys = [u for u in units for _ in range(2)]
            if n_reps % 2:
                extra = self.simulate(x, rng)
                units.append(extra)
                ys.append(extra)
        else:
            units = [self.simulate(x, rng) for _ in range(n_reps)]
            ys = units
        se = np.std(units, ddof=1) / math.sqrt(len(units)) if len(units) > 1 else float("nan")
        return float(np.mean(ys)), float(se)

    def evaluate(self, x, rng=None, seed=None, n_reps=1, antithetic=False):
        return self.replicate(x, n_reps, rng, seed, antithetic)[0]

    def true_cost(self, x):
        s, S = (int(v) for v in self.clip(x))
        key = (s, S)
        if key in self._exact:
            return self._exact[key]
        lam = self.demand_lambda
        dmax = int(lam + 12 * math.sqrt(lam) + 40)
        pmf = np.zeros(dmax + 1)
        pmf[0] = math.exp(-lam)
        for d in range(1, dmax + 1):
            pmf[d] = pmf[d - 1] * lam / d
        d_arr = np.arange(dmax + 1)

        n = S - s
        P = np.zeros((n, n))
        cost = np.zeros(n)
        for i in range(n):
            y = s + 1 + i
            inv = y - d_arr
            for d in range(dmax + 1):
                if inv[d] > s:
                    P[i, inv[d] - s - 1] += pmf[d]
                else:
                    P[i, n - 1] += pmf[d]
            cost[i] = (pmf @ (self.h * np.maximum(inv, 0) + self.b * np.maximum(-inv, 0))
                       + self.K * pmf[inv <= s].sum())
        P /= P.sum(axis=1, keepdims=True)
        A = P.T - np.eye(n)
        A[-1, :] = 1.0
        rhs = np.zeros(n)
        rhs[-1] = 1.0
        pi = np.linalg.solve(A, rhs)
        val = float(pi @ cost)
        self._exact[key] = val
        return val

    @property
    def optimum(self):
        if self._optimum is None:
            best, best_x = math.inf, None
            for s in range(self.s_low, self.s_high + 1):
                for S in range(max(self.S_low, s + 1), self.S_high + 1):
                    f = self.true_cost((s, S))
                    if f < best:
                        best, best_x = f, np.array([s, S])
            self._optimum = (best_x, best)
        return self._optimum
