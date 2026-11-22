import math
from dataclasses import dataclass, field

import numpy as np


class BudgetExhausted(Exception):
    pass


class BudgetedProblem:
    def __init__(self, problem, budget):
        self._problem = problem
        self.budget = int(budget)
        self.used = 0

    @property
    def remaining(self):
        return self.budget - self.used

    def evaluate(self, x, rng=None, seed=None, n_reps=1, antithetic=False):
        if self.used + n_reps > self.budget:
            raise BudgetExhausted
        self.used += n_reps
        extra = {"antithetic": True} if antithetic else {}
        return self._problem.evaluate(x, rng=rng, seed=seed, n_reps=n_reps, **extra)

    def __getattr__(self, name):
        if name in ("true_cost", "optimum"):
            raise AttributeError(f"{name} is for scoring only")
        return getattr(self._problem, name)


@dataclass
class History:
    budget_used: list = field(default_factory=list)
    x_best: list = field(default_factory=list)
    f_best: list = field(default_factory=list)

    def record(self, used, x, f):
        self.budget_used.append(int(used))
        self.x_best.append(np.array(x, dtype=float).copy())
        self.f_best.append(float(f))

    def best_at(self, budget):
        idx = None
        for i, b in enumerate(self.budget_used):
            if b <= budget:
                idx = i
            else:
                break
        if idx is None:
            return None
        return self.x_best[idx], self.f_best[idx]


class Optimizer:
    name = "base"

    def __init__(self, n_reps=1, crn=False, antithetic=False):
        self.n_reps = int(n_reps)
        self.crn = bool(crn)
        self.antithetic = bool(antithetic)

    def optimize(self, problem, budget, rng):
        raise NotImplementedError


class RandomSearch(Optimizer):
    name = "random_search"

    def optimize(self, problem, budget, rng):
        bp = BudgetedProblem(problem, budget)
        crn_seed = int(rng.integers(0, 2**32)) if self.crn else None
        history = History()
        best_x, best_f = None, math.inf

        while bp.remaining >= self.n_reps:
            x = problem.clip(problem.sample_initial(rng))
            if self.crn:
                f = bp.evaluate(x, seed=crn_seed, n_reps=self.n_reps,
                                antithetic=self.antithetic)
            else:
                f = bp.evaluate(x, rng=rng, n_reps=self.n_reps,
                                antithetic=self.antithetic)
            if f < best_f:
                best_x, best_f = x, f
            history.record(bp.used, best_x, best_f)
        return history


class SimulatedAnnealing(Optimizer):
    name = "simulated_annealing"

    def __init__(self, n_reps=1, crn=False, antithetic=False,
                 T0=None, cooling_rate=None, final_ratio=0.01):
        super().__init__(n_reps, crn, antithetic)
        self.T0 = T0
        self.cooling_rate = cooling_rate
        self.final_ratio = final_ratio

    def optimize(self, problem, budget, rng):
        bp = BudgetedProblem(problem, budget)
        sim_rng = np.random.default_rng(int(rng.integers(0, 2**32)))
        crn_seed = int(rng.integers(0, 2**32)) if self.crn else None
        T = self.T0 if self.T0 is not None else problem.sa_T0
        n_iter = max(budget // self.n_reps - 1, 1)
        alpha = (self.cooling_rate if self.cooling_rate is not None
                 else self.final_ratio ** (1.0 / n_iter))

        def cost(x):
            if self.crn:
                return bp.evaluate(x, seed=crn_seed, n_reps=self.n_reps,
                                   antithetic=self.antithetic)
            return bp.evaluate(x, rng=sim_rng, n_reps=self.n_reps,
                               antithetic=self.antithetic)

        history = History()
        current = problem.clip(problem.sample_initial(rng))
        cost_curr = cost(current)
        best_pt, best_cost = current, cost_curr
        history.record(bp.used, best_pt, best_cost)

        while bp.remaining >= self.n_reps:
            candidate = problem.clip(problem.neighbor(current, rng))
            cost_n = cost(candidate)
            if cost_n <= cost_curr:
                accept = True
            else:
                accept = rng.uniform(0.0, 1.0) < math.exp(-(cost_n - cost_curr) / T)
            if accept:
                current, cost_curr = candidate, cost_n
            if cost_curr < best_cost:
                best_cost, best_pt = cost_curr, current
            history.record(bp.used, best_pt, best_cost)
            T = alpha * T
        return history


ALGORITHMS = {
    RandomSearch.name: RandomSearch,
    SimulatedAnnealing.name: SimulatedAnnealing,
}


if __name__ == "__main__":
    from benchmark_mm1 import MM1Queue

    prob = MM1Queue()
    rng = np.random.default_rng(0)
    for crn in (False, True):
        for anti in (False, True):
            h = RandomSearch(n_reps=4, crn=crn, antithetic=anti).optimize(
                prob, budget=200, rng=rng)
            x, f_est = h.x_best[-1], h.f_best[-1]
            print(f"crn={crn}, antithetic={anti}: mu_best={x[0]:.3f}, "
                  f"est cost={f_est:.3f}, true cost={prob.true_cost(x):.3f}, "
                  f"replications used={h.budget_used[-1]}")
    mu_star, f_star = prob.optimum
    print(f"optimum: mu*={mu_star[0]:.3f}, f*={f_star:.3f}")
