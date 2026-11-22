import heapq
import math
from collections import defaultdict, deque
from itertools import count

import numpy as np


def simulate_fcfs(next_interarrival, next_service,
                  max_departures=None, horizon=None, warmup=0):
    clock = 0.0
    busy = False
    queue = deque()
    in_service = None
    n_sys = 0
    cust_id = 0
    departures = 0

    seq = count()
    events = []

    def schedule(t, kind):
        heapq.heappush(events, (t, next(seq), kind))

    area_n = area_q = area_busy = 0.0
    time_in_state = defaultdict(float)
    t_last = 0.0
    t_start = 0.0
    sum_w = sum_d = 0.0
    n_w = n_d = 0

    def start_service(cid, arr_time):
        nonlocal busy, in_service, sum_d, n_d
        busy = True
        in_service = (cid, arr_time)
        if cid > warmup:
            sum_d += clock - arr_time
            n_d += 1
        schedule(clock + next_service(), "D")

    x = next_interarrival()
    if x < math.inf:
        schedule(x, "A")
    if horizon is not None:
        schedule(horizon, "E")

    while events:
        t, _, kind = heapq.heappop(events)

        dt = t - t_last
        area_n += n_sys * dt
        area_q += len(queue) * dt
        area_busy += (1.0 if busy else 0.0) * dt
        time_in_state[n_sys] += dt
        t_last = clock = t

        if kind == "E":
            break

        if kind == "A":
            cust_id += 1
            n_sys += 1
            x = next_interarrival()
            if x < math.inf:
                schedule(clock + x, "A")
            if not busy:
                start_service(cust_id, clock)
            else:
                queue.append((cust_id, clock))
        else:
            cid, arr_time = in_service
            n_sys -= 1
            departures += 1
            busy = False
            in_service = None
            if cid > warmup:
                sum_w += clock - arr_time
                n_w += 1
            if queue:
                start_service(*queue.popleft())
            if departures == warmup:  # reset
                area_n = area_q = area_busy = 0.0
                time_in_state = defaultdict(float)
                t_start = clock
            if max_departures is not None and departures >= max_departures:
                break

    T = t_last - t_start
    return {
        "W_bar": sum_w / n_w if n_w else float("nan"),
        "D_bar": sum_d / n_d if n_d else float("nan"),
        "N_bar": area_n / T if T > 0 else float("nan"),
        "Nq_bar": area_q / T if T > 0 else float("nan"),
        "utilization": area_busy / T if T > 0 else float("nan"),
        "p_n": {n: v / T for n, v in time_in_state.items()},
        "n_departures": departures,
        "T_observed": T,
    }


def exp_stream(rng, rate, block=1024, flip=False):
    while True:
        r = rng.random(block)
        u = np.maximum(r, 1e-16) if flip else 1.0 - r
        for x in -np.log(u) / rate:
            yield float(x)


class MM1Queue:
    def __init__(self, lam=4.0, c_s=2.0, c_h=10.0,
                 mu_min=4.5, mu_max=15.0,
                 n_customers=5000, warmup=500):
        assert mu_min > lam, "lower bound must keep the queue stable"
        self.lam, self.c_s, self.c_h = lam, c_s, c_h
        self.mu_min, self.mu_max = mu_min, mu_max
        self.n_customers, self.warmup = n_customers, warmup
        self.dim = 1
        self.bounds = (mu_min, mu_max)
        self.sa_T0 = 0.3

    @staticmethod
    def _mu(x):
        return float(np.asarray(x, dtype=float).reshape(-1)[0])

    def clip(self, x):
        return np.array([float(np.clip(self._mu(x), self.mu_min, self.mu_max))])

    def sample_initial(self, rng):
        return np.array([float(rng.uniform(self.mu_min, self.mu_max))])

    def _run(self, mu, s_arr, s_srv, flip):
        arr = exp_stream(np.random.default_rng(s_arr), self.lam, flip=flip)
        srv = exp_stream(np.random.default_rng(s_srv), mu, flip=flip)
        out = simulate_fcfs(lambda: next(arr), lambda: next(srv),
                            max_departures=self.n_customers,
                            warmup=self.warmup)
        return self.c_s * mu + self.c_h * out["N_bar"]

    def neighbor(self, x, rng):
        step = 0.1 * (self.mu_max - self.mu_min)
        return self.clip(self._mu(x) + rng.normal(0.0, step))

    def simulate(self, x, rng):
        mu = float(self.clip(x)[0])
        s_arr, s_srv = rng.integers(0, 2**32, size=2)
        return self._run(mu, s_arr, s_srv, False)

    def simulate_pair(self, x, rng):
        mu = float(self.clip(x)[0])
        s_arr, s_srv = rng.integers(0, 2**32, size=2)
        first = self._run(mu, s_arr, s_srv, False)
        second = self._run(mu, s_arr, s_srv, True)
        return 0.5 * (first + second)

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
        mu = float(self.clip(x)[0])
        return self.c_s * mu + self.c_h * self.lam / (mu - self.lam)

    @property
    def optimum(self):
        mu_star = self.clip(self.lam + math.sqrt(self.c_h * self.lam / self.c_s))
        return mu_star, self.true_cost(mu_star)


def validate_against_notes():
    X = [55, 32, 24, 40, 12, 29]
    Y = [43, 36, 34, 16, 25, 19]

    def streams():
        xi, yi = iter(X), iter(Y)
        return (lambda: next(xi, math.inf)), (lambda: next(yi))

    r1 = simulate_fcfs(*streams(), max_departures=3)
    print("Stop after 3 departures:  W = %.4f (notes: 49)   D = %.4f (notes: 12.75)"
          % (r1["W_bar"], r1["D_bar"]))
    assert abs(r1["W_bar"] - 49) < 1e-9 and abs(r1["D_bar"] - 12.75) < 1e-9

    r2 = simulate_fcfs(*streams(), horizon=180)
    print("Horizon T = 180:  N = %.5f (notes: 193/180 = %.5f)" % (r2["N_bar"], 193 / 180))
    print("                  Nq = %.5f (notes: 68/180 = %.5f)" % (r2["Nq_bar"], 68 / 180))
    print("                  util = %.5f (notes: 125/180 = %.5f)" % (r2["utilization"], 125 / 180))
    print("                  P(N=2) = %.5f (notes: 58/180 = %.5f)" % (r2["p_n"][2], 58 / 180))
    assert abs(r2["N_bar"] - 193 / 180) < 1e-9
    assert abs(r2["Nq_bar"] - 68 / 180) < 1e-9
    assert abs(r2["utilization"] - 125 / 180) < 1e-9
    assert abs(r2["p_n"][2] - 58 / 180) < 1e-9
    print("Matches the worked example in the notes.\n")


if __name__ == "__main__":
    validate_against_notes()

    prob = MM1Queue()
    mu_star, f_star = prob.optimum
    print(f"Analytic optimum: mu* = {mu_star[0]:.4f}, f(mu*) = {f_star:.4f}\n")

    rng = np.random.default_rng(0)
    print(f"{'mu':>6} {'true f':>10} {'sim mean':>10} {'std err':>10}")
    for mu in [5.0, 7.0, mu_star[0], 11.0, 14.0]:
        m, se = prob.replicate(mu, n_reps=30, rng=rng)
        print(f"{mu:6.2f} {prob.true_cost(mu):10.3f} {m:10.3f} {se:10.3f}")
