# benchmark.py
import numpy as np
from algorithm import inverse_transform

def simulate_sS(
    x, # x = (s,S), s=reorder point, S=order-up-to level
    h: float, # holding cost rate
    b: float, # backorder penalty cost rate
    K: float, # fixed ording cost
    demand_lambda: float, # λ
    warmup_periods: int, # T_warmup
    run_periods: int, # T_run: periods used for cost evaluation
    sim_rng: np.random.Generator
) -> float:
    # Simulator for continuous (s,S) inventory policy with Poisson demand.
    # J(s,S) = (total holding cost + total backorder cost + K * Number of orders) / run_periods
    
    s, S = x # unpack decision variables
    
    if S <= s:
        return np.inf
    
    inv = 0 # current inventory level
    total_holding = 0.0 # cumulative holding cost
    total_backorder = 0.0 # cumulative backorder penalty
    order_count = 0 # count of orders 
    total_periods = warmup_periods + run_periods 

    for t in range(total_periods):
        d = inverse_transform(demand_lambda, sim_rng) # d~Poisson(λ)
        inv -= d # inventory decreases by realized demand

        if t >= warmup_periods: # record costs only after warmup
            if inv > 0:
                total_holding += h * inv
            else:
                total_backorder += b * (-inv)

        if inv <= s: # if inventory falls at or below s, replenish to S immediately
            order_qty = S - inv
            inv += order_qty
            if t >= warmup_periods:
                order_count += 1
    # sum all cost components and compute average cost per run period
    total_cost = total_holding + total_backorder + K * order_count 
    avg_cost = total_cost / run_periods
    return avg_cost

def make_ss_samplers(s_bounds, S_bounds, step_range: int, rng: np.random.Generator):
    # create initial_sampler and neighbor_sampler for (s,S)
    # return callbacks to pass into simulated annealing.

    s_low, s_high = s_bounds # lower and upper bound for reorder point s
    S_low, S_high = S_bounds # lower and upper bound for order-up-to level S

    def initial_sampler(): # sample a random feasible initial (s,S) pair
        while True:
            s0 = rng.integers(s_low, s_high + 1)
            S0 = rng.integers(S_low, S_high + 1)
            if S0 > s0:
                return (s0,S0)

    def neighbor_sampler(x): # given current x=(s_curr, S_curr), sample a feasible neighboring point
        s_curr, S_curr = x
        while True:
            delta_s = rng.integers(-step_range, step_range + 1)
            delta_S = rng.integers(-step_range, step_range + 1)
            s_new = s_curr + delta_s
            S_new = S_curr + delta_S
            if (s_low <= s_new <= s_high) and (S_low <= S_new <= S_high) and (S_new > s_new):
                return (s_new, S_new)
            
    return initial_sampler, neighbor_sampler
    
