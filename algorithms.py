# algorithm.py
import numpy as np

def inverse_transform(lam: float, rng: np.random.Generator) -> int:
    # Generate Poisson random variate using inverse transform method
    # Input lam: λ, rng: numpy random generator for reproducibility
    # Output k: sampled poisson integer random variable
    
    u = rng.uniform(0.0, 1.0) # uniform random number between 0 and 1
    p = np.exp(-lam) # probability P(X=0) = exp(-λ)
    cdf = p # cumulative distribution function start at P(X=0)
    k = 0 # initialize poisson outcome k=0
    
    # keep increasing k until CDF >= uniform u
    while u > cdf:
        k += 1
        p *= lam / k # P(X=k) = P(X=k-1) * λ / k
        cdf += p
    return k # return the sampled poisson random number


        
def simulated_annealing(
    total_budget: int, # total number of simulation evaluations allowed
    obj_func, # simulation objective function
    obj_params: dict, # fixed parameters passed into simulator 
    sa_params: dict, # SA hyperparameters dictionary
    initial_sampler, # callable with no arguments, returns feasible starting point x
    neighbor_sampler, # callable taking current x, returns feasible neighbor point
    opt_rng: np.random.Generator, # rng for optimization process (sampling neighbors, acceptance probability)
    sim_rng: np.random.Generator # separate rng for running simulation replications inside obj_func
):
    # Generic simulated annealing optimizer for noisy simulation-based objective minimization.
    
    T0 = sa_params["T0"] # extract initial temperature t0 from sa_params
    alpha = sa_params["cooling_rate"] # extract cooling factor alpha

    current = initial_sampler() # sample initial feasible solution using problem-specific sampler
    cost_curr = obj_func(x=current, **obj_params, sim_rng = sim_rng) # evaluate objective function at initial point

    best_cost = cost_curr 
    best_pt = current
    T = T0 
    used = 1 # count budget

    # initialize convergence history log
    history = [
        {
            "budget": used,
            "best_cost": best_cost,
            "best_pt": best_pt
        }
    ]

    # SA loop
    while used < total_budget:
        candidate = neighbor_sampler(current)
        cost_n = obj_func(x=candidate, **obj_params, sim_rng = sim_rng)
        used += 1

        if cost_n <= cost_curr: # accept candidate automatically if it improves or equals current cost
            accept = True
        else: # accept with boltzmann probability when worse
            p_accept = np.exp(-(cost_n - cost_curr) / T)
            accept = opt_rng.uniform(0,1) < p_accept

        if accept: # update current search state if accepted
            current = candidate
            cost_curr = cost_n

        if cost_curr < best_cost: # update global best
            best_cost = cost_curr
            best_pt = current

        history.append( # append new state to history log
            {
                "budget": used,
                "best_cost": best_cost,
                "best_pt": best_pt
            }
        )
        T = alpha * T # cool down temperature
    return history, best_pt, best_cost


