'''
Brownian Motion
'''

import numpy as np


def rw_rvs(steps: int, start: int = 0, p: float = 0.5):
    '''Random Walk left(-1) or right(+1) with prob +1 is p'''
    if not 0 <= p <= 1:
        raise ValueError("p must be between 0 and 1")
    
    increments = np.random.choice([-1, 1], size=steps, p=[1-p, p])
    return np.concatenate(([start], start + np.cumsum(increments)))



def bm_rw_rvs(steps: int, start: int = 0, p: float = 0.5, eps = 1e-2, d_coef = 1, paths = 1, details = True):
    '''
    Generate a Brownian Motion using Random Walk.

    steps: Brownian time horizon.
    eps: Spatial scaling factor.
    paths: Number of independent sample paths.
    '''
    if eps <= 0:
        raise ValueError("eps must be positive")

    if paths < 1:
        raise ValueError("paths must be positive")

    rw_steps = int(steps / eps**2)

    bm = np.array([d_coef * eps * rw_rvs(steps=rw_steps, start=start, p=p)
                   for _ in range(paths)]) \
                   .squeeze()

    if details:

        print(f"Generated {rw_steps} RW steps")
        print(f"Brownian time increment: {eps**2}")
        print(f"Brownian time horizon: {rw_steps * eps**2}")
        print(f"Diffusion Coef: {d_coef}")
        print(f"Number of paths: {paths}")

        if p == 0.5 and start == 0:
            print("B(t) approximately follows N(0, t).")

    return bm

