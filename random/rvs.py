'''
Random Value Samples.
'''

import numpy as np

def mvn_rvs(mu: np.array, cov: np.array, size: int = 1):
    '''Generate Multivariate Gaussian using Standard Normal generator.'''
    A = np.linalg.cholesky(cov)
    n = cov.shape[0]
    X = np.random.normal(size = (n, size))
    return (mu.reshape(n, 1) + A @ X).squeeze()