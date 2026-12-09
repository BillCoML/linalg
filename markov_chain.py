'''
Markov Chain is a rich topic, generally divided into 2 types:

    1. Discrete Time (DTMC)
    2. Continuous Time (CTMC)
'''

import numpy as np

#. Stationary Distribution for Discrete
def mc_stationary_discrete(P: np.array, max_iter: int = None):
    '''
    Find stationary distribution in DTMC

    This function can perform either iterative (P^n) if n is set to be any value >= 0.
        Where a very large n is needed to obtain stationary.
        ** We can add Spectral Decomposition for super fast solve, but may have edge cases.

    or Directly calculate stationary distribution (default with n None) by solving system of linear equations. 
    '''

    if max_iter is None:
        n = len(P)
        A = P.T - np.eye(n)
        b = np.zeros(n)
        A[-1, :] = 1
        b[-1] = 1
        pi = np.linalg.solve(A, b)

    else:
        if max_iter is not int and max_iter < 0:
            raise Exception('max iter needs to be a positive integer.')
        pi = P
        for _ in range(max_iter): pi = P @ pi
        pi = pi[0]

    return pi



#. Stationary Distribution for Continuous
def mc_stationary_continuous(Q: np.array):
    '''pi @ Q = 0 <==> pi @ P(t) = pi for all t'''
    n = len(Q)
    b = np.zeros(n)
    A = Q.T.copy()
    A[-1, :] = 1
    b[-1] = 1
    pi = np.linalg.solve(A, b)
    return pi


    
#. Check if a Markov Chain is reversible (both CTMC and DTMC)
def is_reversible(P: np.array, discrete = True, atol = 1e-8):
    '''
    Using detailed balance to check for reversibility
    '''

    #Find stationary distribution
    if discrete:
        pi = mc_stationary_discrete(P)
    else:
        pi = mc_stationary_continuous(P)

    n = len(P)

    for i in range(n):
        for j in range(i + 1, n):

            if not np.isclose(P[i, j] * pi[i], P[j, i] * pi[j], atol=atol):
                return False

    return True

#. Metropolis-Hastings using Detailed Balance in DTMC





