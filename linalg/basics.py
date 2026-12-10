import numpy as np


def proj(a: np.array, b: np.array):
    '''
    Project vector a on b
        Source of math: https://en.wikipedia.org/wiki/Gram–Schmidt_process
    '''
    return (a @ b) / (b @ b) * b


def normalize(A, tol = 1e-6):
    '''
    Normalize a matrix to have unit columns
    '''
    norm = np.linalg.norm(A, axis=0, keepdims=True)
    norm = np.where(norm > tol, norm, 1)
    
    return A / norm


def gram_schmidt(V: np.array):
    '''
    Resulting matrix has orthogonal columns using Gram-Schmidt process
    If matrix is n x m and n < m, then at least m - n columns are 0.
        Source: https://en.wikipedia.org/wiki/Gram–Schmidt_process
    '''
    m, n = V.shape
    U = np.zeros((n, m), dtype=float)

    for c in range(n):

        v = V[:, c].astype(float)

        for i in range(c):

            v -= proj(V[:, c], U[i])

        U[c] = v

    return U.T