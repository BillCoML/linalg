import numpy as np

from basics import (
    proj, 
    normalize,
    gram_schmidt
)

def QR(V, tol: float = 1e-12):
    '''
    Q is orthonormal, R is upper triangular.
    '''
    U = gram_schmidt(V)

    # Drop zero (or near-zero) columns using a scale-aware norm threshold
    col_norms = np.linalg.norm(U, axis=0)
    scale = max(np.linalg.norm(V, axis=0).max(initial=0.0), 1.0)
    U_non_zero = U[:, col_norms > tol * scale]

    #Normalize
    Q = normalize(U_non_zero)
    R = Q.T @ V
    R = np.where(R > tol, R, 0)

    return Q, R