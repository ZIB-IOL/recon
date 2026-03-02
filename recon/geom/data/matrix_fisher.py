from __future__ import annotations

import numpy as np
from scipy.optimize import newton
from scipy.stats import special_ortho_group


def sample_matrix_fisher(F, n_samples: int = 1, max_iter: int = int(1e6)):
    """Rejection-sample from Matrix-Fisher distribution exp(tr(F^T R))."""
    F = np.asarray(F, dtype=np.float64)
    samples = []
    _U, s, _Vt = np.linalg.svd(F)
    c_max = float(np.exp(np.sum(s)))
    iter_count = 0
    while len(samples) < n_samples and iter_count < max_iter:
        R_candidate = special_ortho_group.rvs(3)
        density = float(np.exp(np.trace(F.T @ R_candidate)))
        if np.random.rand() < density / c_max:
            samples.append(R_candidate)
        iter_count += 1
    return np.array(samples)


def matrix_fisher_mode(F):
    """Mode rotation for Matrix-Fisher distribution."""
    U, _s, Vt = np.linalg.svd(F)
    UVt = U @ Vt
    sign = np.linalg.det(UVt)
    D = np.diag([1, 1, sign])
    return U @ D @ Vt


def create_axis_aligned_F(axis: str = "z", main_s: float = 20.0, other_s: float = 1.0):
    if axis == "x":
        return np.diag([main_s, other_s, other_s])
    if axis == "y":
        return np.diag([other_s, main_s, other_s])
    if axis == "z":
        return np.diag([other_s, other_s, main_s])
    raise ValueError("Axis must be 'x', 'y', or 'z'")


def _A(s):
    if np.abs(s) < 1e-6:
        return s / 3.0
    return 1 / np.tanh(s) - 1 / s


def _inv_A(r_target, s_init=1.0):
    def f(s):
        return _A(s) - r_target

    def fprime(s):
        if np.abs(s) < 1e-6:
            return 1 / 3.0
        return -1 / np.sinh(s) ** 2 + 1 / s**2

    return newton(f, s_init, fprime=fprime)


def estimate_matrix_fisher(rotations):
    """Moment-matching estimate of F and mode rotation."""
    rotations = np.asarray(rotations, dtype=np.float64)
    R_bar = np.mean(rotations, axis=0)
    U, r, Vt = np.linalg.svd(R_bar)
    UVt = U @ Vt
    mode_det = np.linalg.det(UVt)
    D = np.diag([1, 1, mode_det])
    R_mode = U @ D @ Vt

    s_est = np.zeros(3)
    for i in range(3):
        init_guess = 1.0 if r[i] < 0.8 else 10.0
        s_est[i] = _inv_A(r[i], s_init=init_guess)
    F_est = U @ np.diag(s_est) @ Vt
    return F_est, R_mode

