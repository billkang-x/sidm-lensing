"""Exact positive-source / finite-gain profiling at a fixed finite lens state.

The 316 columns are complete current-state pixel and knot predictions. Their
real source coefficients share one complex scalar gain in each registered
gain/fold cell, so Re(A^H W A), complex A^H W y and y^H W y are sufficient.
This never interpolates reference and endpoint visibility matrices.
"""
import numpy as np

from phase3_c3_exact_finite_gain_inference_v2 import fit, likelihood


class Moments:
    def __init__(self, cells):
        if not isinstance(cells, (int, np.integer)) or cells <= 0:
            raise ValueError('Positive number of registered cells required')
        self.G = np.zeros((cells, 316, 316))
        self.h = np.zeros((cells, 316), complex)
        self.c = np.zeros(cells)
        self.counts = np.zeros(cells, np.int64)
        self.weight_sum = np.zeros(cells)

    def add(self, A, y, weight, cell):
        A, y, weight, cell = map(np.asarray, (A, y, weight, cell))
        n = len(y)
        if A.shape != (n, 316) or y.shape != (n,) or weight.shape != (n,) or cell.shape != (n,):
            raise ValueError('Finite state requires aligned 316-column rows')
        if (not np.issubdtype(cell.dtype, np.integer) or np.any(cell < 0)
                or np.any(cell >= len(self.c)) or np.any(weight <= 0)
                or not all(np.isfinite(x).all() for x in (A, y, weight))):
            raise ValueError('Invalid visibility, weight or gain/fold registration')
        for index in np.unique(cell):
            take = cell == index
            a, w, observed = A[take], weight[take], y[take]
            self.G[index] += np.real(a.conj().T @ (w[:, None]*a))
            self.h[index] += a.conj().T @ (w*observed)
            self.c[index] += np.dot(w, abs(observed)**2)
        self.counts += np.bincount(cell, minlength=len(self.c))
        self.weight_sum += np.bincount(cell, weights=weight, minlength=len(self.c))

    def merge(self, other):
        if self.G.shape != other.G.shape:
            raise ValueError('Different finite-state cell layouts')
        for key in ('G', 'h', 'c', 'counts', 'weight_sum'):
            getattr(self, key)[:] += getattr(other, key)

    def save(self, path, **metadata):
        np.savez_compressed(path, **{k: getattr(self, k) for k in
            ('G', 'h', 'c', 'counts', 'weight_sum')}, **metadata)


def profile(moments, Dgroup, prior, initial, training_fold=None,
            initial_gain=None, gain_sigma=.05, maxiter=200):
    Dgroup, prior, initial = map(np.asarray, (Dgroup, prior, initial))
    if (len(moments.c) != 2*len(Dgroup) or prior.shape != (316, 316)
            or initial.shape != (316,) or np.any(initial < 0)):
        raise ValueError('Finite profile input shape or positive-source mismatch')
    if training_fold not in (None, 0, 1):
        raise ValueError('Registered whole-UV-group fold required')
    ids = np.arange(len(moments.c))
    active = moments.counts > 0
    use = active if training_fold is None else active & (ids % 2 == training_fold)
    if not np.any(use):
        raise ValueError('No training rows')
    answer = fit(Dgroup[ids[use]//2], moments.G[use], moments.h[use],
        moments.c[use], prior, initial, gain_sigma=gain_sigma,
        initial_gain=initial_gain, maxiter=maxiter)
    theta, gain = answer['source_and_knot'], answer['gain']
    # Evaluation has no optimizer call and no second copy of the prior.
    answer['data_Q_by_fold'] = []
    for fold in (0, 1):
        take = active & (ids % 2 == fold)
        value, _ = likelihood(theta, gain, Dgroup[ids[take]//2],
            moments.G[take], moments.h[take], moments.c[take])
        answer['data_Q_by_fold'].append(value)
    answer['training_fold'] = training_fold
    answer['fold_rows'] = [int(moments.counts[f::2].sum()) for f in (0, 1)]
    answer['finite_lens_state_fixed'] = True
    answer['structure_amplitude_optimized'] = False
    return answer


def direct_objective_gradient(A, y, weight, Drow, theta, gain, prior,
                              gain_sigma=.05):
    """Independent raw complex-row score, with residual = model - data."""
    multiplier = np.exp(Drow @ gain)
    Jsource = multiplier[:, None]*A
    prediction = Jsource @ theta
    residual = prediction-y
    Jgain = prediction[:, None]*Drow
    data_Q = float(np.dot(weight, abs(residual)**2))
    gradient = 2*np.r_[np.real(Jsource.conj().T @ (weight*residual)),
        np.real(Jgain.conj().T @ (weight*residual))]
    gradient[:316] += 2*prior @ theta
    gradient[316:] += 2*gain/gain_sigma**2
    prior_Q = float(theta @ prior @ theta + gain @ gain/gain_sigma**2)
    return data_Q+prior_Q, gradient, prediction, data_Q
