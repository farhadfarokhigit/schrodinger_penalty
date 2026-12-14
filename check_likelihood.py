"""
check_likelihood.py

Checks on the maximum-likelihood fit of fit_and_visualize_pdf.py
(with a fixed at A_FIXED):

  1. Multi-start: refits from random initial points spread over a wide
     box and reports whether they all reach the same optimum.
  2. Shape: one-dimensional slices of the negative log-likelihood
     through the optimum along each parameter (others held fixed), and
     a finite-difference Hessian with step sizes matched to each
     parameter's scale.

Writes the slices to fig_likelihood_slices.pdf.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize

from fit_and_visualize_pdf import nll_joint

NAMES = ['bx', 'bz', 'x0', 'z0']
N_STARTS = 10
LOW = np.array([0.5, 5.0, -0.3, 0.2])    # box for random starts
HIGH = np.array([6.0, 80.0, 0.3, 2.0])


def fit_from(start, data_xz):
    """Same two-stage Nelder-Mead as fit_and_report."""
    res = minimize(nll_joint, start, args=(data_xz,), method='Nelder-Mead',
                   options={'xatol': 1e-4, 'fatol': 1e-2, 'maxiter': 600, 'maxfev': 800})
    res = minimize(nll_joint, res.x, args=(data_xz,), method='Nelder-Mead',
                   options={'xatol': 1e-4, 'fatol': 1e-2, 'maxiter': 300, 'maxfev': 400})
    return res.x, res.fun


def hessian(th, data_xz, h):
    f0 = nll_joint(th, data_xz)
    H = np.zeros((4, 4))
    for i in range(4):
        for j in range(i, 4):
            ei = np.zeros(4); ei[i] = h[i]
            ej = np.zeros(4); ej[j] = h[j]
            if i == j:
                H[i, i] = (nll_joint(th + ei, data_xz) - 2 * f0
                           + nll_joint(th - ei, data_xz)) / h[i]**2
            else:
                H[i, j] = H[j, i] = (
                    nll_joint(th + ei + ej, data_xz) - nll_joint(th + ei - ej, data_xz)
                    - nll_joint(th - ei + ej, data_xz) + nll_joint(th - ei - ej, data_xz)
                ) / (4 * h[i] * h[j])
    return H


if __name__ == '__main__':
    data_xz = np.load('data_xz.npy')
    rng = np.random.default_rng(0)

    # 1. multi-start
    print(f'Multi-start ({N_STARTS} random starts):')
    results = []
    for k in range(N_STARTS):
        start = LOW + (HIGH - LOW) * rng.random(4)
        th, f = fit_from(start, data_xz)
        results.append((f, th))
        print(f'  start {np.round(start, 3)} -> {np.round(th, 4)}, -log L = {f:.2f}')
    results.sort(key=lambda r: r[0])
    f_best, th_best = results[0]
    fs = np.array([r[0] for r in results])
    print(f'  best -log L = {f_best:.2f}; spread over starts = {fs.max() - fs.min():.2f}')

    # 2a. Hessian with per-parameter step sizes
    h = np.array([0.02, 0.5, 2e-5, 0.005])
    H = hessian(th_best, data_xz, h)
    ev = np.linalg.eigvalsh(H)
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    print('Hessian eigenvalues:', np.array2string(ev, precision=3))
    print('Standard errors:', dict(zip(NAMES, np.round(se, 5))))

    # 2b. one-dimensional slices through the optimum
    spans = [1.0, 10.0, 0.002, 0.3]   # half-width of each slice
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.2), layout='constrained')
    for i, ax in enumerate(axs):
        grid = th_best[i] + np.linspace(-spans[i], spans[i], 21)
        vals = []
        for g in grid:
            p = th_best.copy(); p[i] = g
            vals.append(nll_joint(p, data_xz) - f_best)
        ax.plot(grid, vals, 'o-', ms=3)
        ax.axvline(th_best[i], color='gray', lw=0.8, ls='--')
        ax.set_xlabel(NAMES[i]); ax.set_title(f'slice along {NAMES[i]}')
    axs[0].set_ylabel(r'$-\log L - (-\log L)_{\min}$')
    plt.savefig('fig_likelihood_slices.pdf')
    print('saved fig_likelihood_slices.pdf')
