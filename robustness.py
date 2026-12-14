"""
robustness.py

Robustness checks for the fits in fit_and_visualize_pdf.py (Schroedinger)
and fit_and_visualize_pdf_entropy.py (maximum entropy), both with a fixed
at A_FIXED:

  1. Repeated random 50/50 splits: each model is fitted on one half and
     scored on the other (negative log-likelihood per penalty). Reports
     the spread of the fitted Schroedinger parameters across splits and
     the held-out fit of both models.
  2. Reconstruction check: the Schroedinger model refitted only on the
     penalties whose endpoint was recorded at the goal plane, i.e.,
     excluding the saved shots whose crossing point was reconstructed.

Results of the splits are saved to robustness_splits.csv.
"""
import json
import time
import numpy as np
from scipy.optimize import minimize

import fit_and_visualize_pdf as S
import fit_and_visualize_pdf_entropy as E

N_SPLITS = 20
SEED = 0
NM = {'xatol': 1e-4, 'fatol': 1e-2}


def fit_S(data, start):
    """Two-stage Nelder-Mead, as in fit_and_visualize_pdf.fit_and_report."""
    r = minimize(S.nll_joint, start, args=(data,), method='Nelder-Mead',
                 options={**NM, 'maxiter': 600, 'maxfev': 800})
    r = minimize(S.nll_joint, r.x, args=(data,), method='Nelder-Mead',
                 options={**NM, 'maxiter': 300, 'maxfev': 400})
    return r.x


def fit_E(data, start):
    """Two-stage bounded Nelder-Mead, as in the entropy script."""
    b = [E.B_BOUNDS, E.B_BOUNDS, E.X0_BOUNDS, E.Z0_BOUNDS]
    r = minimize(E.nll_joint, start, args=(data,), method='Nelder-Mead', bounds=b,
                 options={**NM, 'maxiter': 600, 'maxfev': 800})
    r = minimize(E.nll_joint, r.x, args=(data,), method='Nelder-Mead', bounds=b,
                 options={**NM, 'maxiter': 300, 'maxfev': 400})
    return r.x


def one_split(args):
    k, data, th_S, th_E = args
    rng = np.random.default_rng(SEED + k)
    idx = rng.permutation(len(data))
    tr, te = data[idx[:len(data) // 2]], data[idx[len(data) // 2:]]
    pS = fit_S(tr, th_S)
    pE = fit_E(tr, th_E)
    return [k, *pS,
            S.nll_joint(pS, tr) / len(tr), S.nll_joint(pS, te) / len(te),
            E.nll_joint(pE, tr) / len(tr), E.nll_joint(pE, te) / len(te)]


if __name__ == '__main__':
    data = np.load('data_xz.npy')

    # full-data optima, used as starting points for every split
    th_S = fit_S(data, (2.56, 64.5, 0.0, 1.05))
    th_E = fit_E(data, (0.5, 0.5, 0.0, 1.05))
    print('full data, Schroedinger:', np.round(th_S, 4), flush=True)

    # 1. repeated 50/50 splits
    rows, t0 = [], time.time()
    for k in range(N_SPLITS):
        rows.append(one_split((k, data, th_S, th_E)))
        print(f'  split {k + 1}/{N_SPLITS} done ({time.time() - t0:.0f} s)', flush=True)
    R = np.array(rows)
    cols = 'split,bx,bz,x0,z0,S_train,S_test,E_train,E_test'
    np.savetxt('robustness_splits.csv', R, delimiter=',', header=cols, comments='',
               fmt=['%d'] + ['%.6f'] * 8)

    def summ(v):
        return f'median {np.median(v):.4f}, range [{v.min():.4f}, {v.max():.4f}]'
    print(f'\n{N_SPLITS} random 50/50 splits (training-half fits):')
    for j, name in enumerate(['bx', 'bz', 'x0', 'z0'], start=1):
        print(f'  {name}: {summ(R[:, j])}')
    print('Negative log-likelihood per penalty:')
    print(f'  Schroedinger  train: {summ(R[:, 5])}')
    print(f'  Schroedinger  test : {summ(R[:, 6])}')
    print(f'  Max-entropy   train: {summ(R[:, 7])}')
    print(f'  Max-entropy   test : {summ(R[:, 8])}')
    print(f'  Schroedinger better on held-out half in {(R[:, 6] < R[:, 8]).sum()}/{N_SPLITS} splits')

    # 2. reconstruction check: goal-plane endpoints only
    src = np.array(json.load(open('data_xz_meta.json'))['source'])
    gp = data[src == 'goal_plane']
    th_gp = fit_S(gp, th_S)
    print(f'\nGoal-plane endpoints only (n = {len(gp)}, reconstructed shots excluded):')
    print('  Schroedinger:', np.round(th_gp, 4),
          f'NLL per penalty {S.nll_joint(th_gp, gp) / len(gp):.4f}')
