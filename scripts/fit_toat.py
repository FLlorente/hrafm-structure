"""Joint fit of tip, height and pose to the measured TOAT stack. Score = mean per-slice correlation inside the molecule region."""
import json, sys, time
import numpy as np
from scipy.optimize import differential_evolution, minimize
import simfit as S
A, M, zl = S.load("TOAT"); X, Z, q = S.molecule("TOAT"); zmin = zl.min(); h, w = A.shape[1:]
yy, xx = np.mgrid[:h, :w]; ROI = np.hypot(xx - 105, yy - 92) < 85
names = ["k", "qf", "z0", "x", "y", "ang", "px", "tx", "ty", "ddx", "ddy"]
bounds = [(0.08, 1.2), (-5, 5), (2.8, 4.4), (95, 120), (82, 105), (0, 120), (0.078, 0.102), (-8, 8), (-8, 8), (-25, 25), (-25, 25)]


def model(sim, p):
    k, qf, z0, x, y, ang, px, tx, ty, ddx, ddy = p
    return S.render(sim, sim(X, Z, q, k, qf, (tx, ty)), z0 + zl - zmin, (h, w), px, (x, y, ang), (ddx, ddy), zref=z0)


def scores(sim, p): B = model(sim, p); return np.array([S.corr(A[i], B[i], M[i] & ROI) for i in range(len(A))])


if __name__ == "__main__":
    for amp in [float(a) for a in (sys.argv[1:] or ["1.0"])]:
        sim = S.Simulator(amp=amp); f = lambda p: 1 - scores(sim, p).mean(); t = time.time()
        r = differential_evolution(f, bounds, popsize=8, maxiter=60, seed=0, tol=1e-6, polish=False)
        r = minimize(f, r.x, method="Nelder-Mead", options=dict(maxfev=900, xatol=1e-4, fatol=1e-6, adaptive=True))
        sc = scores(sim, r.x); print(f"amp {amp} mean corr {sc.mean():.4f} ({time.time()-t:.0f}s)", {n: round(float(v), 4) for n, v in zip(names, r.x)})
        print("   per slice", dict(zip(zl.tolist(), sc.round(3).tolist())), flush=True)
        json.dump(dict(amp=amp, p=r.x.tolist(), scores=sc.tolist()), open(f"{S.ROOT}/results/fit_toat_amp{amp}.json", "w"))
