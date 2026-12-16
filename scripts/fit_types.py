"""TOAT: can per-atom-type HEIGHT or per-atom-type REPULSION explain the measured contrast? Bounded least squares, multi-start."""
import json, sys, time
import numpy as np
from scipy.optimize import least_squares
from ppafm import common, io
import ppafm, os
import simfit as S, fit_toat as T

X, Z, q = T.X, T.Z, T.q; D = np.linalg.norm(X[:, None] - X[None], axis=-1)
O, N = np.where(Z == 8)[0], np.where(Z == 7)[0]
carb = np.array([i for i in np.where(Z == 6)[0] if D[i, O].min() < 1.35])
H = np.where(Z == 1)[0]; GROUPS = {"N": N, "C(=O)": carb, "O": O}                # reference = benzene carbons
FF = common.loadSpecies(os.path.join(os.path.dirname(ppafm.__file__), "defaults", "atomtypes.ini"))
TY = np.array([[FF[int(i) - 1][0], FF[int(i) - 1][1]] for i in Z]); Opar = (FF[7][0], FF[7][1])
W = np.array([(T.M[i] & T.ROI) for i in range(len(T.A))])
Y = np.array([(a - a[m].mean()) / a[m].std() for a, m in zip(T.A, W)])
base = ["k", "qf", "z0", "x", "y", "ang", "px", "tx", "ty", "ddx", "ddy"]
lo = np.array([.1, -6, 2.6, 95, 82, 40, .08, -8, -8, -25, -25.]); hi = np.array([.8, 6, 4.6, 118, 105, 80, .105, 8, 8, 25, 25.])
sc = np.array([.1, 1, .1, 1, 1, 2, .003, 1, 1, 5, 5.])


def volume(sim, p, mode):
    e = p[11:]; Xs, R = X.copy(), TY[:, 0].copy()
    for v, ix in zip(e, GROUPS.values()):
        if mode == "height": Xs[ix, 2] += v
        if mode == "radius": R[ix] += v
    REA = np.zeros((len(Z), 4)); REA[:, 0] = R + Opar[0]; REA[:, 1] = np.sqrt(TY[:, 1] * Opar[1]); REA[:, 2] = -S_ALPHA
    return sim(Xs, Z, q, p[0], p[1], (p[7], p[8]), REAs=REA.astype(np.float32))


S_ALPHA = 1.8   # only used by Morse; LJ ignores it


def resid(sim, p, mode):
    B = S.render(sim, volume(sim, p, mode), p[2] + T.zl - T.zmin, (T.h, T.w), p[6], p[3:6], p[9:11], zref=p[2]); out = []
    for b, y, m in zip(B, Y, W):
        b = (b[m] - b[m].mean()) / (b[m].std() + 1e-9); out.append((y[m] - (b * y[m]).mean() * b)[::3])
    return np.concatenate(out)


def score(r, n): return np.sqrt(np.clip(1 - np.array([np.mean(v**2) for v in np.split(r, np.cumsum(n)[:-1])]), 0, 1))


if __name__ == "__main__":
    sim = S.Simulator(amp=1.0); n = [len(np.zeros(m.sum())[::3]) for m in W]; p0 = json.load(open(S.ROOT + "/results/fit_toat_amp1.0.json"))["p"]; res = {}
    for mode, extra in [("none", 0), ("height", 3), ("radius", 3)]:
        best = None
        for k in (.2, .5):
            for z0 in (3.0, 3.4):
                x0 = np.r_[k, 1.0, z0, p0[3:], np.full(extra, -.05)]; l, u, s = np.r_[lo, np.full(extra, -1.2)], np.r_[hi, np.full(extra, .6)], np.r_[sc, np.full(extra, .05)]
                r = least_squares(lambda p: resid(sim, p, mode), np.clip(x0, l + 1e-6, u - 1e-6), bounds=(l, u), x_scale=s, diff_step=2e-3, max_nfev=40)
                if best is None or r.cost < best.cost: best = r
        c = score(best.fun, n); res[mode] = dict(p=best.x.tolist(), corr=c.tolist())
        print(f"{mode:7s} mean corr {c.mean():.4f}", {a: round(float(b), 3) for a, b in zip(base + list(GROUPS), best.x)}); print("        per slice", c.round(3).tolist(), flush=True)
    json.dump(res, open(S.ROOT + "/results/fit_toat_types.json", "w"))
