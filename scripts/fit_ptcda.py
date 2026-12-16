"""PTCDA: fit pose, height and tip, and test whether atom-type corrections learned on TOAT transfer. Neighbouring blobs masked."""
import json, time
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
import simfit as S, fit_types as F

A, _, _ = S.load("PTCDA"); A = A[:13]; X, Z, q = S.molecule("PTCDA"); PX = 25 / 201; h, w = A.shape[1:]   # slices 13-14 step back out
D = np.linalg.norm(X[:, None] - X[None], axis=-1); O = np.where(Z == 8)[0]; C = np.where(Z == 6)[0]; H = np.where(Z == 1)[0]
carb = np.array([i for i in C if D[i, O].min() < 1.45]); GROUPS = {"C(=O)": carb, "O": O}
TY = np.array([[F.FF[int(i) - 1][0], F.FF[int(i) - 1][1]] for i in Z])
yy, xx = np.mgrid[:h, :w]
W = (np.hypot(xx - 100, yy - 105) * PX < 8.5) & (xx > 27) & (np.hypot(xx - 127, yy - 37) * PX > 3.2) & (np.hypot(xx - 73, yy - 173) * PX > 3.2)
G = np.array([ndi.gaussian_filter(a, 1.0) for a in A]); Y = np.array([(g - g[W].mean()) / g[W].std() for g in G])
bg = (np.hypot(xx - 100, yy - 105) * PX > 11) & (xx > 35)          # noise after the same smoothing -> best reachable correlation
ceil = np.array([np.sqrt(max(0, 1 - g[bg].var() / g[W].var())) for g in G])
names = ["k", "qf", "z0", "x", "y", "ang", "dz", "tx", "ty", "ddx", "ddy", "C(=O)", "O"]
lo = np.array([.1, -6, 2.6, 90, 95, 60, .01, -10, -10, -25, -25, -1.2, -1.2]); hi = np.array([.8, 6, 4.4, 110, 115, 130, .25, 10, 10, 25, 25, .6, .6])
sc = np.array([.1, 1, .1, 1, 1, 3, .02, 1, 1, 5, 5, .05, .05])


def images(sim, p):
    R = TY[:, 0].copy()
    for v, ix in zip(p[11:], GROUPS.values()): R[ix] += v
    REA = np.zeros((len(Z), 4)); REA[:, 0] = R + F.Opar[0]; REA[:, 1] = np.sqrt(TY[:, 1] * F.Opar[1]); REA[:, 2] = -F.S_ALPHA
    V = sim(X, Z, q, p[0], p[1], (p[7], p[8]), REAs=REA.astype(np.float32))
    return S.render(sim, V, p[2] + p[6] * np.arange(len(A))[::-1], (h, w), PX, p[3:6], p[9:11], filt=False, zref=p[2])


def resid(sim, p):
    out = []
    for b, y in zip(images(sim, p), Y): b = (b[W] - b[W].mean()) / (b[W].std() + 1e-9); out.append((y[W] - (b * y[W]).mean() * b)[::2])
    return np.concatenate(out)


if __name__ == "__main__":
    sim = S.Simulator(amp=1.0); m = len(Y[0][W][::2]); t = json.load(open(S.ROOT + "/results/fit_toat_types.json"))["radius"]["p"]; res = {}
    print("best reachable corr per slice (noise ceiling)", ceil.round(3).tolist())
    for mode, e, free in [("no correction", [0, 0], False), ("from TOAT", t[12:14], False), ("free", t[12:14], True)]:
        best = None; nf = 13 if free else 11
        for ang in (80, 95, 110):
            for z0 in (3.0, 3.4):
                x0 = np.r_[.5, .5, z0, 100, 105, ang, .08, 0, 0, 0, 0, e]; full = lambda v: np.r_[v, x0[nf:]]
                r = least_squares(lambda v: resid(sim, full(v)), x0[:nf], bounds=(lo[:nf], hi[:nf]), x_scale=sc[:nf], diff_step=2e-3, max_nfev=30)
                if best is None or r.cost < best[0].cost: best = (r, full(r.x))
        c = F.score(best[0].fun, [m] * len(A)); res[mode] = dict(p=best[1].tolist(), corr=c.tolist())
        print(f"{mode:14s} mean corr {c.mean():.4f}", {a: round(float(b), 3) for a, b in zip(names, best[1])}); print("       per slice", c.round(2).tolist(), flush=True)
    json.dump(res, open(S.ROOT + "/results/fit_ptcda.json", "w"))
