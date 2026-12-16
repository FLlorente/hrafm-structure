"""Fit raw TOAT frequency shifts (Hz). Only a constant background per slice is free; contrast and height steps are not rescaled.
Heights: the instrument label, or the height measured from the tunnelling current (altimeter.py)."""
import json, sys, time, warnings
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
import simfit as S, rawdata as R
from fdbm import FDBM
warnings.filterwarnings("ignore")
H = json.load(open(S.ROOT + "/results/height_TOAT_exp.json")); SER = R.series("TOAT_exp"); PX = 0.10022
Y = np.array([np.roll(np.nan_to_num(SER[k]["df"]), sh, (0, 1))[110:310, 105:305] for k, sh in zip(H["scans"], H["shift"])]); YS = np.array([ndi.gaussian_filter(y, 1.0) for y in Y])
yy, xx = np.mgrid[:200, :200]; C0 = ndi.center_of_mass(np.roll(-np.nan_to_num(SER[182]["I"]), (0, 0), (0, 1))[110:310, 105:305] > .008); W = np.hypot(yy - C0[0], xx - C0[1]) * PX < 8.5
LABEL, CURRENT = np.array(H["label"]) - H["label"][0], np.array(H["z"])
X, Z, q = S.molecule("TOAT")


def lj_types():
    import fit_types as F; return F


class LJ:
    """Old force model: Lennard-Jones + point charges; optional radius corrections for N, C(=O), O."""
    names, x0, lo, hi, sc = ["qf", "rN", "rCO", "rO"], [.1, 0, 0, 0], [-6, -1.2, -1.2, -1.2], [6, .6, .6, .6], [1, .05, .05, .05]
    def __init__(self, amp): self.sim = S.Simulator(amp=amp); self.F = lj_types()
    def __call__(self, k, tilt, e): return self.F.volume(self.sim, np.r_[k, e[0], np.zeros(5), tilt, 0, 0, e[1:]], "radius")


class DENS:
    """New force model: DFT densities; repulsion prefactor A (B fixed) and an electrostatics scale."""
    names, x0, lo, hi, sc = ["lnA", "es"], [0, 1], [-1.5, -2], [1.5, 4], [.1, .2]
    def __init__(self, amp, A=None, B=None): ab = json.load(open(S.ROOT + "/results/fdbm_AB.json")); self.A, self.B = A or ab["A"], B or ab["B"]; self.sim = FDBM("TOAT", amp=amp)
    def __call__(self, k, tilt, e): return self.sim(k, self.A * np.exp(e[0]), self.B, tilt, e[1])


BASE = ["k", "z0", "x", "y", "ang", "px", "tx", "ty"]; LO = [.05, 2.5, 80, 75, -400, .094, -6, -6]; HI = [2.0, 4.6, 120, 125, 400, .106, 6, 6]; SC = [.1, .1, 1, 1, 2, .002, 1, 1]


def images(model, p, h, s=1.0): return S.render(model.sim, model(p[0], tuple(p[6:8]), p[8:]), p[1] + s * h, (200, 200), p[5], p[2:5], filt=False, zref=p[1])


def resid(model, p, h, s=1.0):
    B = images(model, p, h, s); return [(lambda d: d - d.mean())(y[W] - b[W]) for y, b in zip(YS, B)]


def stats(model, p, h, s=1.0): B = images(model, p, h, s); return np.array([np.corrcoef(y[W], b[W])[0, 1] for y, b in zip(YS, B)]), np.array([np.std(y[W] - b[W]) for y, b in zip(YS, B)])


def jacobian(f, v, l, u, sc, e=.05):
    """Central differences with absolute steps (relative steps vanish for parameters at zero)."""
    J = []
    for i in range(len(v)): a, b = v.copy(), v.copy(); a[i], b[i] = max(v[i] - e * sc[i], l[i]), min(v[i] + e * sc[i], u[i]); J.append((f(b) - f(a)) / (b[i] - a[i]))
    return np.array(J).T


def fit(model, h, nfree, free_s=False, starts=None, nfev=15):
    """nfree: how many of the model's own parameters are free."""
    e0 = np.array(model.x0, float); l, u, sc = np.r_[LO, model.lo[:nfree]], np.r_[HI, model.hi[:nfree]], np.r_[SC, model.sc[:nfree]]
    if free_s: l, u, sc = np.r_[l, .1], np.r_[u, 1.6], np.r_[sc, .1]
    split = lambda v: (np.r_[v[:8 + nfree], e0[nfree:]], v[-1] if free_s else 1.0); s0 = .45 if free_s else 1.0
    if starts is None:
        c = []
        for k in (.25, .7):
            for z0 in (2.8, 3.0, 3.2, 3.4, 3.6):
                for a in range(0, 120, 10): p = np.r_[k, z0, C0[1], C0[0], a, PX, 0, 0, e0]; r, d = stats(model, p, h, s0); c.append((np.mean(d) - 3 * np.mean(r), p))
        c.sort(key=lambda t: t[0]); starts = []
        for _, p in c:
            if all(abs(p[1] - o[1]) + abs(p[4] - o[4]) / 20 > .35 for o in starts): starts.append(p)
            if len(starts) == 3: break
    best = None
    for i, p in enumerate(starts):
        v = np.r_[p[:8 + nfree], [s0] * free_s]; f = lambda v: np.concatenate([r[::3] for r in resid(model, split(v)[0], h, split(v)[1])])
        r = least_squares(f, np.clip(v, l + 1e-6, u - 1e-6), jac=lambda v: jacobian(f, v, l, u, sc), bounds=(l, u), x_scale=sc, max_nfev=nfev)
        if best is None or r.cost < best.cost: best = r
    p, s = split(best.x); c, d = stats(model, p, h, s); return dict(p=p.tolist(), s=float(s), corr=c.tolist(), rms=d.tolist())


if __name__ == "__main__":
    print("molecule signal SD per slice (Hz)", [round(float(y[W].std()), 2) for y in YS]); res = {}; t = time.time()
    for amp in [float(a) for a in (sys.argv[1:] or ["1.0"])]:
        for mn, M in (("LJ", LJ), ("density", DENS)):
            m = M(amp)
            n0 = 1 if mn == "LJ" else 0
            for hn, h, fs, nf in [("label", LABEL, False, n0), ("current", CURRENT, False, n0), ("current", CURRENT, False, len(m.names)), ("label", LABEL, True, n0)]:
                r = fit(m, h, nf, fs); key = f"{mn} amp{amp} {hn}{' free-scale' if fs else ''} free{nf}"; res[key] = r
                print(f"[{time.time() - t:4.0f}s] {key:40s} corr {np.mean(r['corr']):.4f} rms {np.mean(r['rms']):.2f} Hz s {r['s']:.2f}", {a: round(float(b), 3) for a, b in zip(BASE + m.names, r["p"])}, "\n       corr", np.round(r["corr"], 3).tolist(), flush=True)
                json.dump(res, open(f"{S.ROOT}/results/fit_raw_TOAT.json", "w"), indent=1)
