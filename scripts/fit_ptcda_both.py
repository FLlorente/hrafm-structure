"""PTCDA image stack: old (LJ) against new (DFT density) force model, same fitting code. The slice step is unknown and stays free."""
import json, time, warnings
import numpy as np
from scipy.optimize import least_squares
import simfit as S, fit_types as F, fit_ptcda as P
from fdbm import FDBM
from fit_raw import jacobian
warnings.filterwarnings("ignore")
h = np.arange(len(P.A))[::-1].astype(float); BASE = ["k", "z0", "step", "x", "y", "ang", "tx", "ty", "ddx", "ddy"]
LO, HI, SC = [.03, 2.5, .003, 85, 92, -400, -8, -8, -60, -60], [2., 4.8, .3, 115, 118, 400, 8, 8, 60, 60], [.1, .1, .01, 1, 1, 2, 1, 1, 5, 5]


class LJ:
    names, x0, lo, hi, sc = ["qf", "rCO", "rO"], [.1, 0, 0], [-6, -1.2, -1.2], [6, .6, .6], [1, .05, .05]
    def __init__(self): self.sim = S.Simulator(amp=1.0)
    def __call__(self, k, tilt, e):
        r = P.TY[:, 0].copy(); r[P.GROUPS["C(=O)"]] += e[1]; r[P.GROUPS["O"]] += e[2]; A = np.zeros((len(r), 4)); A[:, 0] = r + F.Opar[0]; A[:, 1] = np.sqrt(P.TY[:, 1] * F.Opar[1]); A[:, 2] = -F.S_ALPHA
        return self.sim(P.X, P.Z, P.q, k, e[0], tilt, REAs=A.astype(np.float32))


class DENS:
    names, x0, lo, hi, sc = ["lnA", "es"], [0, 1], [-2.5, -2], [2, 4], [.1, .2]
    def __init__(self): ab = json.load(open(S.ROOT + "/results/fdbm_AB.json")); self.A, self.B, self.sim = ab["A"], ab["B"], FDBM("PTCDA")
    def __call__(self, k, tilt, e): return self.sim(k, self.A * np.exp(e[0]), self.B, tilt, e[1])


def resid(m, p):
    B = S.render(m.sim, m(p[0], tuple(p[6:8]), p[10:]), p[1] + p[2] * h, (P.h, P.w), P.PX, p[3:6], p[8:10], filt=False, zref=p[1]); out = []
    for b, y in zip(B, P.Y): b = (b[P.W] - b[P.W].mean()) / (b[P.W].std() + 1e-9); out.append(y[P.W] - (b * y[P.W]).mean() * b)
    return out


corr = lambda r: np.sqrt(np.clip([1 - np.mean(v**2) for v in r], 0, 1))
if __name__ == "__main__":
    print("noise ceiling", np.mean(P.ceil).round(3)); res = {}; t = time.time()
    for mn, M in (("LJ", LJ), ("density", DENS)):
        m = M(); e0 = np.array(m.x0, float); c = []
        for k in (.15, .5):
            for z0 in (2.8, 3.1, 3.4, 3.7):
                for st in (.025, .06):
                    for a in range(0, 180, 10): p = np.r_[k, z0, st, 97, 105, a, 0, 0, 0, 0, e0]; c.append((corr(resid(m, p)).mean(), p))
        c.sort(key=lambda q: -q[0]); st = []
        for _, p in c:
            if all(abs(p[1] - o[1]) + abs(p[5] - o[5]) / 20 + abs(p[2] - o[2]) * 10 > .3 for o in st): st.append(p)
            if len(st) == 4: break
        for nf in (1 if mn == "LJ" else 0, len(e0)):
            l, u, sc = np.r_[LO, m.lo[:nf]], np.r_[HI, m.hi[:nf]], np.r_[SC, m.sc[:nf]]; full = lambda v: np.r_[v, e0[nf:]]; f = lambda v: np.concatenate([r[::2] for r in resid(m, full(v))]); best = None
            for p in st:
                r = least_squares(f, np.clip(p[:10 + nf], l + 1e-6, u - 1e-6), jac=lambda v: jacobian(f, v, l, u, sc), bounds=(l, u), x_scale=sc, max_nfev=15)
                if best is None or r.cost < best.cost: best = r
            p = full(best.x); q = corr(resid(m, p)); res[f"{mn} free{nf}"] = dict(p=p.tolist(), corr=q.tolist())
            print(f"[{time.time() - t:4.0f}s] {mn:8s} free{nf} corr {q.mean():.4f}", {a: round(float(b), 3) for a, b in zip(BASE + m.names, p)}, "\n      ", q.round(2).tolist(), flush=True); json.dump(res, open(S.ROOT + "/results/fit_ptcda_both.json", "w"), indent=1)
