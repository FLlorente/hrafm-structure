"""With the height-scale fix in place, compare: no atom-type correction / types differ in height / types differ in repulsion."""
import json, numpy as np
from scipy.optimize import least_squares
import simfit as S, fit_toat as T, fit_types as F
n = [len(np.zeros(m.sum())[::3]) for m in F.W]; p0 = np.array(json.load(open(S.ROOT + "/results/fit_toat_zscale.json"))["1.0"]["p"]); res = {}; sim = S.Simulator(amp=1.0); IM = {}


def ims(v, mode, e):
    p = np.r_[v[:11], v[11:11 + e]]; return S.render(sim, F.volume(sim, p, mode), p[2] + v[-1] * (T.zl - T.zmin), (T.h, T.w), p[6], p[3:6], p[9:11], zref=p[2])


def resid(v, mode, e):
    out = []
    for b, y, m in zip(ims(v, mode, e), F.Y, F.W): b = (b[m] - b[m].mean()) / (b[m].std() + 1e-9); out.append((y[m] - (b * y[m]).mean() * b)[::3])
    return np.concatenate(out)


for mode, e in [("none", 0), ("height", 3), ("radius", 3)]:
    l, u, sc = np.r_[F.lo, [-1.2] * e, .15], np.r_[F.hi, [.6] * e, 1.5], np.r_[F.sc, [.05] * e, .1]; l[9:11], u[9:11] = -40, 40; best = None
    for k in (.3, .64):
        x0 = np.r_[p0[:11], p0[11:14][:e], p0[-1]]; x0[0] = k
        r = least_squares(lambda v: resid(v, mode, e), np.clip(x0, l + 1e-6, u - 1e-6), bounds=(l, u), x_scale=sc, diff_step=2e-3, max_nfev=40)
        if best is None or r.cost < best.cost: best = r
    c = F.score(best.fun, n); IM[mode] = ims(best.x, mode, e); res[mode] = dict(p=best.x.tolist(), corr=c.tolist())
    print(f"{mode:7s} mean corr {c.mean():.4f} k {best.x[0]:.3f} zscale {best.x[-1]:.3f}", {a: round(float(b), 3) for a, b in zip(F.GROUPS, best.x[11:11 + e])}, flush=True)
print("height-model image vs repulsion-model image, mean corr %.4f" % np.mean([S.corr(a, b, m) for a, b, m in zip(IM["height"], IM["radius"], F.W)]))
json.dump(res, open(S.ROOT + "/results/fit_toat_confounding.json", "w"))
