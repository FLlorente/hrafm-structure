"""Is the Lennard-Jones wall too hard? Fit TOAT with simulated height = z0 + s * (measured height). s = 1 means the model's height dependence is right."""
import json, numpy as np
from scipy.optimize import least_squares
import simfit as S, fit_toat as T, fit_types as F
n = [len(np.zeros(m.sum())[::3]) for m in F.W]; p0 = np.array(json.load(open(S.ROOT + "/results/fit_toat_types.json"))["radius"]["p"]); res = {}


def resid(sim, v):
    p, s = v[:-1], v[-1]; B = S.render(sim, F.volume(sim, p, "radius"), p[2] + s * (T.zl - T.zmin), (T.h, T.w), p[6], p[3:6], p[9:11], zref=p[2]); out = []
    for b, y, m in zip(B, F.Y, F.W): b = (b[m] - b[m].mean()) / (b[m].std() + 1e-9); out.append((y[m] - (b * y[m]).mean() * b)[::3])
    return np.concatenate(out)


l, u, sc = np.r_[F.lo, [-1.2] * 3, .15], np.r_[F.hi, [.6] * 3, 1.5], np.r_[F.sc, [.05] * 3, .1]
for amp in (0.6, 1.0, 1.4):
    sim = S.Simulator(amp=amp); best = None
    for k, z0, s in [(.25, 3.3, .5), (.6, 3.2, .5), (.25, 3.5, .3)]:
        x0 = np.r_[p0, s]; x0[0], x0[2], x0[9:11] = k, z0, x0[9:11] / s
        r = least_squares(lambda v: resid(sim, v), np.clip(x0, l + 1e-6, u - 1e-6), bounds=(l, u), x_scale=sc, diff_step=2e-3, max_nfev=40)
        if best is None or r.cost < best.cost: best = r
    c = F.score(best.fun, n); J = best.jac; res[amp] = dict(p=best.x.tolist(), corr=c.tolist())
    print(f"amp {amp} mean corr {c.mean():.4f}", {a: round(float(b), 3) for a, b in zip(F.base + list(F.GROUPS) + ["zscale"], best.x)}); print("     per slice", c.round(3).tolist(), flush=True)
json.dump(res, open(S.ROOT + "/results/fit_toat_zscale.json", "w"))
