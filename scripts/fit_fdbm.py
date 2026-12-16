"""Fit the density-based model to a known molecule. usage: fit_fdbm.py TOAT|PTCDA
Variants: height axis as labelled (s = 1) or free; repulsion constants from DFT (A, B fixed) or free.
For PTCDA the step between slices is unknown, so `s` is the step in A per slice and is always free."""
import json, os, sys, time, warnings
import numpy as np
from scipy.optimize import least_squares
import simfit as S
from fdbm import FDBM
warnings.filterwarnings("ignore")
NAMES = ["k", "z0", "x", "y", "ang", "px", "tx", "ty", "ddx", "ddy", "s", "A", "B"]


def problem(name):
    if name == "TOAT":
        import fit_toat as T, fit_types as F
        return dict(Y=F.Y, W=F.W, h=T.zl - T.zmin, filt=True, shape=(T.h, T.w), x0=dict(x=106.5, y=94.6, px=.1, s=1.0), lo=dict(x=95, y=82, px=.085, s=.15), hi=dict(x=118, y=105, px=.11, s=1.6), period=120)
    import fit_ptcda as P
    W = np.repeat(P.W[None], len(P.A), 0); return dict(Y=P.Y, W=W, h=np.arange(len(P.A))[::-1].astype(float), filt=False, shape=(P.h, P.w), x0=dict(x=97, y=105, px=P.PX, s=.05), lo=dict(x=88, y=95, px=P.PX * .9, s=.005), hi=dict(x=112, y=115, px=P.PX * 1.1, s=.3), period=180)


LO = dict(k=.05, z0=2.5, ang=-400, tx=-8, ty=-8, ddx=-40, ddy=-40, A=2, B=.8); HI = dict(k=1.5, z0=4.6, ang=400, tx=8, ty=8, ddx=40, ddy=40, A=2000, B=1.6)
SC = dict(k=.1, z0=.1, x=1, y=1, ang=2, px=.003, tx=1, ty=1, ddx=5, ddy=5, s=.1, A=5, B=.05)


def images(sim, pr, p):
    q = dict(zip(NAMES, p)); V = sim(q["k"], q["A"], q["B"], (q["tx"], q["ty"]))
    return S.render(sim, V, q["z0"] + q["s"] * pr["h"], pr["shape"], q["px"], (q["x"], q["y"], q["ang"]), (q["ddx"], q["ddy"]), filt=pr["filt"], zref=q["z0"])


def resid(sim, pr, p):
    out = []
    for b, y, m in zip(images(sim, pr, p), pr["Y"], pr["W"]): b = (b[m] - b[m].mean()) / (b[m].std() + 1e-9); out.append((y[m] - (b * y[m]).mean() * b)[::3])
    return out


def corr(r): return np.sqrt(np.clip([1 - np.mean(v**2) for v in r], 0, 1))


def fit(sim, pr, x0, free, nfev=40):
    lo, hi = ({**LO, **pr["lo"]}, {**HI, **pr["hi"]}); ix = [NAMES.index(n) for n in free]; x0 = np.array(x0, float)
    def full(v): x = x0.copy(); x[ix] = v; return x
    l, u = np.array([lo[n] for n in free]), np.array([hi[n] for n in free])
    r = least_squares(lambda v: np.concatenate(resid(sim, pr, full(v))), np.clip(x0[ix], l + 1e-6, u - 1e-6), bounds=(l, u), x_scale=[SC[n] for n in free], diff_step=2e-3, max_nfev=nfev)
    return r.cost, full(r.x)


def starts(sim, pr, A, B, s, top=3):
    """Coarse scan over orientation, height and stiffness; fields are cached so this is cheap."""
    c = []
    for z0 in (2.8, 3.1, 3.4, 3.7):
        for k in (.2, .6):
            for a in np.arange(0, pr["period"], 10):
                x = dict(k=k, z0=z0, ang=a, tx=0, ty=0, ddx=0, ddy=0, A=A, B=B, **{**pr["x0"], "s": s}); x = [x[n] for n in NAMES]; c.append((corr(resid(sim, pr, x)).mean(), x))
    c.sort(key=lambda t: -t[0]); out = []
    for v, x in c:
        if all(abs(x[1] - o[1]) + abs(x[4] - o[4]) / 10 > .5 for o in out): out.append(x)
        if len(out) == top: break
    return out, c[0][0]


if __name__ == "__main__":
    name = sys.argv[1]; pr = problem(name); ab = json.load(open(S.ROOT + "/results/fdbm_AB.json")); sim = FDBM(name, amp=1.0); pose = NAMES[:10]; res = {}; t = time.time()
    if name == "PTCDA": pose = [n for n in pose if n != "px"]
    modes = [("DFT repulsion", ab["A"], ab["B"], []), ("free repulsion (B=1)", 17., 1., ["A"])]
    scales = [("labelled heights", 1.0, []), ("free height scale", .6, ["s"])] if name == "TOAT" else [("free step", .05, ["s"])]
    for m, A, B, fa in modes:
        for sn, s, fs in scales:
            st, c0 = starts(sim, pr, A, B, s); best = min((fit(sim, pr, x, pose + fs + fa, 25) for x in st), key=lambda r: r[0]); best = fit(sim, pr, best[1], pose + fs + fa, 40)
            c = corr(resid(sim, pr, best[1])); key = f"{m}, {sn}"; res[key] = dict(p=dict(zip(NAMES, map(float, best[1]))), corr=c.tolist())
            print(f"[{time.time() - t:4.0f}s] {key:42s} corr {c.mean():.4f} (start {c0:.3f})", {a: round(float(b), 3) for a, b in zip(NAMES, best[1])}); print("        per slice", c.round(3).tolist(), flush=True)
            json.dump(res, open(f"{S.ROOT}/results/fit_fdbm_{name}.json", "w"), indent=1)
