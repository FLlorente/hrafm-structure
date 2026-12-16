"""Known-answer trials for the Cl/Br test. Truth: density model (different physics) + real TOAT residual maps, random tilt, stiffness, height, angle.
The full three-way fit is then run exactly as on the real data, on the same reduced set of slices and points."""
import json, sys, time
import numpy as np
from scipy import ndimage as ndi
import blind as B, run_blind as RB, simfit as S
SL = [1, 0, 5, 9, 10, 11, 12, 14, 16, 18]; Y, h, pts, m, c, px = B.load(); PS = slice(None, None, 2); hs, ps = h[SL], pts[PS]; frac = len(SL) * len(ps) / Y.size; RB.SIG *= np.sqrt(frac); RB.pts = ps
er = np.load(S.ROOT + "/results/toat_residuals.npz")


def error_field(rng, scale):
    """Real TOAT residuals, interpolated to these heights, randomly rotated and mirrored about the molecule."""
    a = rng.uniform(0, 2 * np.pi); f = rng.choice([-1, 1]); x, y = ps.T * [[f], [1]]; u, v = np.cos(a) * x - np.sin(a) * y + er["centre"][1], np.sin(a) * x + np.cos(a) * y + er["centre"][0]
    L = np.array([ndi.map_coordinates(e, [v, u], order=1, mode="nearest") for e in er["E"]]); t = np.interp(hs, er["h"], np.arange(len(er["h"]))); i = np.minimum(t.astype(int), len(L) - 2); w = (t - i)[:, None]; return scale * ((1 - w) * L[i] + w * L[i + 1])


def quick(M, D):
    """As RB.three, with one generic start and one restart from the best solution."""
    t = B.toat_prior(); p = np.r_[.4, 3.5, 0, 0, 0, px, 0, 0, 0, t, 0, 0]; rot = lambda p, a: np.r_[p[:4], a, p[5:]]; A = dict(zip(B.CORNER, (0., 240., 120.))); R = {n: B.fit(M, D, hs, ps, rot(p, a), B.FREE, sigma=RB.SIG, nfev=10) for n, a in A.items()}
    for _ in range(2):
        b = min(R, key=lambda n: R[n]["cost"]); q = np.array(R[b]["p"]); d = ((q[4] + 60) % 120) - 60
        for n, a in A.items():
            if n != b:
                r = B.fit(M, D, hs, ps, rot(q, a + d), B.FREE, sigma=RB.SIG, nfev=10); R[n] = r if r["cost"] < R[n]["cost"] else R[n]
        if min(R, key=lambda n: R[n]["cost"]) == b: break
    return R


if __name__ == "__main__":
    n, scale = int(sys.argv[1]), float(sys.argv[2]); M, T = B.LJ(), B.DENS(); out = []; t = time.time(); F = S.ROOT + "/results/blind_synthetic.json"; assert M.dft
    r = quick(M, Y[SL][:, PS] - Y[SL][:, PS].mean(1, keepdims=True)); real = {a: b["cost"] for a, b in r.items()}; print("real data, same reduced pipeline:", {a: round(b, 2) for a, b in real.items()}, "rms", {a: round(b["rms"], 3) for a, b in r.items()}, flush=True)
    for i in range(n):
        g = np.random.default_rng(100 + i); true = B.CORNER[g.integers(3)]; a = dict(R=0., T=240., B=120.)[true] + g.normal(0, 4); p = np.r_[g.uniform(.25, .55), g.normal(3.15, .06), g.normal(0, 2, 2), a, g.uniform(.1, .102), g.normal(0, .7, 2), g.normal(.4, .15), g.normal(-1.43, .25), 0, 0, 0, 0]
        D = B.predict(T, p, hs, ps) + error_field(g, scale) + g.normal(0, .05, (len(SL), len(ps))); D -= D.mean(1, keepdims=True); r = quick(M, D); cost = {k: v["cost"] for k, v in r.items()}; win = min(cost, key=cost.get); out.append(dict(true=true, win=win, cost=cost, rms=r[win]["rms"], tilt=p[6:8].tolist(), rX=r[win]["p"][12]))
        s = sorted(cost.values()); print(f"[{time.time() - t:4.0f}s] {i:2d} true {true} -> {win} {'ok ' if win == true else 'BAD'} margin {s[1] - s[0]:6.2f} rms {out[-1]['rms']:.3f} signal {D.std():.2f}", flush=True); json.dump(dict(real=real, scale=scale, trials=out), open(F, "w"), indent=1)
