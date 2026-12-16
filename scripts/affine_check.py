"""Is the image geometry distorted? Plain TOAT has three-fold symmetry, so a fitted stretch/shear there is the scanner or tip, not chemistry. (Exploratory.)"""
import json, numpy as np, blind as B, run_blind as RB, simfit as S
from scipy.optimize import minimize
D = json.load(open(S.ROOT + "/results/blind_dft.json"))["res"]


def scan(M, Y, h, pts, p0, free, **k):
    """Best (stretch, shear) by a small quadratic search around zero, refitting everything else each time."""
    def f(a): B.AFFINE[:] = a; return B.fit(M, Y, h, pts, p0, free, **k)["cost"]
    g = .015; G = [(0, 0), (g, 0), (-g, 0), (0, g), (0, -g), (g, g)]; c = np.array([f(np.array(a)) for a in G]); A = np.array([[1, x, y, x * x, x * y, y * y] for x, y in G]); q = np.linalg.solve(A, c); H = np.array([[2 * q[3], q[4]], [q[4], 2 * q[5]]]); a = np.clip(-np.linalg.solve(H, q[1:3]), -.05, .05)
    B.AFFINE[:] = a; r = B.fit(M, Y, h, pts, p0, free, **k); B.AFFINE[:] = 0; return a, np.sqrt(2 * np.diag(np.linalg.inv(H))), c[0], r


if __name__ == "__main__":
    Y, h, pts, m, c, px = B.load("TOAT_exp", 8.5); M = B.LJ(name="TOAT"); p = json.load(open(S.ROOT + "/results/fit_raw_TOAT.json"))["LJ amp1.0 current free4"]["p"]; free = [f for f in B.FREE if f != "rCl"]; sig = RB.SIG * np.sqrt(len(Y) * len(pts) / RB.Y.size); best = None
    for a in (0, 30, 60, 90):
        r = B.fit(M, Y, h, pts, np.r_[p[0], p[1], 0, 0, a, p[5:8], p[8], p[9:12], 0, 0], free, sigma=sig, nfev=12); best = r if best is None or r["cost"] < best["cost"] else best
    a, e, c0, r = scan(M, Y, h, pts, best["p"], free, sigma=sig, nfev=8); print(f"TOAT: rms {best['rms']:.3f} Hz undistorted -> {r['rms']:.3f}; stretch {a[0]*100:+.2f} +- {e[0]*100:.2f} %, shear {a[1]*100:+.2f} +- {e[1]*100:.2f} %, tilt {np.round(r['p'][6:8], 2)}, cost {c0:.2f} -> {r['cost']:.2f}", flush=True); out = dict(TOAT=a.tolist())
    M2 = B.LJ(); RB_ = dict(sigma=RB.SIG, nfev=8)
    for n in "TBR":
        q, e, c0, r = scan(M2, RB.Y, RB.h, RB.pts, D[n]["p"], B.FREE, **RB_); out[n] = dict(a=q.tolist(), r=r); print(f"Cl at {n}: cost {c0:.2f} -> {r['cost']:.2f}, rms {r['rms']:.3f}; stretch {q[0]*100:+.2f} +- {e[0]*100:.2f} %, shear {q[1]*100:+.2f} +- {e[1]*100:.2f} %", flush=True)
    json.dump(out, open(S.ROOT + "/results/blind_affine.json", "w"), indent=1)
