"""Direct measurement of the halogen corners, no simulation in the measurement (added after the protocol, so exploratory).
C-Cl is shorter than C-Br by about 0.16 A, so the triangle side opposite Cl should be the longest by about 0.14 A. Side lengths ignore a shifted tip."""
import json, numpy as np
from scipy import ndimage as ndi
import blind as B, rawdata as R, simfit as S
D = json.load(open(S.ROOT + "/results/blind_dft.json"))["res"]


def blobs(im, guess, r=5):
    """Sub-pixel maximum near each guess: quadratic fit to a disc. im on the raw pixel grid (y, x)."""
    out = []
    for gx, gy in guess:
        p = np.array([gx, gy], float)
        for _ in range(6):
            yy, xx = np.mgrid[int(round(p[1])) - r:int(round(p[1])) + r + 1, int(round(p[0])) - r:int(round(p[0])) + r + 1]; x, y = (xx - p[0]).ravel(), (yy - p[1]).ravel(); m = np.hypot(x, y) <= r
            c = np.linalg.lstsq(np.c_[np.ones(m.sum()), x[m], y[m], x[m]**2, x[m] * y[m], y[m]**2], im[yy, xx].ravel()[m], rcond=None)[0]; H = np.array([[2 * c[3], c[4]], [c[4], 2 * c[5]]])
            if np.linalg.eigvalsh(H).max() >= 0: p[:] = np.nan; break
            d = np.clip(-np.linalg.solve(H, c[1:3]), -2, 2); p += d
            if np.hypot(*(p - [gx, gy])) > 10: p[:] = np.nan; break
        out.append(np.r_[p, c[0] if np.isfinite(p[0]) else np.nan])
    return np.array(out)


def sides(b, px): T, Bl, Rr = b[:, :2]; n = lambda a, b: np.hypot(*(a - b)) * px; return [n(Bl, Rr), n(Rr, T), n(T, Bl)]          # side opposite T, opposite B, opposite R


if __name__ == "__main__":
    H = json.load(open(S.ROOT + "/results/height_TOAT-Cl-2Br.json")); s = R.series("TOAT-Cl-2Br"); _, h, pts, m, c, px = B.load(); g0 = [(c[1] + 61 * np.cos(np.deg2rad(a)), c[0] + 61 * np.sin(np.deg2rad(a))) for a in (245, 125, 5)]; rows = []
    for k, z, sh in zip(H["scans"], H["z"], H["shift"]):
        im = ndi.gaussian_filter(np.roll(np.nan_to_num(s[k]["df"]), sh, (0, 1)), 1.5); b = blobs(im, g0); bi = blobs(ndi.gaussian_filter(np.roll(np.nan_to_num(-s[k]["I"]), sh, (0, 1)), 1.5), g0)
        if np.isfinite(b).all(): rows.append([z, *sides(b, px), *b[:, 2]])
    r = np.array(rows); r = r[np.argsort(r[:, 0])]; print("measured: height | side opposite T, B, R (A) | peak df at T, B, R (Hz)")
    for q in r: print("  %.3f | %.2f %.2f %.2f | %.2f %.2f %.2f" % tuple(q))
    f = (r[:, 0] > .1) & (r[:, 0] < .6); print("mean sides, heights 0.1-0.6 A:", r[f, 1:4].mean(0).round(3), "+-", (r[f, 1:4].std(0) / np.sqrt(f.sum())).round(3))
    for tag, M, par in (("LJ", B.LJ(), {n: np.array(D[n]["p"]) for n in "TBR"}), ("density", B.DENS(), {n: np.array(json.load(open(S.ROOT + "/results/blind_robust.json"))["density model"][n]["p"]) for n in "TBR"})):
        yy, xx = np.mgrid[:450, :450]; full = np.c_[(xx - c[1]).ravel(), (yy - c[0]).ravel()].astype(float); w = np.hypot(*full.T) < 105
        for n in "TBR":
            hh = np.array([.15, .25, .35, .45, .54]); P = B.predict(M, par[n], hh, full[w]); out = []
            for p in P: im = np.full(450 * 450, p.min()); im[w] = p; b = blobs(ndi.gaussian_filter(im.reshape(450, 450), 1.1), g0); out.append(sides(b, px) if np.isfinite(b).all() else [np.nan] * 3)
            print(f"{tag:8s} simulated Cl at {n}: sides opposite T, B, R:", np.nanmean(out, 0).round(3), "slices used", int(np.isfinite(out)[:, 0].sum()))
