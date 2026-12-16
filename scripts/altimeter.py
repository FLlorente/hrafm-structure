"""Use the tunnelling current as a height gauge.

Between two scans of the same area the current map scales by g = exp(-2*kappa * dz_true). `gains` measures g per scan relative to a reference.
If the sample drifts towards the tip at rate v, then  ln g = -2*kappa * (label - v * t) + const.  Label and time are separable when labels repeat or reverse.
"""
import sys, numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
import rawdata as R
SIGN = {"H2Pc": 1, "TOAT_exp": 1, "TOAT-Cl-2Br": 1, "meteorite0": 1, "meteorite1": 1, "meteorite2": 1}    # +1: larger label = further away


def stack(name, scans=None):
    s = {k: e for k, e in R.series(name).items() if (scans is None or k in scans)}; shape = next(iter(s.values()))["df"].shape; new = {}
    for k, e in s.items(): new[k] = np.isfinite(e["z"]) & (np.abs(e["z"] - e["meta"]["zset"]) < .004)
    return s, new


def gains(s, new, smooth=1.5, shift=12):
    """Per scan: gain and offset of -I against the reference scan after lateral registration on df. Returns gain, its spread over image blocks, offset, shift."""
    ks = list(s); ref = max(ks, key=lambda k: new[k].sum() * np.nanstd(np.where(new[k], s[k]["I"], np.nan))); f = lambda a: ndi.gaussian_filter(np.nan_to_num(a), smooth); Ir = f(-s[ref]["I"]); out = {}
    for k in ks:
        Ik = f(-s[k]["I"]); best = None
        for dy in range(-shift, shift + 1):
            for dx in range(-shift, shift + 1):
                m = ndi.binary_erosion(new[ref] & np.roll(new[k], (dy, dx), (0, 1)), iterations=4)
                if m.sum() < 2000: continue
                a, b = Ir[m], np.roll(Ik, (dy, dx), (0, 1))[m]; c = np.corrcoef(a, b)[0, 1]
                if best is None or c > best[0]: best = (c, dy, dx, m)
        if best is None: continue
        c, dy, dx, m = best; a, b = Ir[m], np.roll(Ik, (dy, dx), (0, 1))[m]; lab = (np.indices(m.shape) // 40)[0][m] * 100 + (np.indices(m.shape) // 40)[1][m]
        g, o = np.polyfit(a, b, 1); gb = [np.polyfit(a[lab == l], b[lab == l], 1)[0] for l in np.unique(lab) if (lab == l).sum() > 400 and a[lab == l].std() > .3 * a.std()]
        out[k] = dict(g=g, sd=np.std(gb) / np.sqrt(len(gb)) if len(gb) > 2 else np.nan, off=o, corr=c, shift=(dy, dx), n=int(m.sum()))
    return ref, out


def register(a, b, ma, mb, shift=14):
    """Integer shift of b that best matches a (normalised correlation over the common fresh area)."""
    best = (-1, 0, 0)
    for st, rng in ((3, range(-shift, shift + 1, 3)), (1, None)):
        c0 = best[1:]
        for dy in (rng or range(c0[0] - 2, c0[0] + 3)):
            for dx in (rng or range(c0[1] - 2, c0[1] + 3)):
                m = ma & np.roll(mb, (dy, dx), (0, 1))
                if m.sum() < 2000: continue
                c = np.corrcoef(a[m], np.roll(b, (dy, dx), (0, 1))[m])[0, 1]
                if c > best[0]: best = (c, dy, dx)
    return best


def chain(s, new, smooth=1.5, erode=4):
    """ln of the current ratio between consecutive scans (by label within each block of time), accumulated. Returns scan list, ln g, its error, cumulative shift, pair correlations."""
    ks = list(s); f = lambda a: ndi.gaussian_filter(np.nan_to_num(a), smooth); I = {k: f(-s[k]["I"]) for k in ks}; F = {k: f(s[k]["df"]) for k in ks}; M = {k: ndi.binary_erosion(new[k], iterations=erode) for k in ks}
    y, v, sh, cc = [0.0], [0.0], [(0, 0)], [1.0]
    for p, k in zip(ks[:-1], ks[1:]):
        c, dy, dx = register(I[p], I[k], M[p], M[k]); m = M[p] & np.roll(M[k], (dy, dx), (0, 1)); a, b = I[p][m], np.roll(I[k], (dy, dx), (0, 1))[m]
        C = np.cov(a, b); g = np.sqrt(C[1, 1] / C[0, 0])                                    # ratio of spreads: symmetric in the two scans
        bl = (np.indices(m.shape) // 30)[0][m] * 100 + (np.indices(m.shape) // 30)[1][m]; gb = [b[bl == l].std() / a[bl == l].std() for l in np.unique(bl) if (bl == l).sum() > 300 and a[bl == l].std() > .3 * a.std()]
        y.append(y[-1] + np.log(g)); v.append(v[-1] + (np.var(np.log(gb)) / len(gb) if len(gb) > 2 else .01)); sh.append((sh[-1][0] + dy, sh[-1][1] + dx)); cc.append(c)
    return ks, np.array(y), np.sqrt(v), sh, np.array(cc)


def drift_fit(z, t, y, twok=None):
    """ln g = c - 2k (z - v t). twok fixed if given. Returns 2k, error, drift (A/h), error, rms."""
    if twok is None:
        A = np.c_[np.ones_like(z), z - z.mean(), t]; c = np.linalg.lstsq(A, y, rcond=None)[0]; r = y - A @ c; C = np.linalg.inv(A.T @ A) * (r @ r) / max(len(y) - 3, 1); g = np.array([0, c[2] / c[1]**2, -1 / c[1]]); return -c[1], C[1, 1]**.5, -c[2] / c[1], (g @ C @ g)**.5, r.std()
    A = np.c_[np.ones_like(z), twok * t]; c = np.linalg.lstsq(A, y + twok * z, rcond=None)[0]; r = y + twok * z - A @ c; return twok, 0, c[1], (np.linalg.inv(A.T @ A)[1, 1] * (r @ r) / (len(y) - 2))**.5, r.std()


if __name__ == "__main__":
    import json, simfit as S
    DECAY = 2.16                                                                            # per A, from TOAT-Cl-2Br (Au) where repeats separate label and time
    for name, scans in [("TOAT-Cl-2Br", None), ("TOAT_exp", None), ("H2Pc", range(112, 125)), ("meteorite0", None), ("meteorite1", range(600, 608)), ("meteorite1", range(611, 625)), ("meteorite2", range(760, 773))]:
        s, new = stack(name, scans); ks, y, e, sh, cc = chain(s, new); t = np.array([s[k]["meta"]["t"] for k in ks]) / 3600; t -= t[0]; z = np.array([s[k]["meta"]["zset"] for k in ks]); y0 = y - np.log([s[k]["meta"]["bias"] for k in ks]); y0 -= y0[0]
        tag = name if scans is None else f"{name}_{ks[0]}"; h = -y0 / DECAY; json.dump(dict(scans=ks, label=z.tolist(), t=t.tolist(), z=h.tolist(), z_err=(e / DECAY).tolist(), shift=sh, corr=cc.tolist()), open(f"{S.ROOT}/results/height_{tag}.json", "w"))
        a, b = drift_fit(z, t, y0), drift_fit(z, t, y0, DECAY); lc = np.corrcoef(z, t)[0, 1]
        print(f"\n{tag}: pair corr min {cc.min():.4f}, label-time corr {lc:.3f}\n   free decay {a[0]:.2f} +- {a[1]:.2f}, drift {a[2]:+.3f} +- {a[3]:.3f} A/h, rms {a[4]:.3f} | decay fixed 2.16: drift {b[2]:+.3f} +- {b[3]:.3f}, rms {b[4]:.3f} ({b[4] / DECAY:.3f} A)")
        print("   label", np.round(z - z[0], 2).tolist(), "\n   true ", np.round(h, 3).tolist(), "\n   err  ", np.round(e / DECAY, 3).tolist(), "\n   corr ", cc.round(3).tolist(), flush=True)
