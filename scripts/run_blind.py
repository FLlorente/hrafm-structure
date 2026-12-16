"""Fit the three Cl positions to the real data. usage: run_blind.py [tag]"""
import json, sys, time
import numpy as np, blind as B, simfit as S
Y, h, pts, m, c, px = B.load(); er = np.load(S.ROOT + "/results/toat_residuals.npz"); tag = sys.argv[1] if len(sys.argv) > 1 else "mmff"
SIG = .5 * np.sqrt(float(er["patch"]) / (2 * px)**2 * len(Y) / float(er["neff"]))                   # 0.5 Hz error spread over correlated points and slices


def best(M, Y, h, starts, free=B.FREE, nfev=12, **k):
    r = [B.fit(M, Y, h, pts, p, free, sigma=SIG, nfev=nfev, **k) for p in starts]; return min(r, key=lambda a: a["cost"])


def three(M, Y, h, p0=None, **k):
    """Fit all three hypotheses, then restart each from the others' solutions (rotated by 120 degrees) so that none loses because of a poor start."""
    t = B.toat_prior(); p0 = [np.r_[a, z, 0, 0, 0, px, 0, 0, 0, t, 0, 0] for a, z in ((.4, 3.4), (.8, 3.6))] if p0 is None else p0; rot = lambda p, a: np.r_[p[:4], a, p[5:]]
    dev = [((np.array(p)[4] + 60) % 120) - 60 for p in p0]; res = {n: best(M, Y, h, [rot(np.array(p), a + d) for p, d in zip(p0, dev)], **k) for n, a in zip(B.CORNER, (0., 240., 120.))}
    for n, a in zip(B.CORNER, (0., 240., 120.)):
        o = [rot(np.array(q["p"]), a + ((q["p"][4] + 60) % 120) - 60) for j, q in res.items() if j != n]; r = best(M, Y, h, o, **k)
        if r["cost"] < res[n]["cost"]: res[n] = r
    return res


if __name__ == "__main__":
    print(f"effective error per point {SIG:.2f} Hz, effective number of points {Y.size * .25 / SIG**2:.0f}"); t = time.time(); M = B.LJ(); print("DFT geometry:", M.dft); res = three(M, Y, h); lo = min(r["cost"] for r in res.values())
    for n, r in res.items(): print(f"[{time.time() - t:4.0f}s] Cl at {n}: cost {r['cost']:.2f} (+{r['cost'] - lo:.2f}) rms {r['rms']:.3f} Hz corr {np.mean(r['corr']):.4f}", {a: round(b, 3) for a, b in zip(B.BASE, r["p"])}, flush=True)
    json.dump(dict(sigma=SIG, dft=M.dft, res=res), open(f"{S.ROOT}/results/blind_{tag}.json", "w"), indent=1)
