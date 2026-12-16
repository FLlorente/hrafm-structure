"""Can the data see a Cl at all? Compare one-Cl-two-Br with three identical halogens, same fit, in both force models. (Added after the protocol.)"""
import json, time, numpy as np, blind as B, run_blind as RB, simfit as S
D = json.load(open(S.ROOT + "/results/blind_dft.json"))["res"]; Y, h, pts = RB.Y, RB.h, RB.pts


def same_halogen(z):
    """LJ model with three identical halogens at the DFT distance."""
    C = B.LJ(); hal = np.where((C.Z == 17) | (C.Z == 35))[0]; src = np.where(C.Z == z)[0][0]; L = np.linalg.norm(C.X[src]); C.X, C.Z, C.T, C.q = C.X.copy(), C.Z.copy(), C.T.copy(), C.q.copy(); t, q = C.T[src].copy(), C.q[src]
    for i in hal: C.X[i] *= L / np.linalg.norm(C.X[i]); C.Z[i] = z; C.T[i] = t; C.q[i] = q
    C.grp[3], C.grp[4] = C.Z == 17, C.Z == 35; return C


if __name__ == "__main__":
    t0 = time.time(); out = {}; show = lambda n, r: (out.__setitem__(n, r), print(f"[{time.time() - t0:4.0f}s] {n:24s} cost {r['cost']:6.2f} rms {r['rms']:.3f} Hz", {a: round(b, 2) for a, b in zip(B.BASE, r["p"])}, flush=True), json.dump(out, open(S.ROOT + "/results/blind_controls.json", "w"), indent=1))
    mn = lambda r: min(r, key=lambda a: a["cost"])
    for n in "TBR": show(f"LJ Cl at {n}", D[n])
    for z, n in ((35, "3Br"), (17, "3Cl")): C = same_halogen(z); show(f"LJ {n}", mn([B.fit(C, Y, h, pts, D[k]["p"], B.FREE, sigma=RB.SIG, nfev=12) for k in "BR"]))
    ds = B.dens_settings(); fr = ds.pop("free"); r0 = json.load(open(S.ROOT + "/results/blind_robust.json"))["density model"]
    W = B.DENS()
    for n in "TBR": show(f"density Cl at {n}", B.fit(W, Y, h, pts, r0[n]["p"], fr, sigma=RB.SIG, nfev=12, **ds))
    for n in ("TOAT-3Br", "TOAT-3Cl"): W = B.DENS(name=n); show(f"density {n[5:]}", mn([B.fit(W, Y, h, pts, r0[k]["p"], fr, sigma=RB.SIG, nfev=15, **ds) for k in "BR"]))
