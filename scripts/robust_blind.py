"""Robustness checks for the Cl/Br call, as listed in the protocol, plus a three-Br control (added afterwards)."""
import json, time
import numpy as np, blind as B, run_blind as RB, simfit as S
Y, h, pts = RB.Y, RB.h, RB.pts; D = json.load(open(S.ROOT + "/results/blind_dft.json"))["res"]; M = B.LJ(); out = {}; t0 = time.time()


def run(tag, M, Y, h, free=B.FREE, starts=None, prep=None, nfev=15, **k):
    R = {}
    for n in B.CORNER:
        P = [np.array(D[n]["p"])] if starts is None else starts(n); P = [prep(p) if prep else p for p in P]; r = [B.fit(M, Y, h, pts, p, free, sigma=RB.SIG * np.sqrt(len(Y) / len(RB.Y)), nfev=nfev, **k) for p in P]; R[n] = min(r, key=lambda a: a["cost"])
    lo = min(r["cost"] for r in R.values()); out[tag] = R; print(f"[{time.time() - t0:4.0f}s] {tag:34s}", "  ".join(f"{n}: +{r['cost'] - lo:5.2f} ({r['rms']:.3f} Hz)" for n, r in R.items()), flush=True); json.dump(out, open(S.ROOT + "/results/blind_robust.json", "w"), indent=1); return R


r = run("separate Cl and Br radii", M, Y, h, B.FREE + ["rBr"], shared=False); print("      rCl, rBr:", {n: [round(x, 3) for x in q["p"][12:]] for n, q in r.items()})
near = h < .1; run(f"near slices ({near.sum()})", M, Y[near], h[near]); run(f"far slices ({(~near).sum()})", M, Y[~near], h[~near])


def gold(p): g = np.deg2rad(p[4]); c, r = .17, .09; p = p.copy(); p[6], p[7] = -c * np.sin(g) + r * np.cos(g), -c * np.cos(g) - r * np.sin(g); return p
run("tilt fixed to bare gold", M, Y, h, [f for f in B.FREE if f not in ("tx", "ty")], prep=gold)
W = B.DENS(); ds = B.dens_settings(); fr = ds.pop("free"); run("density model", W, Y, h, fr, starts=lambda n: [np.r_[.38, z, D[n]["p"][2:8], .4, -1.43, 0, 0, 0, 0] for z in (3.1, 3.25)], **ds)
C = B.LJ(); i = np.where(C.Z == 17)[0][0]; b = np.where(C.Z == 35)[0][0]; C.X = C.X.copy(); C.X[i] *= np.linalg.norm(C.X[b]) / np.linalg.norm(C.X[i]); C.Z = C.Z.copy(); C.Z[i] = 35; C.T[i] = C.T[b]; C.q = C.q.copy(); C.q[i] = C.q[b]; C.grp[4] = C.Z == 35; C.grp[3] = C.Z == 17
q = B.fit(C, Y, h, pts, np.array(D["B"]["p"]), B.FREE, sigma=RB.SIG, nfev=15); q2 = B.fit(C, Y, h, pts, np.array(D["R"]["p"]), B.FREE, sigma=RB.SIG, nfev=15); c = min(q, q2, key=lambda a: a["cost"]); out["three Br"] = c; json.dump(out, open(S.ROOT + "/results/blind_robust.json", "w"), indent=1)
print(f"three-Br control: cost {c['cost']:.2f} rms {c['rms']:.3f}; Cl at B {D['B']['cost']:.2f}, at R {D['R']['cost']:.2f}, at T {D['T']['cost']:.2f}")
