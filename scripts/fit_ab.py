"""Fit the repulsion constants A, B to DFT interaction energies from calibrate_fdbm.py, and time one simulated stack."""
import json, sys, time
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize_scalar
import simfit as S
from fdbm import FDBM

if __name__ == "__main__":
    names = sys.argv[1:] or ["BENZENE"]; data = []
    for n in names:
        sim = FDBM(n); d = json.load(open(f"{S.ROOT}/results/dft_co_{n}.json")); P = np.array([r["x"] for r in d]); E = np.array([r["E"] for r in d]); sel = P[:, 2] >= 2.75
        data.append((sim, d, (P - sim.lvec[0]).T / 0.125, E, sel))
    at = lambda F, ix: map_coordinates(F, ix, order=3)

    def solve(B):
        M, y = [], []
        for sim, _, ix, E, sel in data: es, ov = sim.energies(B); M.append(at(ov, ix)[sel]); y.append((E - at(es, ix))[sel])
        M, y = np.concatenate(M), np.concatenate(y); w = 1 / (0.003 + 0.05 * np.abs(y)); A = ((w * M) @ (w * y)) / ((w * M) @ (w * M)); return A, (((A * M - y) * w) ** 2).mean()
    B = minimize_scalar(lambda b: solve(b)[1], bounds=(.8, 2.0), method="bounded").x; A = solve(B)[0]; print(f"A = {A:.2f}, B = {B:.3f}, weighted rms {solve(B)[1] ** .5:.2f}")
    for b in (1.0, 1.1, 1.2): print(f"  B fixed {b}: A {solve(b)[0]:.2f}, weighted rms {solve(b)[1] ** .5:.2f}")
    for (sim, d, ix, E, sel), n in zip(data, names):
        es, ov = sim.energies(B); print(n, "  site           z    DFT   model  electrostatic part (meV)")
        for r, e, m, q in zip(d, E, A * at(ov, ix) + at(es, ix), at(es, ix)): print(f"   {r['site']:12s} {r['x'][2]:.1f} {e * 1e3:7.1f} {m * 1e3:7.1f} {q * 1e3:7.1f}")
    json.dump(dict(A=float(A), B=float(B), molecules=names), open(S.ROOT + "/results/fdbm_AB.json", "w"))
    sim = data[0][0]; sim(.25, A, B); t = time.time(); v = sim(.3, A * 1.01, B); t1 = time.time(); sim(.4, A * 1.01, B); t2 = time.time(); sim(.4, A, B, (1, 0)); print("seconds: new A %.2f, new k %.2f, new tilt %.2f" % (t1 - t, t2 - t1, time.time() - t2), "df range", v.min(), v.max())
