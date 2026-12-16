"""Fix the repulsion constants A, B from DFT instead of from AFM images.

CO (O down) is placed over benzene sites; the PBE interaction energy (counterpoise corrected, no dispersion) is compared with
A * overlap(B) + electrostatics from the same DFT grids. Dispersion is left out of both sides.
"""
import json, os, sys
import numpy as np
from pyscf import gto, dft
from scipy.optimize import least_squares
import simfit as S
from pyscf.data.nist import HARTREE2EV
NAME = sys.argv[1] if len(sys.argv) > 1 else "BENZENE"; F = f"{S.ROOT}/results/dft_co_{NAME}.json"; SYM = {1: "H", 6: "C", 7: "N", 8: "O"}


def energy(X, Z, tip, dh, part):
    """part: 0 both, 1 molecule with ghost CO, 2 CO with ghost molecule."""
    g = lambda s, real: s if real else "ghost-" + s
    at = [(g(SYM[int(z)], part != 2), tuple(x)) for z, x in zip(Z, X)] + [(g("O", part != 1), tuple(tip)), (g("C", part != 1), tuple(tip + [0, 0, dh]))]
    m = gto.M(atom=at, basis="def2-tzvpd", verbose=0, max_memory=16000); mf = dft.RKS(m).density_fit(); mf.xc = "PBE"; mf.grids.level = 4; mf.conv_tol = 1e-9; e = mf.kernel(); assert mf.converged
    return e * HARTREE2EV


if __name__ == "__main__":
    d = np.load(f"{S.ROOT}/data/dft/{NAME}.npz"); X, Z = d["X"], d["Z"]; bond = np.load(f"{S.ROOT}/data/dft/CO.npz")["X"][1, 2]
    c = X[Z == 6]; a = c[0]; b = c[np.argsort(np.linalg.norm(c - a, axis=1))[1]]; h = X[Z == 1][0]
    sites = {"atom C": a, "bond C-C": (a + b) / 2, "ring centre": c.mean(0), "atom H": h}; out = []
    for s, p in sites.items():
        for z in (2.6, 2.8, 3.0, 3.2, 3.5, 4.0):
            t = np.array([p[0], p[1], z]); e = [energy(X, Z, t, bond, i) for i in range(3)]; out.append(dict(site=s, x=t.tolist(), E=e[0] - e[1] - e[2])); print(s, z, f"{out[-1]['E'] * 1000:8.2f} meV", flush=True)
            json.dump(out, open(F, "w"))
