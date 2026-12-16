"""DFT geometry, valence electron density and electrostatic potential for a molecule or the CO tip (PySCF, PBE, gas phase).

usage: python dft_density.py TOAT | PTCDA | CO
Writes data/dft/NAME.npz: rho (valence electrons/A^3), V (volt, positive near nuclei), origin, step, X, Z.
The grid is the force-field grid used by fdbm.py, so nothing is interpolated at zero tilt.
CO is stored as a tip: O at the origin, C above it, periodic wrap-around; V is replaced by drho = rho - smeared cores.
"""
import os, sys, time
import numpy as np, scipy.fft as fft
from pyscf import gto, dft
from pyscf.data.nist import BOHR, HARTREE2EV
import simfit as S

STEP, SHAPE, ORIGIN = 0.125, (256, 256, 160), np.array([-16.0, -16.0, -6.0])
ZVAL, SIG, KE = {1: 1, 6: 4, 7: 5, 8: 6, 9: 7, 17: 7, 35: 7}, 0.25, HARTREE2EV * BOHR     # core smearing (A); e^2/(4 pi eps0) in eV A
OUT = os.path.join(S.ROOT, "data/dft"); SYM = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 17: "Cl", 35: "Br"}
t0 = time.time(); log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def scf(X, Z, basis, ecp=None, level=3, dm=None):
    m = gto.M(atom=[(SYM[int(z)], tuple(x)) for z, x in zip(Z, X)], basis=basis, ecp=ecp, verbose=0, max_memory=24000)
    mf = dft.RKS(m).density_fit(); mf.xc = "PBE"; mf.grids.level = level; mf.kernel(dm0=dm)
    assert mf.converged, "SCF did not converge"
    return mf


def relax(X, Z, fmax=0.02):
    """PBE/def2-SVP geometry. Starts with a little out-of-plane noise so a flat result is a finding, not an assumption."""
    from ase import Atoms
    from ase.calculators.calculator import Calculator, all_changes
    from ase.optimize import BFGS

    class Calc(Calculator):
        implemented_properties = ["energy", "forces"]; dm = None

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes); mf = scf(atoms.positions, Z, "def2-svp", dm=self.dm); self.dm = mf.make_rdm1()
            g = mf.nuc_grad_method(); g.grid_response = True; f = -g.kernel() * HARTREE2EV / BOHR
            self.results = dict(energy=mf.e_tot * HARTREE2EV, forces=f)

    a = Atoms(numbers=Z, positions=X + np.random.default_rng(0).normal(0, .03, X.shape)); a.calc = Calc()
    o = BFGS(a, logfile=None, maxstep=.1); o.attach(lambda: log(f"  step {o.nsteps}: E {a.get_potential_energy():.4f} eV, fmax {np.abs(a.get_forces()).max():.3f}"), interval=5)
    assert o.run(fmax=fmax, steps=120), "geometry did not converge"
    X = a.positions - a.positions.mean(0); return X @ np.linalg.svd(X, full_matrices=False)[2].T


def grid_points():
    return [o + STEP * np.arange(n) for o, n in zip(ORIGIN, SHAPE)]


def valence_density(mf, axes, X, cut=7.0):
    C = mf.mo_coeff[:, mf.mo_occ > 0]; rho = np.zeros(SHAPE, np.float32); gx, gy, gz = axes
    for i in range(SHAPE[0]):
        P = np.stack(np.meshgrid(gx[i:i + 1], gy, gz, indexing="ij"), -1).reshape(-1, 3)
        near = np.min([((P - x) ** 2).sum(1) for x in X], axis=0) < cut**2
        if near.any(): v = np.zeros(len(P)); v[near] = 2 * ((mf.mol.eval_gto("GTOval", P[near] / BOHR) @ C) ** 2).sum(1) / BOHR**3; rho[i] = v.reshape(SHAPE[1:])
    return rho


def cores(X, Z, axes):
    """Nuclear valence charges as Gaussians of width SIG."""
    out = np.zeros(SHAPE)
    for x, z in zip(X, Z):
        g = [np.exp(-(a - c) ** 2 / 2 / SIG**2) for a, c in zip(axes, x)]; g = [v / v.sum() / STEP for v in g]
        out += ZVAL[int(z)] * np.einsum("i,j,k", *g)
    return out


def potential(q):
    """Open-boundary Poisson solve on a doubled grid (Hockney). q in e/A^3, result in volt."""
    d = [2 * n for n in SHAPE]; r2 = 0
    for ax, n in enumerate(SHAPE):
        a = np.arange(2 * n); a = np.minimum(a, 2 * n - a) * STEP; r2 = r2 + (a**2).reshape([-1 if j == ax else 1 for j in range(3)])
    with np.errstate(divide="ignore"): k = np.where(r2 > 0, 1 / np.sqrt(r2), 2.38008 / STEP).astype(np.float32)
    V = fft.irfftn(fft.rfftn(q.astype(np.float32), d, workers=-1) * fft.rfftn(k, workers=-1), d, workers=-1)
    return (KE * STEP**3 * V[:SHAPE[0], :SHAPE[1], :SHAPE[2]]).astype(np.float32)


def exact_potential(mf, P):
    """ESP at points P (A) straight from the integrals, for checking."""
    m = mf.mol; dm = mf.make_rdm1(); nuc = sum(z / np.linalg.norm(P - x, axis=1) for z, x in zip(m.atom_charges(), m.atom_coords() * BOHR))
    el = []
    for p in P:
        with m.with_rinv_origin(p / BOHR): el.append(np.einsum("ij,ji", m.intor("int1e_rinv"), dm) / BOHR)
    return KE * (nuc - np.array(el))


def main(name):
    os.makedirs(OUT, exist_ok=True); axes = grid_points()
    if name == "CO":
        from scipy.optimize import minimize_scalar
        Z = np.array([8, 6]); b = minimize_scalar(lambda d: scf(np.array([[0, 0, 0], [0, 0, d]]), Z, "ccecp-aug-cc-pvtz", "ccecp").e_tot, bounds=(1.08, 1.2), method="bounded").x
        X = np.array([[0, 0, 0], [0, 0, b]]); log(f"CO bond {b:.4f} A"); mf = scf(X, Z, "ccecp-aug-cc-pvqz", "ccecp", 4)
    else:
        X, Z, _ = S.molecule(name); X0 = X; X = relax(X, Z); log(f"relaxed; out-of-plane range {np.ptp(X[:, 2]):.3f} A")
        mf = scf(X, Z, "ccecp-cc-pvtz", "ccecp", 4)
    log(f"density SCF done, {mf.mol.nao} basis functions, dipole {np.round(mf.dip_moment(verbose=0), 3)} debye")
    rho = valence_density(mf, axes, X); N = rho.sum() * STEP**3; n = mf.mol.nelectron; log(f"electrons on grid {N:.4f} of {n}"); rho *= n / N
    net = cores(X, Z, axes) - rho; rng = np.random.default_rng(1)
    if name == "CO":                                             # shift O from the box origin offset to index 0, with wrap-around
        sh = [int(round(o / STEP)) for o in ORIGIN]; np.savez(f"{OUT}/CO.npz", rho=np.roll(rho, sh, (0, 1, 2)), drho=np.roll(-net, sh, (0, 1, 2)).astype(np.float32), step=STEP, X=X, Z=Z)
    else:
        V = potential(net); np.savez(f"{OUT}/{name}.npz", rho=rho, V=V, origin=ORIGIN, step=STEP, X=X, Z=Z)
        I = np.stack([rng.integers(40, 216, 40), rng.integers(40, 216, 40), rng.integers(64, 90, 40)], 1); P = ORIGIN + STEP * I
        e, g = exact_potential(mf, P), V[tuple(I.T)]; log(f"potential 2-5 A above the plane: exact SD {e.std():.4f} V, max grid error {np.abs(e - g).max():.5f} V")
    g = os.path.join(OUT, "../../results/dft_geometry"); os.makedirs(g, exist_ok=True); np.savez(f"{g}/{name}.npz", X=X, Z=Z)      # small copy, kept in git
    log("saved", name)


if __name__ == "__main__": main(sys.argv[1])
