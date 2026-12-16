"""Single-point densities for the control molecules TOAT-3Br and TOAT-3Cl, built from the relaxed TOAT-Cl-2Br by swapping halogens at their DFT distances."""
import numpy as np, dft_density as Q
d = np.load(Q.OUT + "/TOAT-Cl-2Br.npz"); X0, Z0 = d["X"], d["Z"]; N = X0[Z0 == 7][0]; hal = np.where((Z0 == 17) | (Z0 == 35))[0]; L = {17: np.linalg.norm(X0[Z0 == 17][0] - N), 35: np.linalg.norm(X0[Z0 == 35] - N, axis=1).mean()}
for name, z in (("TOAT-3Br", 35), ("TOAT-3Cl", 17)):
    X, Z = X0.copy(), Z0.copy()
    for i in hal: X[i] = N + (X[i] - N) / np.linalg.norm(X[i] - N) * L[z]; Z[i] = z
    mf = Q.scf(X, Z, "ccecp-cc-pvtz", "ccecp", 4); ax = Q.grid_points(); rho = Q.valence_density(mf, ax, X); n = mf.mol.nelectron; s = rho.sum() * Q.STEP**3; rho *= n / s; V = Q.potential(Q.cores(X, Z, ax) - rho); np.savez(f"{Q.OUT}/{name}.npz", rho=rho, V=V, origin=Q.ORIGIN, step=Q.STEP, X=X, Z=Z); Q.log(name, f"saved, electrons {s:.4f} of {n}")
