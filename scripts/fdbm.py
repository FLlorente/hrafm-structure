"""Density-based tip-molecule forces (FDBM) from the DFT grids, scanned with ppafm's relaxation code.

E = A * overlap(rho_mol^B, rho_tip^B)  [repulsion]  +  electrostatics(V_mol, tip charge density)  +  DFT-D3 dispersion.
The overlaps use SciPy FFTs because ppafm's own version needs the reikna package.
"""
import os
import numpy as np, scipy.fft as fft
import simfit as S

DFT = os.path.join(S.ROOT, "data/dft")


def rotation(tilt):
    a, b = np.deg2rad(tilt); return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]) @ np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])


class FDBM:
    """Call returns df(x, y, z) like simfit.Simulator; z is measured from the molecule's mean plane to the probe oxygen at rest."""

    def __init__(self, name, half=12.0, step=0.15, z=(2.2, 7.2), amp=1.0):
        import ppafm_gpu; ppafm_gpu.init()
        from ppafm.ocl.AFMulator import AFMulator
        from ppafm.ocl.field import DataGrid, ElectronDensity, HartreePotential
        d, t = np.load(f"{DFT}/{name}.npz"), np.load(f"{DFT}/CO.npz"); self.X, self.Z, h = d["X"], d["Z"], float(d["step"]); n = d["rho"].shape
        self.lvec = np.vstack([d["origin"], np.diag(np.array(n) * h)]); self.shape, self.vol, self.Grid = n, h**3, DataGrid
        self.rho, self.V = ElectronDensity(d["rho"], self.lvec), HartreePotential(d["V"], self.lvec); self.tip = t["rho"]
        self.hat = lambda f: fft.rfftn(f, workers=-1); self.tip_hat, self.dtip_hat = {}, self.hat(t["drho"]).conj()
        self.R0, self.dz, self.half, self.step = 3.0, 0.1, half, step; m, nz = int(round(2 * half / step)), int(round((z[1] - z[0]) / self.dz))
        self.steps = int(round(amp / self.dz))
        self.afm = AFMulator(lvec=self.lvec, pixPerAngstrome=1 / h, scan_dim=(m, m, nz), iZPP=8, df_steps=self.steps, tipR0=[0, 0, self.R0], npbc=(0, 0, 0),
                             scan_window=((-half, -half, z[0] + self.R0), (half, half, z[1] + self.R0)), f0Cantilever=30210, kCantilever=1800)
        assert tuple(self.afm.forcefield.nDim[:3]) == tuple(n), self.afm.forcefield.nDim
        self.z = z[1] - self.dz * (np.arange(nz - self.steps + 1) + self.steps / 2); self._fields, self._ff = {}, None

    def _corr(self, f_hat, tip_hat): return fft.irfftn(f_hat * tip_hat, self.shape, workers=-1).astype(np.float32) * self.vol

    def energies(self, B, tilt=(0.0, 0.0)):
        """Electrostatic energy and unscaled overlap on the grid (eV; overlap to be multiplied by A)."""
        tilt = tuple(np.round(tilt, 6)); B = float(B)
        if tilt not in self._fields:
            if any(tilt):
                R = np.linalg.inv(rotation(tilt)); g = lambda q: q.interp_at(self.lvec, self.shape, rot=R, rot_center=np.zeros(3)).array
                rho, V = g(self.rho), g(self.V)
            else: rho, V = self.rho.array, self.V.array
            if len(self._fields) > 3: self._fields.pop(next(iter(self._fields)))
            self._fields[tilt] = dict(rho=rho, es=-self._corr(self.hat(V), self.dtip_hat), ov={})
        f = self._fields[tilt]
        if B not in f["ov"]:
            if B not in self.tip_hat: self.tip_hat[B] = self.hat(np.maximum(self.tip, 0) ** B).conj()
            if len(f["ov"]) > 3: f["ov"].pop(next(iter(f["ov"])))
            f["ov"][B] = self._corr(self.hat(np.maximum(f["rho"], 0) ** B), self.tip_hat[B])
        return f["es"], f["ov"][B]

    def set_force(self, A=18.0, B=1.0, tilt=(0.0, 0.0), es=1.0):
        key = (A, B, *tilt, es)
        if key == self._ff: return
        from ppafm import common
        Ees, Eov = self.energies(B, tilt); ff = self.afm.forcefield; X = self.X @ rotation(tilt).T
        REA = common.getAtomsREA(8, self.Z, self.afm.typeParams, alphaFac=-1.0)
        ff.setPP(8); ff.atoms = np.c_[X, 0 * self.Z]; ff.prepareBuffers(ff.atoms, common.REA2LJ(REA), REAs=REA, Zs=self.Z)
        E = self.Grid(es * Ees + A * Eov, self.lvec); E.grad(scale=[-1.0, -1.0, -1.0, 1.0], array_out=ff.cl_FE, order="F"); ff.add_dftd3(params="PBE"); ff.queue.finish()
        E.release(keep_on_host=False); self.afm.prepareScanner(); self._ff = key

    def __call__(self, k=0.25, A=18.0, B=1.0, tilt=(0.0, 0.0), es=1.0):
        self.set_force(A, B, tuple(tilt), es); self.afm.setStiffness([k, k, 0.0, 30.0]); return self.afm.evalAFM()
