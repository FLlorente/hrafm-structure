"""Fit ppafm tip settings, height and pose to measured stacks of known molecules.

Images are 8-bit and individually rescaled, so each slice is compared by correlation (free gain and offset per slice).
Filtered images ("XLogr8") are a linear filter of the raw data; the same filter is applied to the simulation.
"""
import glob, os, re
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
EXP = os.path.join(ROOT, "data/raw/extracted/HRAFM-exp-images")
SMILES = {"PTCDA": ("O=C1OC(=O)c2ccc3c4ccc5C(=O)OC(=O)c6ccc(c7ccc1c2c37)c4c56", "C24H8O6"),
          "BENZENE": ("c1ccccc1", "C6H6"),
          "TOAT-Cl-2Br": ("O=c1c2cc(Cl)cc3c(=O)c4cc(Br)cc5c(=O)c6cc(Br)cc1c6n(c23)c45", "C21H6Br2ClNO3"),
          "TOAT": ("O=c1c2cccc3c(=O)c4cccc5c(=O)c6cccc1c6n(c23)c45", "C21H9NO3")}
LOG_S, LOG_K = 3.561, 44.669     # pixels; fitted to raw/filtered pairs in the Zenodo archive, R2 = 0.9996


def authors_filter(img, scale=1.0):
    """GXSM display filter. `scale` = (pixel size of img) / (pixel size of the measured image)."""
    s = LOG_S / scale
    return ndi.gaussian_filter(img, s) - LOG_K / scale**2 * ndi.gaussian_laplace(img, s)


def molecule(name):
    smi, formula = SMILES[name]; m = Chem.AddHs(Chem.MolFromSmiles(smi))
    assert rdMolDescriptors.CalcMolFormula(m) == formula, rdMolDescriptors.CalcMolFormula(m)
    AllChem.EmbedMolecule(m, randomSeed=0); AllChem.MMFFOptimizeMolecule(m, maxIters=5000)
    p = AllChem.MMFFGetMoleculeProperties(m)
    q = np.array([p.GetMMFFPartialCharge(i) for i in range(m.GetNumAtoms())])
    X = m.GetConformer().GetPositions(); X -= X.mean(0); X = X @ np.linalg.svd(X, full_matrices=False)[2].T
    return X, np.array([a.GetAtomicNum() for a in m.GetAtoms()]), q


def load(name):
    """Measured stack ordered from far to close: images (n, y, x), valid-pixel mask, z in angstrom or None."""
    if name == "PTCDA":
        fs = sorted(glob.glob(EXP + "/PTCDA/*.png"), key=lambda f: int(re.search(r"_Z(\d+)", f)[1])); z = None
    else:
        fs = sorted(glob.glob(EXP + "/TOAT_exp/*.png"))[::-1]
        z = np.array([13.85, 13.95, 14.05, 14.25, 14.35, 14.45, 14.55, 14.65, 14.75, 14.95])[::-1]   # printed labels
    A = np.array([np.array(Image.open(f).convert("RGB"), float) for f in fs])
    red = np.abs(A[..., 0] - A[..., 1]) > 12
    return A[..., 1], ~np.array([ndi.binary_dilation(r, iterations=5) for r in red]), z


class Simulator:
    """df(x, y, z) around a molecule at the origin. z is measured from the molecular plane to the relaxed-tip rest position."""

    def __init__(self, half=12.0, step=0.15, z=(2.2, 7.2), amp=1.0):
        import ppafm_gpu
        from ppafm.ocl.AFMulator import AFMulator
        ppafm_gpu.init()
        self.R0, self.dz, self.half, self.step = 3.0, 0.1, half, step
        n, nz = int(round(2 * half / step)), int(round((z[1] - z[0]) / self.dz))
        self.steps = int(round(amp / self.dz)); self.n = n
        self.afm = AFMulator(pixPerAngstrome=8, scan_dim=(n, n, nz), iZPP=8, df_steps=self.steps, tipR0=[0, 0, self.R0], npbc=(0, 0, 0),
                             scan_window=((-half, -half, z[0] + self.R0), (half, half, z[1] + self.R0)), f0Cantilever=30210, kCantilever=1800)
        m = nz - self.steps + 1                                   # slices run from far to close; z at the oscillation midpoint
        self.z = z[1] - self.dz * (np.arange(m) + self.steps / 2)

    def __call__(self, X, Z, q, k=0.25, qf=1.0, tilt=(0.0, 0.0), REAs=None):
        """qf scales the default tip quadrupole; tilt in degrees about x and y."""
        a, b = np.deg2rad(tilt); R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]) @ \
            np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
        self.afm.setStiffness([k, k, 0.0, 30.0]); self.afm.setQs([-10 * qf, 20 * qf, -10 * qf, 0], [0.1, 0, -0.1, 0])
        return self.afm(X @ R.T, Z, q, REAs=REAs)


def render(sim, df, z, shape, px, pose, drift=(0, 0), filt=True, zref=0.0):
    """Resample a simulated volume onto measured pixels. pose = (x px, y px, angle deg); drift in px per angstrom of z."""
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(float); c, s = np.cos(np.deg2rad(pose[2])), np.sin(np.deg2rad(pose[2])); out = []
    for zi in z:
        dx, dy = (xx - pose[0] - drift[0] * (zi - zref)) * px, (yy - pose[1] - drift[1] * (zi - zref)) * px
        u, v = (c * dx + s * dy + sim.half) / sim.step, (-s * dx + c * dy + sim.half) / sim.step
        t = (sim.z[0] - zi) / sim.dz; i = int(np.clip(np.floor(t), 0, len(sim.z) - 2)); w = t - i
        im = ndi.map_coordinates((1 - w) * df[:, :, i] + w * df[:, :, i + 1], [u, v], order=1, mode="nearest")
        out.append(authors_filter(im) if filt else ndi.gaussian_filter(im, 1.0))
    return np.array(out)


def corr(a, b, m):
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))
