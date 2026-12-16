"""Smoke test: simulate PTCDA with ppafm and show it beside measured slices. By-eye check only, nothing is fitted."""
import glob, re, time
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors
import ppafm_gpu
from ppafm.ocl.AFMulator import AFMulator

ROOT = Path(__file__).resolve().parents[1]
m = Chem.AddHs(Chem.MolFromSmiles("O=C1OC(=O)c2ccc3c4ccc5C(=O)OC(=O)c6ccc(c7ccc1c2c37)c4c56"))
assert rdMolDescriptors.CalcMolFormula(m) == "C24H8O6"
AllChem.EmbedMolecule(m, randomSeed=0); AllChem.MMFFOptimizeMolecule(m, maxIters=5000)
AllChem.ComputeGasteigerCharges(m)
q = np.array([a.GetDoubleProp("_GasteigerCharge") for a in m.GetAtoms()])
Z = np.array([a.GetAtomicNum() for a in m.GetAtoms()])
X = m.GetConformer().GetPositions(); X -= X.mean(0)
X = X @ np.linalg.svd(X, full_matrices=False)[2].T          # long axis x, molecular plane z=0
print("out-of-plane spread (A):", np.ptp(X[:, 2]).round(3))

print("OpenCL:", ppafm_gpu.init())
L, nz, dz, steps = 12.5, 30, 0.1, 10                         # amplitude = steps*dz = 1.0 A peak-to-peak
afm = AFMulator(pixPerAngstrome=10, scan_dim=(200, 200, nz), scan_window=((-L, -L, 5.8), (L, L, 5.8 + nz * dz)),
                iZPP=8, QZs=[0.1, 0, -0.1, 0], Qs=[-10, 20, -10, 0], df_steps=steps, tipR0=[0, 0, 3.0],
                tipStiffness=[0.25, 0.25, 0.0, 30.0], npbc=(0, 0, 0), f0Cantilever=30210, kCantilever=1800)
afm(X, Z, q); t = time.time(); df = afm(X, Z, q); t = time.time() - t
print("stack", df.shape, "finite", np.isfinite(df).all(), "df range (Hz) %.1f..%.1f" % (df.min(), df.max()), "time/stack %.3f s" % t)

fs = sorted(glob.glob(str(ROOT / "data/raw/extracted/HRAFM-exp-images/PTCDA/*.png")), key=lambda f: int(re.search(r"_Z(\d+)", f)[1]))
idx = np.linspace(0, df.shape[2] - 1, 6).astype(int)
fig, ax = plt.subplots(2, 6, figsize=(15, 5.4))
for a, k in zip(ax[0], idx): a.imshow(df[:, :, k].T, cmap="gray", origin="lower"); a.set_title(f"sim slice {k}", fontsize=9)
for a, f in zip(ax[1], [fs[i] for i in (0, 4, 7, 9, 11, 12)]): a.imshow(Image.open(f).convert("L"), cmap="gray"); a.set_title("exp " + re.search(r"Z\d+", f)[0], fontsize=9)
for a in ax.flat: a.axis("off")
plt.tight_layout(); plt.savefig(ROOT / "results/check_ppafm_PTCDA.png", dpi=100)
