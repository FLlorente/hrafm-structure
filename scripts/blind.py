"""Which corner of TOAT-Cl-2Br is Cl? Rules: results/blind_ClBr_protocol.md (written before any fit)."""
import json, os, sys, time, warnings
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
import simfit as S, rawdata as R
from fit_raw import jacobian
warnings.filterwarnings("ignore")
NAME = "TOAT-Cl-2Br"; ROI = 10.5; CORNER = ["R", "T", "B"]
BASE = ["k", "z0", "x", "y", "ang", "px", "tx", "ty", "qf", "rN", "rCO", "rO", "rCl", "rBr"]
LO = np.array([.05, 2.6, -12, -12, -999, .095, -5, -5, -4, -.6, -.6, -.6, -.8, -.8]); HI = np.array([2., 4.6, 12, 12, 999, .106, 5, 5, 4, .4, .4, .4, .8, .8]); SC = np.array([.1, .1, 1, 1, 2, .002, 1, 1, .5, .05, .05, .05, .05, .05])


def toat_prior():
    p = json.load(open(S.ROOT + "/results/fit_raw_TOAT.json"))["LJ amp1.0 current free4"]["p"]; return np.array(p[9:12])


def load(NAME=NAME, ROI=ROI):
    """Aligned stack in Hz (smoothed 1 px), heights, and pixel offsets (A-free: in pixels) from the molecule centre for a 2-px grid inside the ROI."""
    H = json.load(open(f"{S.ROOT}/results/height_{NAME}.json")); s = R.series(NAME); k0 = H["scans"][0]; px = s[k0]["meta"]["px"]; ims, ok = [], []
    for k, sh in zip(H["scans"], H["shift"]):
        e = s[k]; new = np.abs(e["z"] - e["meta"]["zset"]) < .004; ok.append(np.roll(new, sh, (0, 1))); ims.append(ndi.gaussian_filter(np.roll(np.nan_to_num(e["df"]), sh, (0, 1)), 1.0))
    I = ndi.gaussian_filter(np.where(ok[0], -s[k0]["I"], 0), 2); c = np.array(ndi.center_of_mass(I > .35 * np.percentile(I[ok[0]], 99.5))); yy, xx = np.mgrid[:I.shape[0]:2, :I.shape[1]:2]
    m = (np.hypot(yy - c[0], xx - c[1]) * px < ROI) & ndi.binary_erosion(np.all(ok, 0), iterations=5)[::2, ::2]; pts = np.c_[(xx - c[1])[m], (yy - c[0])[m]].astype(float)
    Y = np.array([a[::2, ::2][m] for a in ims]); return Y - Y.mean(1, keepdims=True), np.array(H["z"]), pts, m, c, px


class LJ:
    def __init__(self, amp=1.0, name=NAME):
        import fit_types as F
        self.sim = S.Simulator(amp=amp); X, Z, q = S.molecule(name); f = f"{S.ROOT}/results/dft_geometry/{name}.npz"; self.dft = os.path.exists(f)
        if self.dft: d = np.load(f); assert (d["Z"] == Z).all(); X = d["X"]
        D = np.linalg.norm(X[:, None] - X[None], axis=-1); O = Z == 8; X = X - X[Z == 7][0]; cl = np.where(Z == 17)[0]
        if len(cl): a = -np.arctan2(X[cl[0], 1], X[cl[0], 0]); X = X @ np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]).T      # Cl along +u, so `ang` is the direction of Cl
        self.X, self.Z, self.q = X, Z, q; self.grp = [Z == 7, (Z == 6) & (D[:, O].min(1) < 1.35), O, Z == 17, Z == 35]; self.T = np.array([[F.FF[int(i) - 1][0], F.FF[int(i) - 1][1]] for i in Z]); self.O = F.Opar

    def volume(self, p):
        r = self.T[:, 0].copy()
        for g, v in zip(self.grp, p[9:14]): r[g] += v
        A = np.zeros((len(r), 4)); A[:, 0] = r + self.O[0]; A[:, 1] = np.sqrt(self.T[:, 1] * self.O[1]); A[:, 2] = -1.8
        return self.sim(self.X, self.Z, self.q, p[0], p[8], (p[6], p[7]), REAs=A.astype(np.float32))


class DENS:
    """Density model with the same parameter slots; only k, z0, pose, tilt act, plus electrostatics scale in slot qf and ln(A) in slot rN."""
    def __init__(self, amp=1.0, name=NAME):
        from fdbm import FDBM
        ab = json.load(open(S.ROOT + "/results/fdbm_AB.json")); self.sim = FDBM(name, amp=amp); self.ab = ab; X, Z = self.sim.X, self.sim.Z; cl = np.where(Z == 17)[0] if (Z == 17).any() else np.where(Z == 35)[0]; self.c = X[Z == 7][0]; self.a = np.degrees(np.arctan2(*(X[cl[0]] - self.c)[[1, 0]])) if len(cl) else 0.
    def volume(self, p): return self.sim(p[0], self.ab["A"] * np.exp(p[9]), self.ab["B"], (p[6], p[7]), p[8])


AFFINE = np.zeros(2)      # image distortion (stretch, shear) applied to the data coordinates; zero in the pre-registered analysis


def predict(model, p, h, pts, V=None):
    """Simulated df at the data points; row/column offsets of the molecule in pixels. `ang` = direction of Cl (degrees, image x to the right, y down)."""
    V = model.volume(p) if V is None else V; sim = model.sim; a = np.deg2rad(p[4] - getattr(model, "a", 0.)); cs, sn = np.cos(a), np.sin(a); d = (pts - p[2:4]) * p[5] @ np.array([[1 + AFFINE[0], AFFINE[1]], [AFFINE[1], 1 - AFFINE[0]]]); u, v = cs * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + cs * d[:, 1]
    if hasattr(model, "c"): u, v = u + model.c[0], v + model.c[1]
    t = np.clip((sim.z[0] - (p[1] + h)) / sim.dz, 0, len(sim.z) - 1.001); i = t.astype(int); w = t - i; out = []
    ix = [(u + sim.half) / sim.step, (v + sim.half) / sim.step]; need = sorted({*i, *(i + 1)}); L = {j: ndi.map_coordinates(ndi.gaussian_filter(V[:, :, j], .1 / sim.step), ix, order=1, mode="nearest") for j in need}
    B = np.array([(1 - b) * L[j] + b * L[j + 1] for j, b in zip(i, w)]); return B - B.mean(1, keepdims=True)


PRIOR_SD = np.array([np.inf] * 6 + [1., 1., np.inf, .05, .05, .05, .15, .15])


def fit(model, Y, h, pts, p0, free, shared=True, sigma=1.0, prior_mean=None, nfev=12, prior_sd=PRIOR_SD, lo=LO, hi=HI, sc=SC):
    """Weighted least squares with priors. `sigma` is the per-point error after allowing for correlated errors. shared: Cl and Br radius corrections move together."""
    p0 = np.array(p0, float); mu = np.zeros(14); mu[9:12] = toat_prior() if prior_mean is None else prior_mean[:3]; ix = [BASE.index(n) for n in free]

    def full(v):
        p = p0.copy(); p[ix] = v
        if shared: p[13] = p[12]
        return p

    def f(v): p = full(v); pr = ((p - mu) / prior_sd)[ix]; return np.r_[((Y - predict(model, p, h, pts)) / sigma).ravel(), pr]
    l, u, sc = lo[ix].copy(), hi[ix].copy(), sc[ix]
    r = least_squares(f, np.clip(p0[ix], l + 1e-6, u - 1e-6), jac=lambda v: jacobian(f, v, l, u, sc), bounds=(l, u), x_scale=sc, max_nfev=nfev); p = full(r.x); e = Y - predict(model, p, h, pts)
    return dict(p=p.tolist(), cost=float(2 * r.cost), rms=float(np.sqrt((e**2).mean())), rms_slice=np.sqrt((e**2).mean(1)).tolist(), corr=[float(np.corrcoef(a, b)[0, 1]) for a, b in zip(Y, Y - e)])


FREE = ["k", "z0", "x", "y", "ang", "px", "tx", "ty", "qf", "rN", "rCO", "rO", "rCl"]


# settings that turn the same slots into density-model parameters: qf = electrostatics scale, rN = ln(A / A_dft)
DENS_FREE = ["k", "z0", "x", "y", "ang", "px", "tx", "ty", "qf", "rN"]
def dens_settings():
    lo, hi, sc, sd = LO.copy(), HI.copy(), SC.copy(), PRIOR_SD.copy(); lo[9], hi[9], sc[9], sd[9], sc[8] = -3., 2., .1, .5, .1; return dict(lo=lo, hi=hi, sc=sc, prior_sd=sd, prior_mean=np.array([-1.43, 0, 0]), free=DENS_FREE)
