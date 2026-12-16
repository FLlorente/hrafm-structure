"""Tilt of the surface against the scan plane, from the bare metal around the molecule (no simulation involved).

Outside the molecule df(x, y) = a + gx x + gy y + radial tail. A higher surface has the same effect as a lower tip, so slope = -(gx, gy) / (da/dz)."""
import json, sys, numpy as np
from scipy import ndimage as ndi
import rawdata as R, simfit as S


def measure(name, rin, centre=None):
    H = json.load(open(f"{S.ROOT}/results/height_{name}.json")); s = R.series(name); out = []; px = s[H["scans"][0]]["meta"]["px"]
    for k, z, sh in zip(H["scans"], H["z"], H["shift"]):
        e = s[k]; new = ndi.binary_erosion(np.abs(e["z"] - e["meta"]["zset"]) < .004, iterations=6); I = ndi.gaussian_filter(np.where(new, -e["I"], 0), 2); c = ndi.center_of_mass(I > .35 * np.percentile(I[new], 99.5))
        yy, xx = np.indices(new.shape); dx, dy = (xx - c[1]) * px, (yy - c[0]) * px; r = np.hypot(dx, dy); m = new & (r > rin); A = np.c_[np.ones(m.sum()), dx[m], dy[m], 1 / r[m]**4, 1 / r[m]**6]
        # blocks of rows guard against slow line-to-line changes being read as tilt with tiny error
        q = np.linalg.lstsq(A, e["df"][m], rcond=None)[0]; out.append((z, q[0], q[1], q[2], *c))
    return np.array(out)


if __name__ == "__main__":
    for name, rin in [("TOAT_exp", 10.5), ("TOAT-Cl-2Br", 11.5)]:
        for r in (rin, rin + 1.5):
            o = measure(name, r); z, a, gx, gy = o[:, :4].T; d = np.gradient(np.polyval(np.polyfit(z, a, 2), z), z) if len(set(z)) == len(z) else np.polyval(np.polyder(np.polyfit(z, a, 2)), z); sx, sy = -gx / d, -gy / d
            print(f"{name} r>{r}: da/dz {d.mean():.2f} Hz/A; slope per column {np.degrees(sx.mean()):+.2f} +- {np.degrees(sx.std()):.2f} deg, per row {np.degrees(sy.mean()):+.2f} +- {np.degrees(sy.std()):.2f} deg")
    f = json.load(open(S.ROOT + "/results/fit_raw_TOAT.json"))
    for key in ("LJ amp1.0 current free4", "LJ amp1.0 current free1", "density amp1.0 current free2"):
        p = f[key]["p"]; a, b, g = p[6], p[7], np.deg2rad(p[4]); print(f"TOAT image fit, {key}: slope per column {-a * np.sin(g) - b * np.cos(g):+.2f} deg, per row {a * np.cos(g) - b * np.sin(g):+.2f} deg")
