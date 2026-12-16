"""Read GXSM NetCDF scans. Field value * dz = physical value in `unit`."""
import glob, os, re
import numpy as np, netCDF4 as nc

MAPS = os.path.join(os.path.dirname(__file__), "../data/raw/zenodo_18891055/maps")
TARGETS = {"meteorite0": ("M0", 591, 596), "meteorite1": ("M1", 600, 624), "meteorite2": ("M5", 760, 796)}


def load(path):
    with nc.Dataset(path) as d:
        g = lambda k: float(np.ma.filled(d[k][...], np.nan)) if k in d.variables else np.nan  # crops lack z and bias
        f = d["FloatField"]
        return dict(data=np.ma.filled(f[0, 0], np.nan).astype(float) * g("dz"), unit=getattr(d["dz"], "unit", "?"),
                    z=g("sranger_mk2_hwi_z_setpoint"), bias=g("sranger_mk2_hwi_bias"), dx=g("dx"), dy=g("dy"),
                    x0=g("offsetx"), y0=g("offsety"), rx=g("rangex"), ry=g("rangey"))


def stack(target, channel="Xp-McBSP-Freq"):
    m, a, b = TARGETS[target]; out = {}
    for p in glob.glob(f"{MAPS}/{m}/*-{channel}.nc"):
        k = re.search(r"Ar5x-(\d+)-", p)
        if k and a <= int(k[1]) <= b: out[int(k[1])] = load(p)
    return dict(sorted(out.items()))


def crops(target):
    """Authors' cropped frequency-shift images (Hz), with z and bias taken from the full frames."""
    full, out = stack(target), stack(target, "Xp-McBSP-FreqX1")
    for s, f in out.items(): f["z"], f["bias"] = full[s]["z"], full[s]["bias"]
    return out
