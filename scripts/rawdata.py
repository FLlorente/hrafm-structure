"""Raw GXSM files from the challenge folder (uploaded Dec 15): frequency shift (Hz), current, and recorded tip height per scan."""
import glob, os, re
import numpy as np, netCDF4 as nc
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/raw/bnlbox_20261215/unpacked")
CH = dict(df="Xp-McBSP-Freq", I="Xp-MixmIn-0mITunnel", z="M-Xp-Topo")


def read(p):
    with nc.Dataset(p) as d:
        g = lambda k: float(np.ma.filled(d[k][...], np.nan)) if k in d.variables else np.nan
        a = np.ma.filled(d["FloatField"][0, 0], np.nan).astype(float) * g("dz"); s = "sranger_mk2_hwi_"; j = "JSON_RedPACPALL_"
        m = dict(unit=getattr(d["dz"], "unit", "?"), px=g("dx"), zset=g(s + "z_setpoint"), bias=g(s + "bias"), level=g(s + "mix0_mix_level"), iset=g(s + "mix0_set_point"), mode=g(s + "mix0_current_mix_transform_mode"),
                 CI=g(s + "z_servo_CI"), sx=g(s + "slope_x"), sy=g(s + "slope_y"), amp=g(j + "AMPLITUDE_FB_SETPOINT"), vol=g(j + "VOLUME_MONITOR"), f0=g(j + "FREQUENCY_CENTER"), t=g("t_start"), zpiezo=g("opt_zpiezo_av"))
    return a, m


def series(name):
    """{scan number: dict(df=, I=, z=, meta)}; unscanned rows are NaN."""
    out = {}
    for p in sorted(glob.glob(f"{RAW}/{name}/*-{CH['df']}.nc")):
        k = int(re.search(r"(\d+)-Xp-McBSP", p)[1]); e = {}
        for c, s in CH.items():
            q = p.replace(CH["df"], s)
            if os.path.exists(q): e[c], m = read(q); e["unit_" + c] = m["unit"]; e["meta"] = m if c == "df" else e["meta"]
        out[k] = e
    return dict(sorted(out.items(), key=lambda t: t[1]["meta"]["t"]))
