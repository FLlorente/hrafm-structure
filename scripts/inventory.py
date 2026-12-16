import csv, os, sys
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import gxsm
R = os.path.join(os.path.dirname(__file__), "../results"); rows = []
for t in gxsm.TARGETS:
    F, I = gxsm.stack(t), gxsm.stack(t, "Xp-MixmIn-0mITunnel")
    for s, f in F.items():
        d = f["data"]; ok = np.isfinite(d) & (d != 0)
        rows.append([t, s, round(f["z"], 2), round(f["bias"], 3), d.shape[1], d.shape[0], round(f["dx"], 4), round(f["rx"], 1), round(f["x0"], 1), round(f["y0"], 1),
                     round(100 * ok.mean()), *np.round(np.percentile(d[ok], [1, 50, 99]), 2), s in I, I[s]["unit"] if s in I else ""])
    n = len(F); fig, ax = plt.subplots(4, (n + 1) // 2, figsize=(1.6 * ((n + 1) // 2), 7))
    for a in ax.flat: a.axis("off")
    for j, (s, f) in enumerate(F.items()):
        c = j % ((n + 1) // 2); r = 2 * (j // ((n + 1) // 2))
        for q, S in ((0, F), (1, I)):
            if s not in S: continue
            d = S[s]["data"]; v = d[np.isfinite(d) & (d != 0)]; ax[r + q, c].imshow(d, cmap="gray", vmin=np.percentile(v, 1), vmax=np.percentile(v, 99))
            ax[r + q, c].set_title(f"{s} {'df' if q == 0 else 'I'} z={f['z']:.2f}", fontsize=6)
    plt.tight_layout(pad=.3); plt.savefig(f"{R}/raw_{t}.png", dpi=90); plt.close()
H = "target scan z_A bias_V nx ny px_A range_A x0_A y0_A filled_pct df_p1 df_p50 df_p99 has_current I_unit".split()
with open(f"{R}/stack_inventory.csv", "w", newline="") as g: w = csv.writer(g); w.writerow(H); w.writerows(rows)
print(*H); [print(*r) for r in rows]
