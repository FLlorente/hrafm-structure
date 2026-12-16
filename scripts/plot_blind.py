"""Figure for the Cl/Br test."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import rawdata as R, simfit as S
J = lambda f: json.load(open(f"{S.ROOT}/results/{f}.json")); H, C, T = J("height_TOAT-Cl-2Br"), J("blind_controls"), J("blind_synthetic"); s = R.series("TOAT-Cl-2Br"); BLUE, OR = "#2a6fbb", "#d1602b"
fig, ax = plt.subplots(1, 4, figsize=(16, 4), gridspec_kw=dict(width_ratios=[1, 1, 1.35, 1.35]))
for a, k in zip(ax, (412, 427)):
    i = H["scans"].index(k); d = np.roll(s[k]["df"], H["shift"][i], (0, 1))[100:290, 105:305]; a.imshow(d, cmap="gray", vmin=np.percentile(d, .5), vmax=np.percentile(d, 99.7)); a.set_xticks([]); a.set_yticks([]); a.set_title(f"measured, true height {H['z'][i]:+.2f} Å", fontsize=10)
    for n, g in (("T", 245), ("B", 125), ("R", 5)): a.text(196.3 - 105 + 84 * np.cos(np.deg2rad(g)), 194.9 - 100 + 84 * np.sin(np.deg2rad(g)), n, color=OR, fontsize=13, ha="center", va="center", weight="bold")
n = ["Cl at T", "Cl at B", "Cl at R", "3Br", "3Cl"]
for j, (m, lab, c) in enumerate((("LJ", "simple model", BLUE), ("density", "DFT density model", OR))): v = np.array([C[f"{m} {k}"]["cost"] for k in n]); ax[2].bar(np.arange(5) + .4 * j - .2, v - v.min(), .36, color=c, label=lab)
ax[2].set_xticks(range(5), n); ax[2].set_ylabel("misfit above the best model"); ax[2].legend(frameon=False, fontsize=9); ax[2].set_title("real data: no one-Cl model is best", fontsize=10)
t = [r for r in T["trials"] if "cost_3Br" in r]; mar = lambda c: sorted(c.values())[1] - min(c.values()); ax[3].plot([mar(r["cost"]) for r in t], [r["cost_3Br"] - min(r["cost"].values()) for r in t], "o", color=BLUE, label=f"{len(t)} trials with a real Cl"); ax[3].plot(mar(T["real"]), T["real_3Br"] - min(T["real"].values()), "*", color=OR, ms=17, label="real data"); ax[3].axhline(0, color=".5", lw=.8)
ax[3].set_xlabel("margin between best and second corner"); ax[3].set_ylabel("misfit of 3Br minus best one-Cl"); ax[3].legend(frameon=False, fontsize=9); ax[3].set_title("below 0: three equal Br fit better", fontsize=10)
for a in ax[2:]: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(S.ROOT + "/results/blind_ClBr.png", dpi=90)
