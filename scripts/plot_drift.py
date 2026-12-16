"""Figure: the current as a height gauge, and raw TOAT data against the simulation using those heights. Also tests the oscillation amplitude."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import altimeter as A, fit_raw as Q, simfit as S
amps = {}
p0 = np.array(json.load(open(S.ROOT + "/results/fit_raw_TOAT.json"))["LJ amp1.0 current free4"]["p"])
import os; F = S.ROOT + "/results/fit_raw_TOAT_amp.json"
if os.path.exists(F): amps = {float(k): v for k, v in json.load(open(F)).items()}
else:
    for a in (0.6, 1.0, 1.4):
        m = Q.LJ(a); c = [np.r_[p0[0], p0[1] + d, p0[2:]] for d in (-.1, 0, .1)]; amps[a] = Q.fit(m, Q.CURRENT, 4, starts=c, nfev=20)
        print(f"amp {a} A peak-to-peak: corr {np.mean(amps[a]['corr']):.4f} rms {np.mean(amps[a]['rms']):.3f} Hz", flush=True)
    json.dump(amps, open(F, "w"), indent=1)
b = min(amps, key=lambda a: np.mean(amps[a]["rms"])); r = amps[b]; B = Q.images(Q.LJ(b), np.array(r["p"]), Q.CURRENT)
s, new = A.stack("TOAT-Cl-2Br"); _, G = A.gains(s, new); ks = list(G); t = np.array([s[k]["meta"]["t"] for k in ks]) / 3600; t -= t[0]; z = np.array([s[k]["meta"]["zset"] for k in ks]); y = np.log([G[k]["g"] for k in ks]); M = np.c_[np.ones_like(z), z, t]; c = np.linalg.lstsq(M, y, rcond=None)[0]
fig = plt.figure(figsize=(13, 7.6)); gs = fig.add_gridspec(3, 10, height_ratios=[1.35, 1, 1], hspace=.55)
a = fig.add_subplot(gs[0, :4]); a.plot(z, y, "o", color="#2a6fbb", label="against label"); a.plot(z - c[2] / -c[1] * t, y, "s", color="#d1602b", label="after removing steady drift"); a.set_xlabel("height (Å)"); a.set_ylabel("ln(current ratio)"); a.set_title(f"TOAT-Cl-2Br: drift {c[2] / -c[1]:.2f} Å/h, decay {-c[1]:.2f} per Å", fontsize=10); a.legend(frameon=False, fontsize=8)
a = fig.add_subplot(gs[0, 6:]); H = Q.H; lab = np.array(H["label"]) - H["label"][0]; a.plot(lab, lab, "--", color="0.6", label="if labels were right"); a.plot(lab, H["z"], "o-", color="#d1602b", label="from current"); a.set_xlabel("labelled height change (Å)"); a.set_ylabel("true height change (Å)"); a.set_title("TOAT: 0.47 Å moved, 1.10 Å labelled", fontsize=10); a.legend(frameon=False, fontsize=8)
for j, i in enumerate((0, 2, 4, 6, 9)):
    for row, im in ((1, Q.YS[i]), (2, B[i])):
        a = fig.add_subplot(gs[row, 2 * j:2 * j + 2]); d = im - im[Q.W].mean(); v = np.percentile(abs((Q.YS[i] - Q.YS[i][Q.W].mean())[Q.W]), 99); a.imshow(d[20:190, 20:190], cmap="gray", vmin=-v, vmax=v); a.set_xticks([]); a.set_yticks([])
        if row == 1: a.set_title(f"+{abs(H['z'][i]):.2f} Å (label +{lab[i]:.1f})", fontsize=9)
        else: a.set_title(f"corr {r['corr'][i]:.2f}, error {r['rms'][i]:.2f} Hz", fontsize=9)
        if j == 0: a.set_ylabel("measured" if row == 1 else "simulated")
plt.savefig(S.ROOT + "/results/drift_and_TOAT_fit.png", dpi=90, bbox_inches="tight")
