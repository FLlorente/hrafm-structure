"""Measured vs fitted vs residual for both known molecules."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import simfit as S, fit_toat as T, fit_types as F, fit_ptcda as P
sim = S.Simulator(amp=1.0)
pt = np.array(json.load(open(S.ROOT + "/results/fit_toat_types.json"))["radius"]["p"]); pp = np.array(json.load(open(S.ROOT + "/results/fit_ptcda.json"))["free"]["p"])
Bt = S.render(sim, F.volume(sim, pt, "radius"), pt[2] + T.zl - T.zmin, (T.h, T.w), pt[6], pt[3:6], pt[9:11], zref=pt[2]); Bp = P.images(sim, pp)


def panel(A, B, W, idx, title, lab):
    fig, ax = plt.subplots(3, len(idx), figsize=(2.3 * len(idx), 7.2))
    for c, i in enumerate(idx):
        m = W[i] if W.ndim == 3 else W; a, b = (A[i] - A[i][m].mean()) / A[i][m].std(), (B[i] - B[i][m].mean()) / B[i][m].std()
        r = np.corrcoef(a[m], b[m])[0, 1]
        ax[0, c].imshow(a, cmap="gray", vmin=-2.5, vmax=2.5); ax[0, c].set_title(lab(i), fontsize=9)
        ax[1, c].imshow(b, cmap="gray", vmin=-2.5, vmax=2.5); ax[1, c].set_title(f"fit, corr {r:.2f}", fontsize=9)
        ax[2, c].imshow(np.where(m, a - r * b, np.nan), cmap="RdBu_r", vmin=-2, vmax=2)
    for a, t in zip(ax[:, 0], ["measured", "simulated", "measured - simulated"]): a.set_ylabel(t)
    for a in ax.flat: a.set_xticks([]); a.set_yticks([])
    fig.suptitle(title, fontsize=11); plt.tight_layout(pad=.5); plt.savefig(f"{S.ROOT}/results/fit_{title.split()[0]}.png", dpi=80); plt.close()


panel(T.A, Bt, F.W, [0, 2, 4, 6, 8, 9], "TOAT best fit (far to close)", lambda i: f"z = {T.zl[i]:.2f} A")
panel(P.G, Bp, P.W, [0, 3, 6, 8, 10, 12], "PTCDA best fit (far to close); neighbours masked in score", lambda i: f"slice Z{i}")
