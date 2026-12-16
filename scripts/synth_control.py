"""Known-answer trials again: does the three-Br model ever beat the true one-Cl model? Same seeds and data as synth_blind.py. (Added after the protocol.)"""
import json, sys, time, numpy as np, blind as B, run_blind as RB, synth_blind as Q, simfit as S
from controls_blind import same_halogen
T, C = B.DENS(), same_halogen(35); d = json.load(open(S.ROOT + "/results/blind_synthetic.json")); t0 = time.time(); p0 = np.r_[.4, 3.5, 0, 0, 0, Q.px, 0, 0, 0, B.toat_prior(), -.1, -.1]


def three_br(D):
    r = B.fit(C, D, Q.hs, Q.ps, p0, B.FREE, sigma=RB.SIG, nfev=12); o = B.fit(C, D, Q.hs, Q.ps, np.r_[r["p"][:4], r["p"][4], r["p"][5:]], B.FREE, sigma=RB.SIG, nfev=8); return min(r["cost"], o["cost"])


Y = Q.Y[Q.SL][:, Q.PS]; d["real_3Br"] = three_br(Y - Y.mean(1, keepdims=True)); print("real data: 3Br cost minus best one-Cl cost", round(d["real_3Br"] - min(d["real"].values()), 2), flush=True)
for i, r in enumerate(d["trials"]):
    g = np.random.default_rng(100 + i); true = B.CORNER[g.integers(3)]; assert true == r["true"]; a = dict(R=0., T=240., B=120.)[true] + g.normal(0, 4); p = np.r_[g.uniform(.25, .55), g.normal(3.15, .06), g.normal(0, 2, 2), a, g.uniform(.1, .102), g.normal(0, .7, 2), g.normal(.4, .15), g.normal(-1.43, .25), 0, 0, 0, 0]
    D = B.predict(T, p, Q.hs, Q.ps) + Q.error_field(g, d["scale"]) + g.normal(0, .05, (len(Q.SL), len(Q.ps))); D -= D.mean(1, keepdims=True); r["cost_3Br"] = three_br(D); json.dump(d, open(S.ROOT + "/results/blind_synthetic.json", "w"), indent=1)
x = np.array([r["cost_3Br"] - min(r["cost"].values()) for r in d["trials"]]); m = np.array([sorted(r["cost"].values())[1] - min(r["cost"].values()) for r in d["trials"]]); ok = np.array([r["win"] == r["true"] for r in d["trials"]])
print(f"[{time.time() - t0:.0f}s] trials {len(x)}, correct {ok.sum()}; margins min {m.min():.1f} median {np.median(m):.1f}"); print("3Br minus best one-Cl, sorted:", np.sort(x).round(1).tolist()); print("3Br wins in", int((x < 0).sum()), "trials")
