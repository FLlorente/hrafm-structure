"""Simulator error from the TOAT fit: residual maps (Hz) and how many data points act as one independent point."""
import json, numpy as np
import simfit as S, fit_raw as Q


def residual_maps():
    p = np.array(json.load(open(S.ROOT + "/results/fit_raw_TOAT.json"))["LJ amp1.0 current free4"]["p"]); B = Q.images(Q.LJ(1.0), p, Q.CURRENT); return np.array([(y - b) - (y - b)[Q.W].mean() for y, b in zip(Q.YS, B)]), p


if __name__ == "__main__":
    E, p = residual_maps(); w = Q.W.astype(float); pad = (400, 400); f = lambda a: np.fft.rfft2(a, pad); nw = np.fft.irfft2(abs(f(w))**2, pad); n = len(E); C = np.zeros((n, n)); v = np.array([(e[Q.W]**2).mean() for e in E])
    ac = sum(np.fft.irfft2(abs(f(e * w))**2, pad) for e in E) / n / np.maximum(nw, 1) / v.mean(); r = np.hypot(*np.meshgrid(np.fft.fftfreq(400, 1 / 400), np.fft.fftfreq(400, 1 / 400))) * Q.PX
    prof = [ac[(r >= a) & (r < a + .25)].mean() for a in np.arange(0, 5, .25)]; first = next(i for i, c in enumerate(prof) if c < .05); area = ac[r < first * .25].sum()                # pixels of 0.1 A
    R = np.corrcoef([e[Q.W] for e in E]); lam = np.linalg.eigvalsh(R); neff = lam.sum()**2 / (lam**2).sum()
    print("residual rms per slice", np.sqrt(v).round(2).tolist()); print("radial correlation", np.round(prof, 2).tolist()); print(f"correlated patch {area * Q.PX**2:.2f} A^2, effective independent slices {neff:.1f} of {n}"); print("slice correlation, neighbours", np.round(np.diag(R, 1), 2).tolist())
    np.savez(S.ROOT + "/results/toat_residuals.npz", E=E, W=Q.W, h=Q.CURRENT, centre=[p[3], p[2]], patch=area * Q.PX**2, neff=neff)
