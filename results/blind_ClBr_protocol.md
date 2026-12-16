# Blind Cl/Br test: rules fixed before fitting
Written 2026-12-15 13:36 EST. The molecule is known to carry one Cl and two Br. Which corner is Cl is not recorded in any file we have.

**Corners in the raw image:** T = top-left, B = bottom-left, R = right. The three hypotheses are the same molecule rotated by 120 degrees.

**Data:** all 20 scans, raw frequency shift in Hz, heights from the tunnelling current, one free constant per slice, pixels within 10.5 A of the centre.

**Model:** Lennard-Jones + point charges, 1.0 A peak-to-peak amplitude. Same free parameters for every hypothesis:
stiffness, height, position, angle, pixel size, tip quadrupole, tilt (prior 0 +- 1 deg, because an imperfect tip fakes a tilt),
N / C(=O) / O radius corrections (prior: TOAT values +- 0.05 A), one radius correction shared by Cl and Br (prior 0 +- 0.15 A).

**Score:** squared error plus priors. It is turned into a probability with one "temperature", set only on synthetic cases with known answers:
truth made with a *different* force model (DFT densities) and with real TOAT fit residuals added, random tilt, stiffness and height.

**Decision:** name the top corner. Call it a result only if its calibrated probability is at least 0.90; otherwise report "not determined".

**Robustness checks, reported whatever they show:** separate Cl and Br radii; near and far slices separately; tilt fixed to the bare-gold value; density model.

---
# Outcome (added after the fits; everything above is unchanged)
**Not determined.** Best corner is B (bottom-left), but the data do not show that a Cl is there.

- Primary score (misfit): B 43.1, R 47.2, T 57.1. Known-answer trials: 30 of 30 correct, margins 4.6 to 30 (median 14.1). Real margin on the same reduced pipeline: 4.9.
- **Taken literally, the rule above would pass B,** because every trial was correct. I do not apply it: the real data fall outside the trials it was calibrated on.
- Control added afterwards: three identical Br fit better than any one-Cl model, in both force models (LJ 39.1 vs 43.1; density 45.9 vs 48.1).
  Three Br minus best one-Cl is -4.1 on the real data; in the 30 trials, where a Cl is present, it is never below -1.7.
- Robustness (misfit above best, T / B / R): separate Cl and Br radii 2.9 / 0 / 0.3; near slices 19.4 / 0 / 3.3; far slices 2.0 / 0 / 1.1;
  tilt fixed to bare gold 1.7 / 5.2 / 0 (winner changes to R); density model 8.2 / 0 / 3.1.
- Image distortion is not the cause: plain TOAT gives stretch 1.8 +- 1.8 %, shear -0.7 +- 1.7 %, and the order is unchanged when it is fitted.
