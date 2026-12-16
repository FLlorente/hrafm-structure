# Challenge 1.4: molecular structure determination from HR-AFM

Deadline: **Thu Dec 17 2026, 11:59 PM EST**. Due: ~2 min video, 1-2 page summary (Google Docs preferred), code link.
Judging: undisclosed rubric "focused on domain understanding, physical significance, and solution robustness".
Contacts: Eric Altman (Yale), Percy Zahl (BNL); both listed on the Miro card.

## The project in plain terms (for a Bayesian / UQ reader)

**The question.** Someone put an unknown molecule on a flat copper surface and took pictures of it. Which molecule is it,
and how sure are we?

**The instrument.** A needle ending in a single CO molecule sits on a stiff oscillator (30,210 Hz) and scans over the
molecule at constant height. Forces on the needle shift the oscillator's frequency; that shift, in Hz, is the pixel value.
- Very close: electron clouds resist overlapping (Pauli repulsion). Positive shift, **bright**. Atoms and bonds show up.
- Slightly further: weak attraction dominates. Negative shift, **dark**.
- The CO bends sideways as it scans, so bonds look sharper than they are and rings look distorted.

One scan gives one image at one height z. Repeating at several heights gives a stack, y(x, y, z). That stack is the data.

**The unknown.** A molecule is a graph: atoms are nodes, bonds are edges. Chemistry restricts which graphs are allowed
(carbon forms 4 bonds, nitrogen usually 3, oxygen 2, hydrogen 1). The molecules here have two parts:
- **Core:** fused flat carbon rings. Usually visible by eye.
- **Side groups ("R"):** small pieces at the edge, such as H, CH3, OH or COOH. They often stick up out of the plane,
  show as bright blobs, and are the part the paper could not determine.

**Why side groups are hard: confounding.** A blob can be bright because the atom is *higher* or because it is a *different
element*. One image cannot separate the two. How the signal changes with z helps, but may not settle it.

**As an inference problem.**
| Inference term | Here |
|---|---|
| Data D | Image stack; tunneling current as a second channel |
| Discrete hypothesis M | Molecular graph: core + choice of side groups |
| Continuous parameters | 3D shape of the molecule, tilt on the surface |
| Nuisance parameters | Tip stiffness, tip charge, oscillation amplitude, z offset per scan series, drift |
| Forward model | ppafm: structure in, simulated image stack out |
| Prior p(M) | Bonding rules, plus the mass-spec formula list (bulk sample, so weak for one molecule) |
| Target | p(M given D), and a marginal probability for each side group |

So this is Bayesian model selection with a simulator, over a discrete set we have to build ourselves.

**Example.** The paper's structure for molecule 5 has two R sites. With 7 options per site that is 49 candidates, before
counting 3D orientations. We simulate each one, compare it with the 6 measured slices, and report something like
"site 1: 70% CH3, 25% OH" (illustrative numbers), not a single drawing.

**Where the statistics can go wrong.**
- **Misspecified simulator.** ppafm is approximate, and its errors are spatially correlated. Treating pixels as independent
  would give absurdly confident posteriors. The error model has to be learned from the known molecules.
- **Open model set.** The true molecule may not be on our list, so we need explicit mass on "none of these".
- **Few test cases.** Only four known molecules, so calibration claims must be modest.

## What is asked
- A workflow from HR-AFM (frequency shift) and tunneling-current images to molecular structure
- Candidate structures: atom identities and connectivity
- Particular focus on slightly out-of-plane functional side groups, not just the aromatic core
- Statistical confidence for each proposed structure

## Data in hand (`data/raw/extracted/HRAFM-exp-images/`)
| Folder | Images | Role |
|---|---|---|
| H2Pc, PTCDA, TOAT_exp | 27, 15, 10 | Known molecules: calibrate the simulator and test recovery |
| TOAT-Cl-2Br | 20 | Known molecule with Cl/Br corners: side-group test |
| CPTsample | 60 | 445 polygons: Good = single ring (304), Close = bright/protruding (67), Far = dark/low (74) |
| meteorite0 | 6 | Target. Scans 591-596 = molecule **5** in paper Fig. 10 / C4 |
| meteorite1 | 22 | Target. Scans 600-624 = molecule **13** |
| meteorite2 | 17 | Target. Scans 760-796 = molecule **6** |

Limits of this first zip: 8-bit rendered images, most apparently Laplacian-filtered ("XLogr8" in the name), with
z printed on many of them, and no tunneling-current images. **Superseded by the raw upload below.**

### Raw files uploaded Dec 15 (`data/raw/bnlbox_20261215/`)
Same BNL Box folder, now 997 MB and possibly still growing. Downloaded: PTCDA, TOAT_exp, TOAT-Cl-2Br, H2Pc, meteorite0-2, nc-sources.txt (183 MB).
Read with `scripts/rawdata.py`.
- Frequency shift (Hz), tunnelling current and recorded tip height for every scan: TOAT 10, TOAT-Cl-2Br 20, H2Pc 27, meteorite0/1/2 6/21/17.
  One meteorite1 image has no raw file. PTCDA has one raw height only.
- Freshly scanned pixels are those where recorded height equals the setpoint. This replaces the authors' crops for finding valid windows.
- TOAT, TOAT-Cl-2Br and H2Pc are on Au(111), PTCDA on Ag(111), meteorite on Cu(111).
- Amplitude setpoint: 6 mV (TOAT), 7.5 mV (PTCDA), 8 mV (H2Pc, meteorite). The conversion to pm is not in the file.
- Not downloaded: CPTsample (93.9 MB), new folders Meteorite-00 to -11, Meteorite-misc (425.6 MB).
The meteorite-to-molecule mapping comes from matching z labels and shapes to Fig. C4; confirm with Percy Zahl.

## Raw data on Zenodo (`data/raw/zenodo_18891055/`)
doi:10.5281/zenodo.18891055, CC-BY-4.0.
- `MurchisonAcetonHRAFMMaps.zip` (705 MB): GXSM NetCDF with Freq, ITunnel, Topo, Ampl, Phase, Exec channels.
  The Freq + ITunnel + Topo files for our three targets are about 118 MB uncompressed (folders M0, M1, M5).
- `Formulas-CnHnNnOn-DBE-Acetone.txt`: 19,706 CHNO formulas from the same extract.
  Weak prior: many formulas fit any given core, ESI favours polar species, and H counts look like ions, not neutrals (verify).

### What the raw files contain (checked Dec 15)
Read with `scripts/gxsm.py`; per-scan table in `results/stack_inventory.csv`, previews in `results/raw_*.png`.
- Frequency shift in Hz and current in pA for every height, pixel 0.136-0.137 A, bias 20 mV.
- Scans: meteorite0 6, meteorite1 22, meteorite2 37. meteorite2 goes out to z = 37.9 A, which gives a far-from-surface background.
- **Use the authors' crops (`FreqX1.nc`, via `gxsm.crops`), not whole frames.** Whole frames keep leftover pixels from earlier
  scans around the newly scanned area. Crops checked are exact raw windows, except scan 601, which differs slightly.
  Crops exist for 6/6, 21/22 and 12/37 scans; the remaining meteorite2 scans and all current maps need a window set by hand.
- **The z label is not comparable between scan series.** Best image match across series, by template correlation:
  | Molecule | Scan (label) | Looks like (label) | Offset | Correlation |
  |---|---|---|---|---|
  | meteorite1 | 606 (35.90) | 615 (36.30) | +0.4 A | 0.995 |
  | meteorite1 | 607 (36.30) | 617 (36.70) | +0.4 A | 0.983 |
  | meteorite2 | 796 (19.60) | 766 (19.00) | -0.6 A | 0.985 |
  | meteorite2 | 795 (19.60) | 765 (18.70) | -0.9 A | 0.969 |

  Height steps are only 0.1-0.3 A, so z needs its own offset per series. Likely cause: the drift found on TOAT; check with the current maps.
- **Repeatability floor:** 0.5-0.8 Hz RMS between matched scans, against a signal SD of 2.5-5 Hz. First estimate for the noise model.

## Imaging conditions (simulator settings)
- From Percy Zahl (Dec 15, relayed): HR-AFM here means nc-AFM at constant height, very low temperature, UHV,
  typically a CO tip, and small amplitude, **typically 50-70 pm**, to be sensitive to Pauli repulsion.
- From the paper: 5 K, sensor f0 = 30,210 Hz, k about 1800 N/m; contrast is frequency shift (typically -10 to +5 Hz).
- ppafm: `f0Cantilever 30210`, `kCantilever 1800`. Its `Amplitude` is **peak-to-peak** in angstrom, so 50-70 pm is
  1.0-1.4 if Percy means zero-to-peak, or 0.5-0.7 if peak-to-peak. **Ask Percy which.** Until then, test both.
- Constant height means one z per image, so bright/dark differences within a slice carry height information,
  mixed with chemistry. Separating the two is the core difficulty for side groups.

## Setup status
- Conda env `hrafm`, reproducible with `scripts/setup_env.sh`. ppafm 0.4.1 runs on the M4 Max GPU through `scripts/ppafm_gpu.py`.
- `scripts/check_ppafm.py` simulates PTCDA: 0.043 s per 200x200x21 stack, so about 1,000 simulations in under a minute.
- The flat, unfitted PTCDA simulation matched the ring core and dark ends by eye; see the fits below for the current state.

## Simulator fits on known molecules (Dec 15)

### Main result: the height labels drift, and the tunnelling current measures the true height
`scripts/altimeter.py`, `scripts/fit_raw.py`, figure `results/drift_and_TOAT_fit.png`.
- The current falls by exp(-2 kappa z), about 2.2 per A for a metal surface, so the ratio of two current maps gives the true height change.
- TOAT-Cl-2Br repeats some labels, which separates height from time: decay **2.16 +- 0.05 per A** (textbook) once a steady drift of
  **+0.108 A/h towards the tip** is allowed. Against the label alone it looks like 1.06 per A.
- TOAT: drift about +0.07 A/h. The tip really moved **0.47 A in total, not the labelled 1.10 A** (ratio 0.42).
- The instrument did hold the commanded height (recorded z equals the setpoint), so this is sample/tip drift, not feedback.

| TOAT, raw Hz, contrast not rescaled | Mean corr | Error (Hz) |
|---|---|---|
| Simple model (LJ + charges), labelled heights | 0.758 | 1.01 |
| **Simple model, heights from current** | **0.942** | 0.52 |
| Simple model, heights from current, 3 atom-type corrections | **0.961** | 0.45 |
| Density model (FDBM), heights from current, constants from DFT | 0.899 | 0.65 |
| Density model, heights from current, 2 constants free | 0.926 | 0.57 |

- The error is at the repeat-scan noise measured on the meteorite scans (0.5-0.8 Hz).
- Check: a free height scale on top of the current-based heights fits 1.075, so simulator and current agree to about 8%.
- **Correction:** the earlier conclusion "Lennard-Jones changes 2.3x too fast with height" was wrong. The labels were drifting.
  The scale of 0.41-0.45 that the images asked for is the drift, now measured independently.
- Not working yet: H2Pc disagrees with a steady drift (see the table of true heights below). Its current maps also correlate less well (0.93-0.99).
  Do not trust its heights yet.

### Force model
- DFT (PySCF, PBE) geometry, electron density and potential for TOAT, PTCDA, benzene and the CO tip: `scripts/dft_density.py`, `data/dft/`.
  Checks: electron count within 0.003 of exact before normalising; potential within 0.002 V of the exact integrals.
- Free TOAT and PTCDA are flat (total out-of-plane range 0.05 and 0.04 A). Any bending on the metal is not included.
- `scripts/fdbm.py` runs the density model without the `reikna` package; its forces match an independent gradient to 1e-7.
- Its repulsion constants were fitted to 24 DFT energies of CO over benzene (A = 360, B = 1.41). Fit is mediocre (errors of 10-130 meV at 2.6-2.8 A).
- **The density model is not better than the simple one** on TOAT or PTCDA, so the simple model stays the default. It is also much faster.

### PTCDA: still not solved
| PTCDA image stack, step free | Mean corr |
|---|---|
| Simple model | 0.861 |
| Simple model, atom-type corrections | 0.870 |
| Density model | 0.829 (0.841 with 2 constants free) |

Noise ceiling 0.978. Only one raw PTCDA height was uploaded (z = -7.70, matches the farthest slice), so the slice step cannot be measured
from the current. The two bright blobs sit 9.0 A from the centre (outermost atom 6.1 A) and are masked as neighbours.

### Still valid from the first round (8-bit images)
1. The "XLogr8" display filter is linear, G(3.56 px) - 44.7 * Laplacian of G(3.56 px), R2 = 0.9996. Not needed now that raw data exist.
2. **Height and chemistry are confounded:** "N and C=O sit lower" and "N and C=O repel less" fit equally well, images correlate at 0.9996.
3. Amplitude is still weakly determined, even in Hz: 0.6 / 1.0 / 1.4 A peak-to-peak give errors of 0.456 / 0.449 / 0.477 Hz.
   Larger amplitude trades off against stiffness (0.31 / 0.44 / 0.73 N/m).

`results/fit_fdbm_TOAT.json` and `results/fit_TOAT.png`, `fit_PTCDA.png` are superseded (made with labelled heights or the old step-size flaw).

**Gate 1 status: TOAT passes with no patch. PTCDA does not.** Heights for the other series and the Cl/Br test follow below.

### True heights for every series (Dec 15, `scripts/altimeter.py`, `results/height_*.json`)
| Series | Labelled range (A) | True range (A) | Drift (A/h) |
|---|---|---|---|
| TOAT | 1.10 | 0.47 | 0.07 |
| TOAT-Cl-2Br | 1.80 | 0.86 | 0.11 |
| meteorite0 (591-596) | 1.15 | 0.32 | about 0.75 |
| meteorite1 (600-607) | 1.80 | 0.46 | about 1.0 |
| meteorite1 (611-624) | 2.30 | 1.15 | about 0.3 |
| meteorite2 (760-772) | 2.50 | 1.50 | about 0.3 |

Decay fixed at 2.16 per A, measured on gold. The meteorite scans are on copper, where the free fits give 2.7 +- 0.3 to 0.4, so their height scale is
uncertain by roughly 10-25%. meteorite0 and meteorite1 (600-607) cannot check the decay themselves: label and time rise together.
Not covered: meteorite2 scans 773-796 (current too weak, or a different area). H2Pc still disagrees with a steady drift (decay 1.8 +- 0.1).

## Blind Cl/Br test: not determined (Dec 15)
Rules fixed first in `results/blind_ClBr_protocol.md`, outcome in the same file, figure `results/blind_ClBr.png`.
- The answer is not recorded in any file, so only Percy or the authors can score it. Best guess: Cl at bottom-left. Weak.
- **Three identical Br fit better than any one-Cl model,** in both force models. The data do not show which corner differs, or that one does.
- The method found the Cl in 30 of 30 known-answer trials, but real data behave differently from the trials. Known gaps: an imperfect tip fakes about 1 degree
  of tilt (bare gold says 0.2), and simulator errors are correlated over 14 A^2 and across nearly all slices, leaving about 42 effective data points.
- **Lesson for the meteorite side groups:** a difference like Cl/Br (0.16 A in bond length, about 0.1 A in size) is at or below what we can resolve.
  Before ranking candidates, simulate whether they are distinguishable at all, and always include "identical groups" controls.

## Proposed approach: simulate, compare, rank
1. **Preprocess.** Load Freq/ITunnel stacks, calibrate pixels and z, correct drift, reject tip-crash slices.
2. **Core.** Detect rings (train on CPT polygons + simulated images), build the ring graph, allow manual correction.
3. **Height map.** From frequency shift vs z at each site, estimate relative height. This flags out-of-plane groups
   without assuming any structure.
4. **Candidates.** Core + R in {H, CH3, OH, NH2, CHO, COOH, OCH3, ...} at flagged sites, with rotamers.
   Filter by valence, sterics and the formula list.
5. **Geometry.** Relax each candidate in 3D on a flat-surface constraint.
6. **Simulate.** ppafm stacks for every candidate; tip stiffness, tip charge and z offset are nuisance parameters.
7. **Rank.** Posterior per candidate and per R site, marginalising the nuisance parameters.
   Include a "none of these" option and a correlated simulator-error term.
   "OH and CH3 cannot be told apart here" is a valid, reportable result.

## Validation (do this before the meteorite molecules)
- Recover H2Pc, PTCDA, TOAT and TOAT-Cl-2Br against decoys: top-k accuracy and calibration of the stated confidence.
- TOAT-Cl-2Br: which corner is Cl, blind? Done Dec 15, not determined (see above).
- Remove the true molecule from the candidate list and check that the mass moves to "none of these" instead of a wrong answer.
- Learn the simulator-error model on some known molecules and test it on the others.
- Then compare with the paper's structures for molecules 5, 6 and 13. The authors call these only "potential"
  structures, so agreement is supporting evidence, not ground truth.

## Order of work and cut lines
1. Raw data loading + ppafm reproducing PTCDA and TOAT. **Gate:** if simulation does not match known molecules, fix this first.
2. Candidate ranking on known molecules, then TOAT-Cl-2Br.
3. Meteorite molecules, starting with 5 (the paper's structure has only two R sites).
4. Figures, video, summary. Keep Thursday for these.

Stretch only: pretrained Graph-AFM as an extra candidate generator. Simulated-to-experimental transfer is a known weakness.

## Risks
- Side-group chemistry may not be uniquely determined by the data. Report it as probability, not a single answer.
- Height labels drift by about 0.1 A/h. Every series needs heights from the current before fitting.
- PTCDA is still not reproduced by either force model, for reasons we do not know yet.
- A good model still leaves height and chemistry confounded; a DFT geometry prior on heights is one way to break the tie.

## References
- Frye-Jones et al., PSJ 7:213 (2026), 10.3847/PSJ/ae9a8d. Open copy: https://www.osti.gov/pages/servlets/purl/3912509. Key: Fig. 10, C2-C5, App. C.
- Arias et al., J. Phys. Chem. A 127, 6116 (2023): autonomous HR-AFM of molecular mixtures (likely source of the CPT labels)
- Schuler et al., Energy Fuels 31, 6856 (2017), 10.1021/acs.energyfuels.7b00805: heavy-oil mixtures by AFM
- Carracedo-Cosme et al., ACS AMI 15, 22692 (2023): AFM images to IUPAC names. Open copy: PMC10176476
- ppafm simulator, MIT licence: https://github.com/Probe-Particle/ppafm
- Graph-AFM, pretrained weights, no stated licence: https://github.com/SINGROUP/Graph-AFM
- Utrecht paper on characteristic contrast of organic molecules, probably TOAT on Cu(111) (not read; site blocks automated access):
  https://dspace.library.uu.nl/bitstream/handle/1874/346906/Characteristic.pdf
- Alldritt et al. (2020), structure discovery in AFM: arXiv:1905.10204
- Style translation, simulated to experimental AFM (2025): arXiv:2509.02240
- QUAM-AFM, 685,513 simulated molecules: PMC9942089
- BNL news article: https://www.bnl.gov/newsroom/news.php?a=123172 (not read; browser tool blocks the site)

## Hackathon links
- Site: https://kaliningroup.github.io/mic_hackathon_3/ (agenda, awards, Slack invite)
- Relevant awards: Best AFM/SPM Project ($4,000, Oxford Instruments); Overall Winner ($7,000, Quantum Design)
