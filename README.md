# From HR-AFM images to molecular structure

Microscopy Hackathon 3, challenge 1.4 (contacts: Eric Altman, Yale, and Percy Zahl, BNL).
**Deadline: Thursday Dec 17 2026, 11:59 PM EST.** Deliverables: a 2 min video, a 1-2 page summary, and a link to the code.

**The task.** An atomic force microscope with a CO molecule on its tip images single flat molecules, including some extracted from a meteorite.
Image contrast is a frequency shift in Hz. From a stack of images at different heights we want the molecule's structure,
especially the small side groups, with an honest confidence.

**The approach.** Simulate the image stack for each candidate structure, compare it with the data, and rank the candidates.
[PLAN.md](PLAN.md) has the full story: background for non-chemists, data inventory, every result, risks and references.

## Where things stand (Dec 16)

| Step | Status |
|---|---|
| True tip heights from the tunnelling current | **Done** for TOAT, TOAT-Cl-2Br and most meteorite scans. H2Pc does not work yet |
| Simulator reproduces a known molecule (TOAT) in Hz | **Done**: correlation 0.961, error 0.45 Hz, about the repeat-scan noise |
| Simulator reproduces PTCDA | **Not solved**: correlation 0.87 at best, against a noise ceiling of 0.978 |
| Blind test: which corner of TOAT-Cl-2Br is Cl? | **Not determined** |
| Meteorite molecules | Data loaded and heights corrected; **no structure ranking yet** |
| Summary, video | **Not started** |

### Main result: the height labels are wrong, and the current fixes them
The sample drifts during a series, so the height written on each image is not the real one. For TOAT the labels span 1.10 Å,
but the tip really moved 0.47 Å. The tunnelling current falls by a known factor with height, so it works as a height gauge.
With labelled heights the simulation fits poorly (correlation 0.758); with heights from the current it fits well (0.942, or 0.961 with
three atom-type corrections). **Never use the labelled heights.**

![Current as a height gauge, and measured against simulated TOAT](results/drift_and_TOAT_fit.png)

### The Cl/Br test came out negative
The rules were written before fitting ([protocol and outcome](results/blind_ClBr_protocol.md)). The best one-Cl model puts Cl at the bottom-left, but
a control with three identical Br fits better than any one-Cl model, and fixing the tilt to the measured value changes the winner.
The method got 30 of 30 synthetic cases right, so those trials were too easy compared with real data.
Taken literally, our pre-set rule would have passed the answer; we did not apply it, for the reasons in the protocol file.

**Lesson for the meteorite molecules:** check by simulation that two side groups can be told apart before ranking them, and always include
"none of these" and "identical groups" as candidates.

## Setup

```bash
bash scripts/setup_env.sh        # conda environment "hrafm"
conda activate hrafm
bash scripts/get_data.sh         # about 183 MB from the organisers' public share
cd scripts                       # run everything from here
python altimeter.py              # quick check: prints drift and true heights, rewrites results/height_*.json
```

- `setup_env.sh` was assembled from the commands that built our environment, but **has not been run from scratch**.
  It targets Apple Silicon. On another system, start from its package list; `ppafm_gpu.py` uses the first OpenCL platform it finds.
- Scripts write into `results/`, over the committed files. Use `git diff` to see what changed.

### What is not in this repository
| Missing | Size | How to get it |
|---|---|---|
| `data/raw/` challenge data | 183 MB | `bash scripts/get_data.sh` |
| `data/raw/` meteorite archive ([Zenodo](https://doi.org/10.5281/zenodo.18891055)) | 705 MB | `bash scripts/get_data.sh zenodo`. Only `gxsm.py` and `inventory.py` need it |
| `data/dft/` DFT grids | 84 MB per molecule | `python dft_density.py CO`, then `TOAT`, `PTCDA`, `BENZENE`, `TOAT-Cl-2Br`; then `python dft_controls.py`. About 20 min per large molecule on an M4 Max |
| The meteorite paper (Frye-Jones et al. 2026) | 11 MB | [Open copy at OSTI](https://www.osti.gov/pages/servlets/purl/3912509) |

You can skip the DFT grids at first. Only the density model (marked † below) needs them, and it does not beat the simple model.
The relaxed DFT geometries are small and are included in `results/dft_geometry/`.

## Run order

| Script | What it does |
|---|---|
| `altimeter.py` | True heights from the current, for every series |
| `fit_raw.py` † | Fits TOAT in Hz with labelled and corrected heights. Without the DFT grids it stops after the four simple-model fits (see below) |
| `error_model.py` | Simulator error on TOAT, used as the noise model in the Cl/Br test |
| `run_blind.py dft` | Fits the three Cl positions to the real data |
| `synth_blind.py 30 0.7` †, `synth_control.py` † | Known-answer trials, about 20 min for 30 |
| `robust_blind.py` †, `controls_blind.py` †, `affine_check.py`, `tilt.py`, `corners.py` † | Robustness checks and controls |
| `plot_drift.py`, `plot_blind.py` | The two figures |

If you run `fit_raw.py` without the DFT grids, it ends with a file-not-found error and leaves `results/fit_raw_TOAT.json` without the density fits.
Restore the full file with `git checkout results/fit_raw_TOAT.json`, because the Cl/Br scripts read it.

Checked on Dec 16 in a clean copy without the DFT grids, using our existing conda environment: `altimeter.py`, `error_model.py`, `run_blind.py dft`,
`affine_check.py`, `tilt.py` and both plot scripts run, and the result files match the committed ones. The simple-model fits in `fit_raw.py`
come out about 0.001 higher in correlation than the committed values. Scripts marked † were not rerun in that check.

Shared code to build on: `rawdata.py` (reads the raw scans), `simfit.py` (molecules and the simple simulator),
`blind.py` (fits a candidate to a stack), `fdbm.py` (density model), `dft_density.py` (DFT for a new molecule; add its SMILES to `simfit.py` first).

**Do not reuse:** `fit_fdbm_TOAT.json`, `fit_TOAT.png` and `fit_PTCDA.png` in `results/` are superseded. `fit_toat.py`, `fit_types.py`, `fit_zscale.py`,
`fit_confounding.py`, `fit_ptcda.py`, `plot_fits.py` and `fit_fdbm.py` belong to an earlier stage that used labelled heights; some stay only
because newer scripts import from them.

## Suggested next steps
1. **Meteorite molecule 5** (`meteorite0`, scans 591-596). It is the simplest target: the paper's structure has only two side-group sites.
   First simulate which side groups could be told apart, then rank the candidates with the two controls above.
   Its scans cover only 0.32 Å of true height, so expect limited information.
2. **Write the summary and record the video.** The drift correction is the strongest result, and the Cl/Br test shows what the data cannot resolve.
3. If time allows: PTCDA, or the H2Pc heights.

## Questions for Percy Zahl
- TOAT-Cl-2Br: which corner is Cl, and did this particular molecule keep one Cl and two Br?
- Are `meteorite0`, `meteorite1` and `meteorite2` molecules 5, 13 and 6 in the paper? We matched them by eye and by height labels.
- What is the oscillation amplitude in pm? The files give only mV (6 to 8), and we assumed 1.0 Å peak to peak.
- Is drift of 0.1 Å/h on gold and 0.3 to 1 Å/h on copper normal for this instrument?
- Are raw files available for the other PTCDA heights? Only one was uploaded.
