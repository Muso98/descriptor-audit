# Do concept bottleneck models use BI-RADS descriptors?

[![DOI](https://zenodo.org/badge/github/1509646343.svg)](https://doi.org/10.5281/zenodo.25598778)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

Code and result tables for a doubly robust audit of descriptor-based breast imaging models, in mammography (CBIS-DDSM) and ultrasound (BrEaST, BUS-CoT).

A concept bottleneck model (CBM) predicts malignancy from BI-RADS descriptors. Good accuracy does not show that a model uses those descriptors as intended. For each descriptor, the audit compares two quantities, both estimated with augmented inverse probability weighting (AIPW) and adjusted for the descriptors of other fields, lesion size and further covariates:

- **Reliance:** the adjusted difference in the model's output between lesions with and without the descriptor.
- **Diagnostic weight:** the adjusted difference in the probability of malignancy.

Both are adjusted conditional associations, not causal effects.

![Reliance against diagnostic weight in three datasets, and AUROC of single prototypes](docs/figure2.png)

*Figure 2 of the paper. (a–c) Reliance of the black-box against diagnostic weight, one marker per descriptor, with 95% intervals. (d) AUROC of each single prototype of the guided prototype model.*

## Main results

| Dataset | Lesions evaluated | Black-box AUROC | CBM AUROC | Spearman ρ, reliance vs diagnostic weight |
|---|---|---|---|---|
| CBIS-DDSM masses | 378 (test) | 0.844 | 0.850 | 0.88 (0.71 to 0.91), masses and calcifications together |
| CBIS-DDSM calcifications | 326 (test) | 0.797 | 0.805 | as above |
| BrEaST | 252 (cross-validation) | 0.854 | 0.852 | 0.24, underpowered |
| BUS-CoT | 3,815 (cross-validation) | 0.886 | 0.886 | 0.89 (0.76 to 0.95) |

- The CBM was non-inferior to the black-box in AUROC (margin 0.03).
- On BUS-CoT the agreement depends on one source: without TFUSL (1,849 lesions), ρ falls to 0.61 and the unadjusted comparison agrees better (0.78).
- Prototypes did not improve AUROC, and many did not represent their descriptor.

This is research code. It is not a medical device and must not be used for diagnosis.

## Quick start: tables and figures without training

The aggregate results are in the repository, so no images, GPU or dataset access are needed. The pinned packages were checked with Python 3.13.

```bash
git clone https://github.com/Muso98/descriptor-audit.git
cd descriptor-audit
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

python supplement/make_tables.py    # Tables S1 to S9 -> supplement/supplementary_tables.md
python figures/figure2.py           # Figure 2 -> figures/figure2.png
python figures/figure_s3.py         # Figure S3 -> figures/figS3_h2_bootstrap.png
```

## Repository layout

| Folder | Content |
|---|---|
| `training/` | Kaggle notebooks that train the models and write per-lesion outputs |
| `analysis/` | Scripts that turn those outputs into result tables, and the BUS-CoT analysis plan |
| `results/` | Final aggregate tables (no per-lesion data) |
| `figures/`, `supplement/` | Scripts for the figures and supplementary tables |
| `model_outputs/` | Empty here: put the notebook outputs in it for a full rerun |
| `docs/` | Image used in this README |

## Data

No images, annotations, per-lesion outputs or trained weights are included. Get the data from the original sources and follow their licences.

| Dataset | Source | How the notebooks get it |
|---|---|---|
| CBIS-DDSM | [10.7937/K9/TCIA.2016.7O02S9CY](https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY) | Add the Kaggle JPEG copy `awsaf49/cbis-ddsm-breast-cancer-image-dataset` as input |
| BrEaST | [10.7937/9wkk-q141](https://doi.org/10.7937/9wkk-q141) | Downloaded from TCIA |
| BUS-CoT | [10.6084/m9.figshare.30838715](https://doi.org/10.6084/m9.figshare.30838715) (CC BY-NC-ND) | Downloaded from Figshare, about 7 GB |

## Full rerun

### 1. Train the models

Run the notebooks on Kaggle with a T4 GPU and internet on. Copy the CSV, JSON and NPZ files of each run to the folder shown.

| Notebook | Models | Copy the output to |
|---|---|---|
| `01_cbis_blackbox_cbm_proto` | Black-box, CBM, initial Proto-CBM, frozen baseline | `model_outputs/cbis/` |
| `02_breast_blackbox_cbm_proto` | The same on BrEaST | `model_outputs/breast/` |
| `03_buscot_blackbox_cbm` | Black-box, CBM, frozen baseline on BUS-CoT | `model_outputs/buscot/` |
| `04_cbis_guided_proto` | Guided Proto-CBM (run once per seed: 0, 1, 2) | `model_outputs/cbis_guided/` |
| `05_breast_guided_proto_early_push` | Guided Proto-CBM on BrEaST | `model_outputs/breast_guided_early/` |
| `06_breast_guided_proto_late_push` | The same with late push (post hoc) | `model_outputs/breast_guided_late/` |
| `07_cbis_grid14_pilot` | 14 × 14 grid pilot, seed 0 (post hoc) | Not used by the scripts |

### 2. Run the analysis

Run the scripts in this order. Scripts 04 and 05 read tables written by 01 and 02. The scripts overwrite files in `results/`.

```bash
python analysis/01_cbis_main.py
python analysis/02_breast_main.py
python analysis/03_calibration_overlap.py
python analysis/04_guided_proto.py
python analysis/05_breast_late_push.py
python analysis/06_buscot_replication.py
python analysis/07_cbis_h2_interval.py
python analysis/08_operating_points.py
```

Then run the three commands of the quick start. To use other folders, set `AUDIT_OUTPUTS` (input) and `AUDIT_RESULTS` (output).

### 3. Example images (Figures 1, S1 and S2)

1. Run `figures/make_example_pool.py`.
2. Run `training/08_cbis_example_fields.py` on Kaggle and copy its output to `model_outputs/examples/`.
3. Run `figures/figure1.py` and `figures/figures_s1_s2.py`.

GPU training is not bit-for-bit deterministic, so retrained models can differ slightly from the published tables. The analysis scripts use fixed seeds.

## Where each result comes from

| Part of the paper | Script | Files in `results/` |
|---|---|---|
| CBIS-DDSM performance, concepts and audit (Tables 1, 3) | `analysis/01_cbis_main.py` | `m2v2_*` |
| BrEaST performance, concepts and audit (Tables 1, S8) | `analysis/02_breast_main.py` | `m2us_*` |
| Calibration and overlap sensitivity (Tables S2, S6) | `analysis/03_calibration_overlap.py` | `m2_calibration_balacc.csv`, `m2_overlap_*` |
| Guided Proto-CBM (Tables 1, S1 to S3; Figure 2d) | `analysis/04_guided_proto.py` | `m2v4_*` |
| Late push on BrEaST (Tables 1, S2, S4) | `analysis/05_breast_late_push.py` | `m2v4_us_latepush_*` |
| BUS-CoT replication (Tables 1, 4, S5, S9) | `analysis/06_buscot_replication.py` | `m2bc_*` |
| Interval for the CBIS-DDSM rank correlation (Figure S3) | `analysis/07_cbis_h2_interval.py` | `m2v2_3seed_h2_interval.json`, `m2v2_3seed_h2_bootstrap.csv` |
| Sensitivity, specificity and precision (Table 2) | `analysis/08_operating_points.py` | `m2_operating_points.csv` |

Short names in files and columns: `bb` black-box, `cbm` concept bottleneck model, `proto` initial Proto-CBM, `proto4` guided Proto-CBM, `frozen` frozen baseline, `path` pathology, `interv` intervention effect.

## Planned and post hoc parts

- The [BUS-CoT analysis plan](analysis/buscot_analysis_plan.md) was written before any model was trained on those images. It is not a public preregistration.
- The guided Proto-CBM was developed after the initial test results were seen.
- The late-push run and the 14 × 14 grid pilot are post hoc. The pilot missed its stopping rule and was not continued.
- The interval for the CBIS-DDSM rank correlation and the operating points were added after the main analysis.
- Figure 1 shows examples chosen for clear visibility. Figures S1 and S2 show the rule-based selection, errors included.

## Citation

Please cite the archived code. GitHub's "Cite this repository" button gives other formats.

> A. Abdusalomov, M. Musaev, Descriptor audit: code for a doubly robust audit of BI-RADS concept bottleneck models [software], Zenodo, 2026. https://doi.org/10.5281/zenodo.25598778

This DOI always leads to the latest version. Each release also has its own DOI on Zenodo.

## Use of AI

The training, analysis and plotting code was written with Claude (Anthropic). The authors ran the model training and checked the results.

## Licence and contact

The code is released under the [MIT licence](LICENSE). The datasets keep their own licences. For questions, open an issue in this repository.
