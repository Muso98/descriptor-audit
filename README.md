# Do concept bottleneck models use BI-RADS descriptors?

Code for a doubly robust audit of descriptor-based breast imaging models in mammography (CBIS-DDSM) and ultrasound (BrEaST, BUS-CoT).

The audit asks two questions about each BI-RADS descriptor, adjusted for the other descriptors, lesion size and other covariates:

- **Reliance:** how much does the model's output change with the descriptor?
- **Diagnostic weight:** how strongly is the descriptor associated with malignancy?

Causal language applies only to the model's output. The link with pathology is an adjusted association.

## Layout

| Folder | Content |
|---|---|
| `training/` | Kaggle notebooks that train the models and write per-lesion outputs |
| `analysis/` | Scripts that turn those outputs into result tables |
| `figures/`, `supplement/` | Scripts for the figures and Tables S1 to S7 |
| `results/` | Final aggregate tables (no per-lesion data) |
| `model_outputs/` | Empty here: put the notebook outputs in it |

## Data

No images, annotations or per-lesion files are included. Get the data from the original sources and follow their licences.

| Dataset | Source |
|---|---|
| CBIS-DDSM | TCIA, [10.7937/K9/TCIA.2016.7O02S9CY](https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY). The notebooks use the Kaggle JPEG copy `awsaf49/cbis-ddsm-breast-cancer-image-dataset` |
| BrEaST | TCIA, [10.7937/9wkk-q141](https://doi.org/10.7937/9wkk-q141), downloaded by the notebook |
| BUS-CoT | Figshare, [10.6084/m9.figshare.30838715](https://doi.org/10.6084/m9.figshare.30838715) (CC BY-NC-ND), downloaded by the notebook |

## How to rerun

1. Run the notebooks in `training/` on Kaggle (GPU T4, internet on). The first cell of each names its input and the `model_outputs/` subfolder for its output.
2. Install the analysis packages: `pip install -r requirements.txt`.
3. Run the scripts in order. Scripts 04 and 05 read tables written by 01 and 02.

```
python analysis/01_cbis_main.py
python analysis/02_breast_main.py
python analysis/03_calibration_overlap.py
python analysis/04_guided_proto.py
python analysis/05_breast_late_push.py
python analysis/06_buscot_replication.py
python analysis/07_cbis_h2_interval.py
python analysis/08_operating_points.py
python supplement/make_tables.py
python figures/figure2.py
python figures/figure_s3.py
```

For Figures 1, S1 and S2, run `figures/make_example_pool.py`, then `training/08_cbis_example_fields.py` on Kaggle, then `figures/figure1.py` and `figures/figures_s1_s2.py`.

`AUDIT_OUTPUTS` and `AUDIT_RESULTS` change the input and output folders. The scripts overwrite files in `results/`.

GPU training is not bit-for-bit deterministic, so retrained models can differ slightly from the tables. The analysis scripts use fixed seeds.

## What each script supports

| Part of the paper | Script | Files in `results/` |
|---|---|---|
| CBIS-DDSM performance, concepts, audit | `01_cbis_main.py` | `m2v2_*` |
| BrEaST performance, concepts, audit | `02_breast_main.py` | `m2us_*` |
| Calibration and overlap sensitivity | `03_calibration_overlap.py` | `m2_*` |
| Guided Proto-CBM | `04_guided_proto.py` | `m2v4_*` |
| BrEaST late push | `05_breast_late_push.py` | `m2v4_us_latepush_*` |
| BUS-CoT replication | `06_buscot_replication.py` | `m2bc_*` |
| CBIS-DDSM interval for the H2 rank correlation | `07_cbis_h2_interval.py` | `m2v2_3seed_h2_interval.json` |
| Sensitivity, specificity and precision | `08_operating_points.py` | `m2_operating_points.csv` |
| Tables S1 to S7 | `supplement/make_tables.py` | reads the above |
| Figure 2 | `figures/figure2.py` | reads the above |
| Figure S3 | `figures/figure_s3.py` | `m2v2_3seed_h2_bootstrap.csv`, `m2bc_h2_bootstrap.csv` |

In file and column names, `bb` is the black-box, `proto` the initial Proto-CBM, `proto4` the guided Proto-CBM and `path` pathology.

## Planned and post hoc parts

- The BUS-CoT analysis plan (`analysis/buscot_analysis_plan.md`) was written before any model was trained on those images. It is not a public preregistration.
- The guided Proto-CBM was developed after the initial test results were seen.
- The late-push BrEaST run and the 14 x 14 grid pilot are post hoc. The pilot missed its stopping rule and was not continued.
- The bootstrap interval for the CBIS-DDSM rank correlation (`07_cbis_h2_interval.py`) and the operating points (`08_operating_points.py`) were added after the main analysis.
- Figure 1 shows examples picked by eye. Figures S1 and S2 show the rule-based selection, errors included.

## Licence and citation

Code is released under the licence in the LICENSE file.
