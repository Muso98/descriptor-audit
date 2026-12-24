"""Sensitivity, specificity and precision of the black-box and the CBM (main table 2).

Thresholds maximise the Youden index on data that are not evaluated: out-of-fold training
predictions for CBIS-DDSM (median over seeds), the other four folds for the ultrasound sets.
CBIS-DDSM: 95% patient-cluster bootstrap interval. Ultrasound: mean and range over seeds.
Input: model_outputs/. Output: results/m2_operating_points.csv."""
from paths import OUTPUTS, RESULTS
import numpy as np, pandas as pd

MODELS, SEEDS, B = ["bb", "cbm"], [0, 1, 2], 2000

def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))

def youden(y, s):
    o = np.argsort(-s, kind="stable"); y, s = y[o], s[o]
    last = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tp, fp = np.cumsum(y)[last], np.cumsum(1 - y)[last]
    return s[last][np.argmax(tp / tp[-1] - fp / fp[-1])]

def metrics(tp, fn, tn, fp):
    se, sp = tp / (tp + fn), tn / (tn + fp)
    return np.stack([se, sp, tp / (tp + fp), (se + sp) / 2], axis=-1)

def cells(y, h):
    y = y.astype(bool); return h & y, ~h & y, ~h & ~y, h & ~y

def bootstrap(y, h, patient, seed=1):
    rng = np.random.default_rng(seed); u, code = np.unique(patient, return_inverse=True); n = len(u)
    W = np.array([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)])
    sums = [W @ np.bincount(code, weights=c.astype(float), minlength=n) for c in cells(y, h)]
    return np.percentile(metrics(*sums), [2.5, 97.5], axis=0)

rows = []
def add(name, model, est, lo, hi):
    rows.append([name, model] + [f"{a:.3f} ({l:.3f}–{u:.3f})" for a, l, u in zip(est, lo, hi)])

for les in ["mass", "calc"]:
    test = [pd.read_csv(OUTPUTS / f"cbis/preds_{les}_test_s{s}.csv").set_index("lesion_id") for s in SEEDS]
    train = [pd.read_csv(OUTPUTS / f"cbis/preds_{les}_train_oof_s{s}.csv") for s in SEEDS]
    base = test[0]; y = base.malignant.values
    for m in MODELS:
        p = 1 / (1 + np.exp(-np.mean([logit(d.loc[base.index, f"score_{m}"].values) for d in test], axis=0)))
        h = p >= np.median([youden(d.malignant.values, d[f"score_{m}"].values) for d in train])
        add(les, m, metrics(*[c.sum() for c in cells(y, h)]), *bootstrap(y, h, base.patient_id.values))

for name, pattern in [("BrEaST", "breast/preds_us_oof_s{s}.csv"), ("BUS-CoT", "buscot/preds_bc_oof_s{s}.csv")]:
    for m in MODELS:
        per_seed = []
        for s in SEEDS:
            d = pd.read_csv(OUTPUTS / pattern.format(s=s)); y, x = d.malignant.values, d[f"score_{m}"].values
            h = np.zeros(len(d), bool)
            for f in np.unique(d.fold):
                held = d.fold.values == f; h[held] = x[held] >= youden(y[~held], x[~held])
            per_seed.append(metrics(*[c.sum() for c in cells(y, h)]))
        v = np.array(per_seed); add(name, m, v.mean(0), v.min(0), v.max(0))

out = pd.DataFrame(rows, columns=["dataset", "model", "sensitivity", "specificity", "precision", "balanced_accuracy"])
out.to_csv(RESULTS / "m2_operating_points.csv", index=False); print(out.to_string(index=False))
