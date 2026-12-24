"""CBIS-DDSM: 95% interval for the H2 rank correlation (post hoc, same method as for BUS-CoT).

Patients are resampled over masses and calcifications together. The influence values are
resampled and the nuisance models are not refitted; the 17 descriptors are treated as fixed.
Input: model_outputs/cbis/. Output: results/m2v2_3seed_h2_interval.json."""
from paths import OUTPUTS, RESULTS
import json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEEDS, B = [0, 1, 2], 5000
FIELDS = {"mass": ("shape_", "margin_"), "calc": ("calc_", "dist_")}
OUT = ["bb", "cbm", "path"]

def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))

def zfold(d, col):
    s = logit(d[col].values); z = np.empty_like(s)
    for f in np.unique(d.fold):
        m = d.fold.values == f; z[m] = (s[m] - s[m].mean()) / s[m].std()
    return z

def influence(t, y, X, groups, binary, K=5):
    """AIPW influence values; their mean is the estimate."""
    n = len(t); e, m1, m0 = np.zeros(n), np.zeros(n), np.zeros(n)
    for tr, te in GroupKFold(K).split(X, t, groups):
        e[te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], t[tr]).predict_proba(X[te])[:, 1]
        if binary:
            om = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(np.column_stack([X[tr], t[tr]]), y[tr])
            m1[te] = om.predict_proba(np.column_stack([X[te], np.ones(len(te))]))[:, 1]
            m0[te] = om.predict_proba(np.column_stack([X[te], np.zeros(len(te))]))[:, 1]
        else:
            for arm, mm in [(1, m1), (0, m0)]:
                q = tr[t[tr] == arm]
                mm[te] = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X[q], y[q]).predict(X[te])
    ec = np.clip(e, .05, .95)
    return m1 - m0 + t * (y - m1) / ec - (1 - t) * (y - m0) / (1 - ec)

blocks, names = [], []
for les, prefixes in FIELDS.items():
    phi = {o: 0 for o in OUT}; zbb = 0
    for s in SEEDS:
        d = pd.read_csv(f"{OUTPUTS}/cbis/preds_{les}_train_oof_s{s}.csv").sort_values("lesion_id", kind="stable").reset_index(drop=True)
        if s == 0: ids = d.lesion_id.values
        assert (d.lesion_id.values == ids).all()
        d["area_na"] = d.lesion_area_log.isna().astype(float); d["lesion_area_log"] = d.lesion_area_log.fillna(d.lesion_area_log.median())
        concepts = {p: [c for c in d.columns if c.startswith(p)] for p in prefixes}
        fd = pd.get_dummies(d.fold, drop_first=True).values.astype(float)
        ys = {"bb": zfold(d, "score_bb"), "cbm": zfold(d, "score_cbm"), "path": d.malignant.values.astype(float)}
        zbb = zbb + ys["bb"] / len(SEEDS)
        for o in OUT:
            cols = []
            for p, cs in concepts.items():
                other = [c for q, cc in concepts.items() if q != p for c in cc]
                X = np.column_stack([d[other].values, d.density, d.subtlety, d.lesion_area_log, d.area_na, fd]).astype(float)
                cols += [influence(d[c].values.astype(int), ys[o], X, d.patient_id.values, o == "path") for c in cs]
            phi[o] = phi[o] + np.column_stack(cols) / len(SEEDS)
    cs = sum(concepts.values(), []); T = d[cs].values.astype(float)
    names += cs; blocks.append((d.patient_id.values, phi, T, zbb))

pats = np.unique(np.concatenate([b[0] for b in blocks])); G = len(pats)
def by_patient(g, V):
    S = np.zeros((G, V.shape[1])); np.add.at(S, np.searchsorted(pats, g), V); return S
sums = [dict(n=by_patient(g, np.ones((len(g), 1))), t=by_patient(g, T), ty=by_patient(g, T * z[:, None]),
             u=by_patient(g, 1 - T), uy=by_patient(g, (1 - T) * z[:, None]), **{o: by_patient(g, phi[o]) for o in OUT})
        for g, phi, T, z in blocks]
def estimates(w):
    r = {o: np.concatenate([(w @ S[o]) / (w @ S["n"]) for S in sums]) for o in OUT}
    r["raw"] = np.concatenate([(w @ S["ty"]) / (w @ S["t"]) - (w @ S["uy"]) / (w @ S["u"]) for S in sums])
    return r
def rho(a, b): return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
def rhos(w):
    r = estimates(w); return rho(r["bb"], r["path"]), rho(r["raw"], r["path"]), rho(r["cbm"], r["path"])

point = rhos(np.ones(G)); base = estimates(np.ones(G))
rng = np.random.default_rng(0)
bs = np.array([rhos(rng.multinomial(G, np.ones(G) / G).astype(float)) for _ in range(B)])
q = lambda v: [float(x) for x in np.quantile(v, [.025, .975])]
drop = [rho(np.delete(base["bb"], j), np.delete(base["path"], j)) for j in range(len(names))]
res = dict(n_patients=G, B=B, bb=point[0], bb_ci=q(bs[:, 0]), raw=point[1], raw_ci=q(bs[:, 1]), cbm=point[2], cbm_ci=q(bs[:, 2]),
           bb_minus_raw=point[0] - point[1], bb_minus_raw_ci=q(bs[:, 0] - bs[:, 1]), boot_median_bb=float(np.median(bs[:, 0])),
           leave_one_descriptor_out=[min(drop), max(drop)])
json.dump(res, open(RESULTS / "m2v2_3seed_h2_interval.json", "w"), indent=1)
pd.DataFrame(bs, columns=["bb", "raw", "cbm"]).round(4).to_csv(RESULTS / "m2v2_3seed_h2_bootstrap.csv", index=False)  # draws for Figure S3
print(json.dumps(res, indent=1))
