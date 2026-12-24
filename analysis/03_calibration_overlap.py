"""Calibration, balanced accuracy and overlap sensitivity (clipping, trimming, ATO weights) for CBIS-DDSM and BrEaST.

Input: model_outputs/cbis/, model_outputs/breast/. Output: results/m2_calibration_balacc.csv, results/m2_overlap_sensitivity_*.csv."""
from paths import OUTPUTS, RESULTS
import numpy as np, pandas as pd, json, os, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
MODELS=["bb","cbm","proto","frozen"]; SEEDS=[0,1,2]
def logit(p): p=np.clip(p,1e-4,1-1e-4); return np.log(p/(1-p))
def ece(y,p,nb=10):
    b=np.minimum((p*nb).astype(int),nb-1); return sum(abs(y[b==k].mean()-p[b==k].mean())*np.mean(b==k) for k in range(nb) if (b==k).any())
rng=np.random.default_rng(1)
def boot(y,p,g,f,B=1000):
    pats=np.unique(g); idx={q:np.where(g==q)[0] for q in pats}; out=[]
    for _ in range(B):
        ii=np.concatenate([idx[q] for q in rng.choice(pats,len(pats))]); out.append(f(y[ii],p[ii]))
    return np.percentile(out,[2.5,97.5])
rows=[]
S=f"{OUTPUTS}/cbis/"
for les in ["mass","calc"]:
    ds=[pd.read_csv(f"{S}preds_{les}_test_s{s}.csv").set_index("lesion_id") for s in SEEDS]; base=ds[0]; idx=base.index
    y=base.malignant.values; g=base.patient_id.values
    tr=[pd.read_csv(f"{S}preds_{les}_train_oof_s{s}.csv") for s in SEEDS]
    for m in MODELS:
        p=1/(1+np.exp(-np.mean([logit(d.loc[idx,f"score_{m}"].values) for d in ds],axis=0)))
        # threshold: Youden on pooled OOF train (per seed, averaged) -> no test leakage
        ths=[]
        for d in tr:
            from sklearn.metrics import roc_curve
            fpr,tpr,t=roc_curve(d.malignant,d[f"score_{m}"]); ths.append(t[np.argmax(tpr-fpr)])
        th=float(np.median(ths))
        ba=balanced_accuracy_score(y,p>=th); e=ece(y,p)
        lo,hi=boot(y,p,g,lambda a,b:ece(a,b)); blo,bhi=boot(y,p,g,lambda a,b:balanced_accuracy_score(a,b>=th))
        rows.append(dict(dataset=f"CBIS_{les}",model=m,threshold_oof_youden=th,bal_acc=ba,ba_lo=blo,ba_hi=bhi,ece=e,ece_lo=lo,ece_hi=hi,prevalence=y.mean(),mean_pred=p.mean()))
# BrEaST OOF: per seed raw probabilities (calibration is per seed), averaged metrics; threshold Youden within training folds is not available -> use 0.5 and Youden inner? use prevalence-matched: report per-seed ECE mean, bal acc at fold-wise Youden of other folds
U=f"{OUTPUTS}/breast/"
P=[pd.read_csv(f"{U}preds_us_oof_s{s}.csv") for s in SEEDS]
from sklearn.metrics import roc_curve
for m in MODELS:
    es,bas=[],[]
    for d in P:
        y=d.malignant.values; p=d[f"score_{m}"].values; pred=np.zeros(len(d),bool)
        for f in range(5):
            o=d.fold!=f; fpr,tpr,t=roc_curve(y[o],p[o]); th=t[np.argmax(tpr-fpr)]; pred[~o]=p[~o]>=th   # threshold from other folds' OOF
        es.append(ece(y,p)); bas.append(balanced_accuracy_score(y,pred))
    rows.append(dict(dataset="BrEaST_US",model=m,bal_acc=np.mean(bas),ba_lo=np.min(bas),ba_hi=np.max(bas),ece=np.mean(es),ece_lo=np.min(es),ece_hi=np.max(es),prevalence=P[0].malignant.mean(),mean_pred=np.mean([d[f"score_{m}"].mean() for d in P])))
C=pd.DataFrame(rows); pd.set_option("display.width",220); print(C.round(3).to_string())
C.round(4).to_csv(f"{RESULTS}/m2_calibration_balacc.csv",index=False)

import numpy as np, pandas as pd, json, os, warnings; warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
def logit(p): p=np.clip(p,1e-4,1-1e-4); return np.log(p/(1-p))
def zfold(d,col):
    s=logit(d[col].values); z=np.empty_like(s)
    for f in np.unique(d.fold): m=d.fold.values==f; z[m]=(s[m]-s[m].mean())/s[m].std()
    return z
def parts(t,y,X,groups,binary_y,K=5):
    n=len(t); e=np.zeros(n); m1=np.zeros(n); m0=np.zeros(n)
    for tr,te in GroupKFold(K).split(X,t,groups):
        e[te]=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(X[tr],t[tr]).predict_proba(X[te])[:,1]
        if binary_y:
            om=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(np.column_stack([X[tr],t[tr]]),y[tr])
            m1[te]=om.predict_proba(np.column_stack([X[te],np.ones(len(te))]))[:,1]; m0[te]=om.predict_proba(np.column_stack([X[te],np.zeros(len(te))]))[:,1]
        else:
            for arm,mm in [(1,m1),(0,m0)]:
                sel=tr[t[tr]==arm]; mm[te]=make_pipeline(StandardScaler(),Ridge(alpha=1.0)).fit(X[sel],y[sel]).predict(X[te])
    return e,m1,m0
def variants(t,y,e,m1,m0):
    out={}
    for name,clip,trim in [("main_clip05",.05,None),("clip01",.01,None),("trim05",.05,.05),("trim10",.10,.10)]:
        keep=np.ones(len(t),bool) if trim is None else (e>=trim)&(e<=1-trim)
        if keep.sum()<20 or t[keep].min()==t[keep].max(): out[name]=np.nan; out[name+"_kept"]=keep.mean(); continue
        ec=np.clip(e[keep],clip,1-clip); tt,yy,a1,a0=t[keep],y[keep],m1[keep],m0[keep]
        out[name]=np.mean(a1-a0+tt*(yy-a1)/ec-(1-tt)*(yy-a0)/(1-ec)); out[name+"_kept"]=keep.mean()
    # overlap (ATO) weights: estimand on the population with equipoise
    w=e*(1-e); out["ato"]=np.sum(w*(m1-m0+t*(y-m1)/np.clip(e,.01,.99)-(1-t)*(y-m0)/np.clip(1-e,.01,.99)))/np.sum(w)
    return out
VAR=["main_clip05","clip01","trim05","trim10","ato"]
rows=[]
# ---- CBIS ----
SRC=f"{OUTPUTS}/cbis/"
for s in [0,1,2]:
    for les in ["mass","calc"]:
        d=pd.read_csv(f"{SRC}preds_{les}_train_oof_s{s}.csv"); d["area_na"]=d.lesion_area_log.isna().astype(float); d["lesion_area_log"]=d.lesion_area_log.fillna(d.lesion_area_log.median())
        G={"mass":{"shape":[c for c in d.columns if c.startswith("shape_")],"margin":[c for c in d.columns if c.startswith("margin_")]},
           "calc":{"type":[c for c in d.columns if c.startswith("calc_")],"dist":[c for c in d.columns if c.startswith("dist_")]}}[les]
        fd=pd.get_dummies(d.fold,prefix="f",drop_first=True).values.astype(float); zb=zfold(d,"score_bb"); yp=d.malignant.values.astype(float)
        for grp,cs in G.items():
            other=[c for gg,cc in G.items() if gg!=grp for c in cc]
            X=np.column_stack([d[other].values,d.density,d.subtlety,d.lesion_area_log,d.area_na,fd]).astype(float)
            for c in cs:
                t=d[c].values.astype(int); r=dict(data="CBIS",seed=s,lesion=les,concept=c)
                for o,y,b in [("bb",zb,False),("path",yp,True)]:
                    e,m1,m0=parts(t,y,X,d.patient_id.values,b); r["poor"]=np.mean((e<.02)|(e>.98))
                    for k,v in variants(t,y,e,m1,m0).items(): r[f"{o}_{k}"]=v
                rows.append(r)
# ---- BrEaST ----
SRC=f"{OUTPUTS}/breast/"
for s in [0,1,2]:
    d=pd.read_csv(f"{SRC}preds_us_oof_s{s}.csv").sort_values("lesion_id").reset_index(drop=True)
    for c in ["age","lesion_area_log"]: d[c+"_na"]=d[c].isna().astype(float); d[c]=d[c].fillna(d[c].median())
    G={"shape":["shape_irregular"],"margin":[c for c in d.columns if c.startswith("margin_")],"echo":["echo_hypoechoic"],
       "posterior":["posterior_shadowing","posterior_enhancement"],"halo":["halo_present"],"calc":["calc_present"]}
    fd=pd.get_dummies(d.fold,prefix="f",drop_first=True).values.astype(float); zb=zfold(d,"score_bb"); yp=d.malignant.values.astype(float)
    for grp,cs in G.items():
        other=[c for gg,cc in G.items() if gg!=grp for c in cc]
        X=np.column_stack([d[other].values,d.age,d.age_na,d.tissue_fatty,d.lesion_area_log,fd]).astype(float)
        for c in cs:
            t=d[c].values.astype(int); r=dict(data="BrEaST",seed=s,lesion="us",concept=c)
            for o,y,b in [("bb",zb,False),("path",yp,True)]:
                e,m1,m0=parts(t,y,X,d.lesion_id.values,b); r["poor"]=np.mean((e<.02)|(e>.98))
                for k,v in variants(t,y,e,m1,m0).items(): r[f"{o}_{k}"]=v
            rows.append(r)
SA=pd.DataFrame(rows)
num=[c for c in SA.columns if c not in("data","seed","lesion","concept")]
SM=SA.groupby(["data","lesion","concept"],sort=False)[num].mean().reset_index()
SM["poor"]=SA.groupby(["data","lesion","concept"],sort=False).poor.max().values; SM["good"]=SM.poor<=0.10
def rho(df,a,b):
    x=df[[a,b]].dropna(); return (float(spearmanr(x[a],x[b]).correlation) if len(x)>2 else np.nan), len(x)
summ=[]
for dat in ["CBIS","BrEaST"]:
    for sub in ["all","good"]:
        df=SM[SM.data==dat]; df=df if sub=="all" else df[df.good]
        for v in VAR:
            r_,n_=rho(df,f"bb_{v}",f"path_{v}"); summ.append(dict(data=dat,concepts=sub,variant=v,rho_H2=r_,n=n_,mean_kept=df[f"bb_{v}_kept"].mean() if f"bb_{v}_kept" in df else 1.0))
summ=pd.DataFrame(summ); print(summ.round(3).to_string())
key=SM[SM.concept.isin(["calc_amorphous","arch_distortion","calc_pleomorphic","posterior_shadowing","margin_not_circumscribed"])]
print(key[["data","concept","poor"]+[f"bb_{v}" for v in VAR]+[f"path_{v}" for v in VAR]+["bb_trim10_kept"]].round(3).to_string())
summ.round(4).to_csv(f"{RESULTS}/m2_overlap_sensitivity_summary.csv",index=False); SM.round(4).to_csv(f"{RESULTS}/m2_overlap_sensitivity_concepts.csv",index=False)
