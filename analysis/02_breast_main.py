"""BrEaST main analysis: performance, concept AUROC, AIPW audit, H2 and intervention check.

Input: model_outputs/breast/. Output: results/m2us_*."""
from paths import OUTPUTS, RESULTS
import numpy as np, pandas as pd, json, os, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
SRC=f"{OUTPUTS}/breast/"; SEEDS=[0,1,2]; MODELS=["bb","cbm","proto","frozen"]
P={s:pd.read_csv(f"{SRC}preds_us_oof_s{s}.csv").sort_values("lesion_id").reset_index(drop=True) for s in SEEDS}
IV={s:pd.read_csv(f"{SRC}interv_us_oof_s{s}.csv").sort_values("lesion_id").reset_index(drop=True) for s in SEEDS}
for s in SEEDS:
    assert (P[s].lesion_id.values==P[0].lesion_id.values).all() and (IV[s].lesion_id.values==P[s].lesion_id.values).all()
    for c in ["age","lesion_area_log"]: P[s][c+"_na"]=P[s][c].isna().astype(float); P[s][c]=P[s][c].fillna(P[s][c].median())
GRP={"shape":["shape_irregular"],"margin":[c for c in P[0].columns if c.startswith("margin_") ],"echo":["echo_hypoechoic"],
     "posterior":["posterior_shadowing","posterior_enhancement"],"halo":["halo_present"],"calc":["calc_present"]}
CON=sum(GRP.values(),[]); print("n",len(P[0]),"malig",P[0].malignant.sum(),"NA age/area",P[0].age_na.sum(),P[0].lesion_area_log_na.sum())
def logit(p): p=np.clip(p,1e-4,1-1e-4); return np.log(p/(1-p))
def zfold(d,col):
    s=logit(d[col].values); z=np.empty_like(s)
    for f in np.unique(d.fold): m=d.fold.values==f; z[m]=(s[m]-s[m].mean())/s[m].std()
    return z
y=P[0].malignant.values
# ensemble OOF: mean of fold-z-scored logits across seeds (removes per-fold scale shifts), also raw-logit mean
E={m:np.mean([zfold(P[s],f"score_{m}") for s in SEEDS],axis=0) for m in MODELS}
Eraw={m:np.mean([logit(P[s][f"score_{m}"].values) for s in SEEDS],axis=0) for m in MODELS}
rng=np.random.default_rng(0); B=2000; bs={m:[] for m in MODELS}
for b in range(B):
    ii=rng.integers(0,len(y),len(y))
    for m in MODELS: bs[m].append(roc_auc_score(y[ii],E[m][ii]))
bs={m:np.array(v) for m,v in bs.items()}
rows=[]
for m in MODELS:
    ps=[roc_auc_score(y,P[s][f"score_{m}"]) for s in SEEDS]
    fm=[np.mean([roc_auc_score(y[P[s].fold==f],P[s][f"score_{m}"][P[s].fold==f]) for f in range(5)]) for s in SEEDS]
    a=roc_auc_score(y,E[m]); r=dict(model=m,ens_auc_z=a,lo=np.percentile(bs[m],2.5),hi=np.percentile(bs[m],97.5),ens_auc_raw=roc_auc_score(y,Eraw[m]),
        pooled_seed_mean=np.mean(ps),pooled_seed_min=np.min(ps),pooled_seed_max=np.max(ps),foldmean_seed_mean=np.mean(fm))
    if m!="bb":
        dl=bs[m]-bs["bb"]; r.update(delta=a-roc_auc_score(y,E["bb"]),d_lo=np.percentile(dl,2.5),d_hi=np.percentile(dl,97.5),p_below_m003=np.mean(dl<-0.03))
    rows.append(r)
perf=pd.DataFrame(rows); print(perf.round(4).to_string())
cauc=pd.DataFrame([dict(concept=c,n_pos=int(P[0][c].sum()),**{m:roc_auc_score(P[0][c],np.mean([P[s][f"pc_{m}_{c}"] for s in SEEDS],axis=0)) for m in ["cbm","proto"]}) for c in CON])
print(cauc.round(3).to_string()); print("macro",cauc[["cbm","proto"]].mean().round(3).to_dict())
lg=json.load(open(SRC+"train_log_us.json")); L=pd.DataFrame(lg["runs"]); print(L.groupby("kind")[["best_epoch","inner_val_auc","oof_fold_auc","concept_macro_auc"]].mean().round(3))

def aipw(t,yv,X,groups,binary_y=False,K=5):
    n=len(t); e=np.zeros(n); m1=np.zeros(n); m0=np.zeros(n)
    for tr,te in GroupKFold(K).split(X,t,groups):
        e[te]=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(X[tr],t[tr]).predict_proba(X[te])[:,1]
        if binary_y:
            om=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(np.column_stack([X[tr],t[tr]]),yv[tr])
            m1[te]=om.predict_proba(np.column_stack([X[te],np.ones(len(te))]))[:,1]; m0[te]=om.predict_proba(np.column_stack([X[te],np.zeros(len(te))]))[:,1]
        else:
            for arm,mm in [(1,m1),(0,m0)]:
                sel=tr[t[tr]==arm]; mm[te]=make_pipeline(StandardScaler(),Ridge(alpha=1.0)).fit(X[sel],yv[sel]).predict(X[te])
    poor=np.mean((e<0.02)|(e>0.98)); ec=np.clip(e,0.05,0.95)
    phi=m1-m0+t*(yv-m1)/ec-(1-t)*(yv-m0)/(1-ec); est=phi.mean()
    g=pd.Series(phi-est).groupby(groups).sum().values
    return est,np.sqrt((g**2).sum())/n,yv[t==1].mean()-yv[t==0].mean(),poor
rows=[]
for s in SEEDS:
    d=P[s]; iv=IV[s]
    outs={"bb":zfold(d,"score_bb"),"cbm":zfold(d,"score_cbm"),"proto":zfold(d,"score_proto"),"path":d.malignant.values.astype(float)}
    fd=pd.get_dummies(d.fold,prefix="f",drop_first=True).values.astype(float)
    for g,cs in GRP.items():
        other=[c for gg,cc in GRP.items() if gg!=g for c in cc]
        for c in cs:
            t=d[c].values.astype(int)
            X=np.column_stack([d[other].values,d.age,d.age_na,d.tissue_fatty,d.lesion_area_log,fd]).astype(float)
            X0=np.column_stack([d[other].values,d.age,d.age_na,d.tissue_fatty,fd]).astype(float)
            r=dict(seed=s,concept=c,n_pos=int(t.sum()))
            for o,yv in outs.items():
                est,se,raw,poor=aipw(t,yv,X,d.lesion_id.values,o=="path"); r.update({f"{o}_aipw":est,f"{o}_se":se,f"{o}_raw":raw})
            r["poor_overlap"]=poor
            r["bb_aipw_nosize"]=aipw(t,outs["bb"],X0,d.lesion_id.values)[0]; r["path_aipw_nosize"]=aipw(t,outs["path"],X0,d.lesion_id.values,True)[0]
            for m in ["cbm","proto"]:
                sd=np.mean([logit(d[f"score_{m}"].values[d.fold==f]).std() for f in range(5)])
                r[f"{m}_interv"]=np.mean(logit(iv[f"{m}_do1_{c}"].values)-logit(iv[f"{m}_do0_{c}"].values))/sd
            rows.append(r)
AS=pd.DataFrame(rows); num=[c for c in AS.columns if c not in("seed","concept")]
M=AS.groupby("concept",sort=False)[num].mean().reset_index()
M["poor_overlap"]=AS.groupby("concept",sort=False).poor_overlap.max().values
for o in ["bb","cbm","proto","path"]: M[f"{o}_lo"]=M[f"{o}_aipw"]-1.96*M[f"{o}_se"]; M[f"{o}_hi"]=M[f"{o}_aipw"]+1.96*M[f"{o}_se"]
M["good"]=M.poor_overlap<=0.10
pd.set_option("display.width",260)
print(M[["concept","n_pos","poor_overlap","bb_raw","bb_aipw_nosize","bb_aipw","bb_lo","bb_hi","path_raw","path_aipw","path_lo","path_hi","cbm_interv","proto_interv"]].round(3).to_string())
def rho(df,a,b): return float(spearmanr(df[a],df[b]).correlation)
H={"H2_rho_all":rho(M,"bb_aipw","path_aipw"),"H2_rho_good":rho(M[M.good],"bb_aipw","path_aipw") if M.good.sum()>2 else None,"n_good":int(M.good.sum()),
   "raw_rho_all":rho(M,"bb_raw","path_aipw"),"nosize_rho_all":rho(M,"bb_aipw_nosize","path_aipw_nosize"),
   "H2_rho_per_seed":[rho(AS[AS.seed==s],"bb_aipw","path_aipw") for s in SEEDS],
   "seed_corr_bb_aipw":[float(np.corrcoef(AS[AS.seed==a].bb_aipw,AS[AS.seed==b].bb_aipw)[0,1]) for a,b in [(0,1),(0,2),(1,2)]],
   "faith_cbm":rho(M,"cbm_interv","cbm_aipw"),"faith_proto":rho(M,"proto_interv","proto_aipw"),
   "r_area_zbb":[float(np.corrcoef(P[s].lesion_area_log,zfold(P[s],"score_bb"))[0,1]) for s in SEEDS],"r_area_malig":float(np.corrcoef(P[0].lesion_area_log,y)[0,1])}
print({k:(np.round(v,3).tolist() if isinstance(v,list) else (round(v,3) if isinstance(v,float) else v)) for k,v in H.items()})
# H3: rank of margin concepts by path / bb effect
print("rank by |path_aipw|:",M.assign(a=M.path_aipw.abs()).sort_values("a",ascending=False).concept.tolist()[:5])
O=RESULTS
perf.round(4).to_csv(f"{O}/m2us_performance.csv",index=False); cauc.round(4).to_csv(f"{O}/m2us_concept_auc.csv",index=False)
M.round(4).to_csv(f"{O}/m2us_aipw_audit.csv",index=False); AS.round(4).to_csv(f"{O}/m2us_aipw_per_seed.csv",index=False)
json.dump(H,open(f"{O}/m2us_h2_summary.json","w"),indent=1)
