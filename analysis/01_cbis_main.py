"""CBIS-DDSM main analysis: performance, concept AUROC, AIPW audit, H2 and intervention check.

Input: model_outputs/cbis/. Output: results/m2v2_*."""
from paths import OUTPUTS, RESULTS
import numpy as np, pandas as pd, json, os, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
SRC=f"{OUTPUTS}/cbis/"; SEEDS=[0,1,2]; MODELS=["bb","cbm","proto","frozen"]; LES=["mass","calc"]
D={}
for s in SEEDS:
    for les in LES:
        for k in ["train_oof","test"]:
            d=pd.read_csv(f"{SRC}preds_{les}_{k}_s{s}.csv"); d["area_na"]=d.lesion_area_log.isna().astype(float); d["lesion_area_log"]=d.lesion_area_log.fillna(d.lesion_area_log.median()); D[(les,k,s)]=d
        D[(les,"interv",s)]=pd.read_csv(f"{SRC}interv_{les}_test_s{s}.csv")
GROUPS={"mass":{"shape":[c for c in D[("mass","test",0)].columns if c.startswith("shape_")],"margin":[c for c in D[("mass","test",0)].columns if c.startswith("margin_")]},
        "calc":{"type":[c for c in D[("calc","test",0)].columns if c.startswith("calc_")],"dist":[c for c in D[("calc","test",0)].columns if c.startswith("dist_")]}}
def logit(p): p=np.clip(p,1e-4,1-1e-4); return np.log(p/(1-p))
rng=np.random.default_rng(0)
def cluster_boot(d,B=2000):
    pats=d.patient_id.unique(); idx={p:np.where(d.patient_id.values==p)[0] for p in pats}; y=d.malignant.values
    S={m:d[f"score_{m}"].values for m in MODELS}; out={m:[] for m in MODELS}
    for b in range(B):
        ii=np.concatenate([idx[p] for p in rng.choice(pats,len(pats))])
        if y[ii].min()==y[ii].max(): continue
        for m in MODELS: out[m].append(roc_auc_score(y[ii],S[m][ii]))
    return {m:np.array(v) for m,v in out.items()}
def ens_test(les):
    ds=[D[(les,"test",s)].set_index("lesion_id") for s in SEEDS]; base=ds[0].copy()
    for m in MODELS: base[f"score_{m}"]=1/(1+np.exp(-np.mean([logit(x.loc[base.index,f"score_{m}"].values) for x in ds],axis=0)))
    for m in ["cbm","proto"]:
        for c in sum(GROUPS[les].values(),[]): base[f"pc_{m}_{c}"]=np.mean([x.loc[base.index,f"pc_{m}_{c}"].values for x in ds],axis=0)
    return base.reset_index()
# ---- performance ----
perf=[]
for les in LES:
    E=ens_test(les); bs=cluster_boot(E)
    per_seed={m:[roc_auc_score(D[(les,"test",s)].malignant,D[(les,"test",s)][f"score_{m}"]) for s in SEEDS] for m in MODELS}
    for m in MODELS:
        a=roc_auc_score(E.malignant,E[f"score_{m}"]); lo,hi=np.percentile(bs[m],[2.5,97.5])
        r=dict(lesion=les,model=m,n=len(E),n_pat=E.patient_id.nunique(),ens_auc=a,lo=lo,hi=hi,seed_mean=np.mean(per_seed[m]),seed_sd=np.std(per_seed[m],ddof=1),
               s0=per_seed[m][0],s1=per_seed[m][1],s2=per_seed[m][2])
        if m!="bb":
            dl=bs[m]-bs["bb"]; r.update(delta=a-roc_auc_score(E.malignant,E.score_bb),d_lo=np.percentile(dl,2.5),d_hi=np.percentile(dl,97.5),
               p_delta_below_m003=np.mean(dl<-0.03), seed_delta_mean=np.mean(np.array(per_seed[m])-np.array(per_seed["bb"])))
        perf.append(r)
perf=pd.DataFrame(perf); print(perf.round(4).to_string())
# ---- concept AUROC (3-seed ensemble) ----
cauc=[]
for les in LES:
    E=ens_test(les)
    for c in sum(GROUPS[les].values(),[]):
        cauc.append(dict(lesion=les,concept=c,n_pos=int(E[c].sum()),cbm=roc_auc_score(E[c],E[f"pc_cbm_{c}"]),proto=roc_auc_score(E[c],E[f"pc_proto_{c}"])))
cauc=pd.DataFrame(cauc); print(cauc.round(3).to_string()); print("macro",cauc.groupby("lesion")[["cbm","proto"]].mean().round(3).to_dict())

def zfold(d,col):
    s=logit(d[col].values); z=np.empty_like(s)
    for f in np.unique(d.fold):
        m=d.fold.values==f; z[m]=(s[m]-s[m].mean())/s[m].std()
    return z
def aipw(t,y,X,groups,binary_y=False,K=5):
    n=len(t); e=np.zeros(n); m1=np.zeros(n); m0=np.zeros(n)
    for tr,te in GroupKFold(K).split(X,t,groups):
        e[te]=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(X[tr],t[tr]).predict_proba(X[te])[:,1]
        if binary_y:
            om=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(np.column_stack([X[tr],t[tr]]),y[tr])
            m1[te]=om.predict_proba(np.column_stack([X[te],np.ones(len(te))]))[:,1]; m0[te]=om.predict_proba(np.column_stack([X[te],np.zeros(len(te))]))[:,1]
        else:
            for arm,mm in [(1,m1),(0,m0)]:
                sel=tr[t[tr]==arm]; mm[te]=make_pipeline(StandardScaler(),Ridge(alpha=1.0)).fit(X[sel],y[sel]).predict(X[te])
    poor=np.mean((e<0.02)|(e>0.98)); ec=np.clip(e,0.05,0.95)
    phi=m1-m0+t*(y-m1)/ec-(1-t)*(y-m0)/(1-ec); est=phi.mean()
    g=pd.Series(phi-est).groupby(groups).sum().values
    return est,np.sqrt((g**2).sum())/n,y[t==1].mean()-y[t==0].mean(),poor
rows=[]
for s in SEEDS:
    for les,g in GROUPS.items():
        d=D[(les,"train_oof",s)].reset_index(drop=True); iv=D[(les,"interv",s)]; te=D[(les,"test",s)]; assert (iv.lesion_id.values==te.lesion_id.values).all()
        outs={"bb":zfold(d,"score_bb"),"cbm":zfold(d,"score_cbm"),"proto":zfold(d,"score_proto"),"path":d.malignant.values.astype(float)}
        fd=pd.get_dummies(d.fold,prefix="f",drop_first=True).values.astype(float)
        for grp,cs in g.items():
            other=[c for gg,cc in g.items() if gg!=grp for c in cc]
            for c in cs:
                t=d[c].values.astype(int)
                X=np.column_stack([d[other].values,d.density,d.subtlety,d.lesion_area_log,d.area_na,fd]).astype(float)
                X0=np.column_stack([d[other].values,d.density,d.subtlety,fd]).astype(float)
                r=dict(seed=s,lesion=les,concept=c)
                for o,y in outs.items():
                    est,se,raw,poor=aipw(t,y,X,d.patient_id.values,o=="path"); r.update({f"{o}_aipw":est,f"{o}_se":se,f"{o}_raw":raw})
                r["poor_overlap"]=poor
                r["bb_aipw_nosize"]=aipw(t,outs["bb"],X0,d.patient_id.values)[0]; r["path_aipw_nosize"]=aipw(t,outs["path"],X0,d.patient_id.values,True)[0]
                for m in ["cbm","proto"]:
                    r[f"{m}_interv"]=np.mean(logit(iv[f"{m}_do1_{c}"].values)-logit(iv[f"{m}_do0_{c}"].values))/logit(te[f"score_{m}"].values).std()
                rows.append(r)
AS=pd.DataFrame(rows)
num=[c for c in AS.columns if c not in("seed","lesion","concept")]
M=AS.groupby(["lesion","concept"],sort=False)[num].mean().reset_index()
M["poor_overlap"]=AS.groupby(["lesion","concept"],sort=False).poor_overlap.max().values
M["bb_seed_sd"]=AS.groupby(["lesion","concept"],sort=False).bb_aipw.std().values
for o in ["bb","cbm","proto","path"]: M[f"{o}_lo"]=M[f"{o}_aipw"]-1.96*M[f"{o}_se"]; M[f"{o}_hi"]=M[f"{o}_aipw"]+1.96*M[f"{o}_se"]
M["good"]=M.poor_overlap<=0.10
pd.set_option("display.width",260)
print(M[["lesion","concept","poor_overlap","bb_raw","bb_aipw_nosize","bb_aipw","bb_lo","bb_hi","bb_seed_sd","path_aipw","path_lo","path_hi","cbm_interv","proto_interv"]].round(3).to_string())
def rho(df,a,b): return float(spearmanr(df[a],df[b]).correlation)
H={"H2_rho_all":rho(M,"bb_aipw","path_aipw"),"H2_rho_good":rho(M[M.good],"bb_aipw","path_aipw"),"n_good":int(M.good.sum()),
   "raw_rho_all":rho(M,"bb_raw","path_aipw"),"nosize_rho_all":rho(M,"bb_aipw_nosize","path_aipw_nosize"),
   "H2_rho_per_seed":[rho(AS[AS.seed==s],"bb_aipw","path_aipw") for s in SEEDS],
   "seed_corr_bb_aipw":[float(np.corrcoef(AS[AS.seed==a].bb_aipw,AS[AS.seed==b].bb_aipw)[0,1]) for a,b in [(0,1),(0,2),(1,2)]]}
for les in LES:
    for m in ["cbm","proto"]: H[f"faith_{les}_{m}"]=rho(M[M.lesion==les],f"{m}_interv",f"{m}_aipw")
print({k:(np.round(v,3).tolist() if isinstance(v,list) else round(v,3)) for k,v in H.items()})
for les in LES:
    d=D[(les,"train_oof",0)]; print(les,"r(area,z-bb) per seed:",[round(np.corrcoef(D[(les,'train_oof',s)].lesion_area_log,zfold(D[(les,'train_oof',s)],'score_bb'))[0,1],3) for s in SEEDS],"r(area,malig):",round(np.corrcoef(d.lesion_area_log,d.malignant)[0,1],3))
O=RESULTS
perf.round(4).to_csv(f"{O}/m2v2_3seed_performance.csv",index=False); cauc.round(4).to_csv(f"{O}/m2v2_3seed_concept_auc.csv",index=False)
M.round(4).to_csv(f"{O}/m2v2_3seed_aipw_audit.csv",index=False); AS.round(4).to_csv(f"{O}/m2v2_aipw_per_seed.csv",index=False)
json.dump(H,open(f"{O}/m2v2_3seed_h2_summary.json","w"),indent=1)
