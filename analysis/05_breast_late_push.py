"""Post hoc late-push run of the guided Proto-CBM on BrEaST, against the early-push run.

Input: model_outputs/{breast,breast_guided_early,breast_guided_late}/ and results/m2us_aipw_audit.csv (run 02 first). Output: results/m2v4_us_latepush_*."""
from paths import OUTPUTS, RESULTS
import numpy as np, pandas as pd, json, os, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score, roc_curve, balanced_accuracy_score
pd.set_option("display.width",250); pd.set_option("display.max_columns",40)
U2=f"{OUTPUTS}/breast/"; SEEDS=[0,1,2]
DIR={"early":f"{OUTPUTS}/breast_guided_early/","late":f"{OUTPUTS}/breast_guided_late/"}
logit=lambda p:(lambda q:np.log(q/(1-q)))(np.clip(p,1e-4,1-1e-4))
def zf(sc,f):
    s=logit(np.asarray(sc)); z=np.empty_like(s); f=np.asarray(f)
    for k in np.unique(f): m=f==k; z[m]=(s[m]-s[m].mean())/s[m].std()
    return z
def ece(y,p,nb=10):
    b=np.minimum((p*nb).astype(int),nb-1); return sum(abs(y[b==k].mean()-p[b==k].mean())*np.mean(b==k) for k in range(nb) if (b==k).any())
P={}
for s in SEEDS:
    a=pd.read_csv(f"{U2}preds_us_oof_s{s}.csv")
    for k,d in DIR.items():
        b=pd.read_csv(f"{d}preds4_us_oof_s{s}.csv").drop(columns="seed"); b.columns=[c if c=="lesion_id" else ("fold_"+k if c=="fold" else c.replace("proto4",k)) for c in b]
        a=a.merge(b,on="lesion_id",validate="1:1")
    a=a.sort_values("lesion_id").reset_index(drop=True); assert len(a)==252 and (a.fold==a.fold_early).all() and (a.fold==a.fold_late).all(); P[s]=a
y=P[0].malignant.values; M=["bb","cbm","proto","early","late","frozen"]; E={m:np.mean([zf(P[s]["score_"+m],P[s].fold) for s in SEEDS],0) for m in M}
rg=np.random.default_rng(0); BI=[rg.integers(0,252,252) for _ in range(2000)]; bs={m:np.array([roc_auc_score(y[i],E[m][i]) for i in BI]) for m in M}; R=[]
for m in M:
    r=dict(model=m,ens=roc_auc_score(y,E[m]),lo=np.percentile(bs[m],2.5),hi=np.percentile(bs[m],97.5))
    for ref in ["bb","early","proto"]:
        d=bs[m]-bs[ref]; r.update({f"d_{ref}":r["ens"]-roc_auc_score(y,E[ref]),f"d_{ref}_lo":np.percentile(d,2.5),f"d_{ref}_hi":np.percentile(d,97.5)})
    pl=[roc_auc_score(y,P[s]["score_"+m]) for s in SEEDS]; r.update(pooled=np.mean(pl),pooled_s=[round(x,3) for x in pl],foldmean=np.mean([roc_auc_score(y[P[s].fold==f],P[s]["score_"+m][P[s].fold==f]) for s in SEEDS for f in range(5)]))
    es,ba=[],[]
    for s in SEEDS:
        d=P[s]; p=d["score_"+m].values; h=np.zeros(252,bool)
        for f in range(5):
            o=d.fold!=f; a,b,t=roc_curve(y[o],p[o]); h[~o]=p[~o]>=t[np.argmax(b-a)]
        es.append(ece(y,p)); ba.append(balanced_accuracy_score(y,h))
    r.update(ba=np.mean(ba),ba_min=min(ba),ba_max=max(ba),ece=np.mean(es),ece_min=min(es),ece_max=max(es)); R.append(r)
R=pd.DataFrame(R); print(R.round(4).T.to_string())
CU=[c[8:] for c in P[0] if c.startswith("pc_late_")]
cu=pd.DataFrame([dict(concept=c,n_pos=int(P[0][c].sum()),**{m:roc_auc_score(P[0][c],np.mean([P[s][f"pc_{m}_{c}"] for s in SEEDS],0)) for m in ["cbm","proto","early","late"]}) for c in CU]); print(cu.round(3).to_string()); print(cu.mean(numeric_only=True).round(3).to_dict())
pc={m:[np.mean([P[s][f"pc_{m}_{c}"] for s in SEEDS],0) for c in CU] for m in ["cbm","late"]}
dd=[np.mean([roc_auc_score(P[0][c].values[i],pc["late"][j][i])-roc_auc_score(P[0][c].values[i],pc["cbm"][j][i]) for j,c in enumerate(CU)]) for i in BI[:500]]; print("concept macro late-cbm CI",np.percentile(dd,[2.5,97.5]).round(3))
Q=[];LC=[]
for k,d in DIR.items():
    for r in json.load(open(d+"train_log4_us.json"))["runs"]:
        a=np.array(r["proto_auc"],float); Q.append(dict(run=k,seed=r["seed"],fold=r["fold"],loc=r["loc_oof"],chance=r["loc_chance"],proto_auc=r["proto_auc_mean"],lt55=r["proto_auc_lt055"],dmean=np.mean(r["push_d_mean"]),dmax=max(r["push_d_mean"]),best_epoch=r["best_epoch"],inner=r["inner_val_auc"],inv=(a<.4).sum())); LC+=[dict(run=k,concept=c,loc=l,pauc=np.mean(x)) for c,l,x in zip(CU,r["loc_per_concept"],a)]
Q=pd.DataFrame(Q); print(Q.groupby("run").mean().round(3).T.to_string()); print(Q[Q.run=="late"].round(3).to_string()); LC=pd.DataFrame(LC); print(LC.pivot_table(index="concept",columns="run",values=["loc","pauc"],sort=False).round(3).to_string())
z=np.load(DIR["late"]+"prototypes4_us_s0_fold0.npz"); print("order ok",list(z["concepts"])==CU,z.files)
c=np.array([r["curve"] for r in json.load(open(DIR["late"]+"train_log4_us.json"))["runs"]],float).mean(0); print("late mean curve",c.round(3).tolist())
R.round(4).to_csv(f"{RESULTS}/m2v4_us_latepush_performance.csv",index=False); cu.round(4).to_csv(f"{RESULTS}/m2v4_us_latepush_concept_auc.csv",index=False); Q.round(4).to_csv(f"{RESULTS}/m2v4_us_latepush_fold_quality.csv",index=False)

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
GRP={"shape":["shape_irregular"],"margin":[c for c in CU if c.startswith("margin_")],"echo":["echo_hypoechoic"],"posterior":["posterior_shadowing","posterior_enhancement"],"halo":["halo_present"],"calc":["calc_present"]}
def aipw(t,yv,X,g,K=5):
    n=len(t); e,m1,m0=np.zeros(n),np.zeros(n),np.zeros(n)
    for tr,te in GroupKFold(K).split(X,t,g):
        e[te]=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(X[tr],t[tr]).predict_proba(X[te])[:,1]
        for arm,mm in [(1,m1),(0,m0)]:
            q=tr[t[tr]==arm]; mm[te]=make_pipeline(StandardScaler(),Ridge(alpha=1.0)).fit(X[q],yv[q]).predict(X[te])
    ec=np.clip(e,.05,.95); return (m1-m0+t*(yv-m1)/ec-(1-t)*(yv-m0)/(1-ec)).mean()
rows=[]
for s in SEEDS:
    d=P[s].copy()
    for c in ["age","lesion_area_log"]: d[c+"_na"]=d[c].isna().astype(float); d[c]=d[c].fillna(d[c].median())
    iv=pd.read_csv(f"{DIR['late']}interv4_us_oof_s{s}.csv").set_index("lesion_id").loc[d.lesion_id]; fd=pd.get_dummies(d.fold,drop_first=True).values.astype(float)
    sd=np.mean([logit(d.score_late.values[d.fold==f]).std() for f in range(5)])
    for g,cs in GRP.items():
        o=[c for gg,cc in GRP.items() if gg!=g for c in cc]; X=np.column_stack([d[o].values,d.age,d.age_na,d.tissue_fatty,d.lesion_area_log,fd]).astype(float)
        for c in cs:
            t=d[c].values.astype(int); rows.append(dict(seed=s,concept=c,late_aipw=aipw(t,zf(d.score_late,d.fold),X,d.lesion_id.values),bb_aipw=aipw(t,zf(d.score_bb,d.fold),X,d.lesion_id.values),late_interv=np.mean(logit(iv[f"proto4_do1_{c}"].values)-logit(iv[f"proto4_do0_{c}"].values))/sd))
A=pd.DataFrame(rows); MM=A.groupby("concept",sort=False)[["late_aipw","bb_aipw","late_interv"]].mean().reset_index()
ref=pd.read_csv(f"{RESULTS}/m2us_aipw_audit.csv")[["concept","bb_aipw","path_aipw"]]; MM=MM.merge(ref,on="concept",suffixes=("","_old")); print("reproduces",np.abs(MM.bb_aipw-MM.bb_aipw_old).max()); print(MM.round(3).to_string())
sp=lambda a,b:round(float(spearmanr(a,b).correlation),3)
print("faith",sp(MM.late_interv,MM.late_aipw),[sp(q.late_interv,q.late_aipw) for _,q in A.groupby("seed")],"vs path",sp(MM.late_aipw,MM.path_aipw),"vs bb",sp(MM.late_aipw,MM.bb_aipw))
MM.drop(columns="bb_aipw_old").round(4).to_csv(f"{RESULTS}/m2v4_us_latepush_aipw.csv",index=False)
print("push d by epoch29 vs later",Q[Q.run=="late"].groupby(Q.best_epoch==29).dmean.mean().round(3).to_dict(),"n",(Q[Q.run=="late"].best_epoch==29).sum())
