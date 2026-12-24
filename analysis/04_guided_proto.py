"""Guided Proto-CBM on CBIS-DDSM and BrEaST (early push): performance, calibration, prototype quality, reliance.

Input: model_outputs/{cbis,cbis_guided,breast,breast_guided_early}/ and results/m2v2_3seed_aipw_audit.csv (run 01 first). Output: results/m2v4_*."""
from paths import OUTPUTS, RESULTS
import numpy as np, pandas as pd, json, os, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score, roc_curve, balanced_accuracy_score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
pd.set_option("display.width",250); pd.set_option("display.max_columns",40)
S2=f"{OUTPUTS}/cbis/"; S4=f"{OUTPUTS}/cbis_guided/"
SEEDS=[0,1,2]; LES=["mass","calc"]; MODELS=["bb","cbm","proto4","proto","frozen"]
logit=lambda p:(lambda q:np.log(q/(1-q)))(np.clip(p,1e-4,1-1e-4)); sig=lambda x:1/(1+np.exp(-x))
D={}
for s in SEEDS:
    for les in LES:
        for k in ["train_oof","test"]:
            d=pd.read_csv(f"{S2}preds_{les}_{k}_s{s}.csv"); v=pd.read_csv(f"{S4}preds4_{les}_{k}_s{s}.csv")
            assert v.lesion_id.is_unique and set(v.lesion_id)==set(d.lesion_id)
            if "fold" in v and k=="train_oof": assert (d.set_index("lesion_id").fold==v.set_index("lesion_id").fold.reindex(d.lesion_id)).all()
            d=d.merge(v.drop(columns=[c for c in ["fold","seed"] if c in v]),on="lesion_id",validate="1:1"); assert d.score_proto4.notna().all()
            d["area_na"]=d.lesion_area_log.isna().astype(float); d["lesion_area_log"]=d.lesion_area_log.fillna(d.lesion_area_log.median()); D[les,k,s]=d
        i4=pd.read_csv(f"{S4}interv4_{les}_test_s{s}.csv").set_index("lesion_id"); D[les,"iv4",s]=i4.loc[D[les,"test",s].lesion_id]
G={"mass":{g:[c for c in D["mass","test",0] if c.startswith(g+"_")] for g in ["shape","margin"]},"calc":{g:[c for c in D["calc","test",0] if c.startswith(g+"_")] for g in ["calc","dist"]}}
C={l:sum(G[l].values(),[]) for l in LES}
def ens(les):
    ds=[D[les,"test",s].set_index("lesion_id") for s in SEEDS]; b=ds[0].copy()
    for m in MODELS: b["score_"+m]=sig(np.mean([logit(x.loc[b.index,"score_"+m].values) for x in ds],0))
    for m in ["cbm","proto4","proto"]:
        for c in C[les]: b[f"pc_{m}_{c}"]=np.mean([x.loc[b.index,f"pc_{m}_{c}"].values for x in ds],0)
    return b.reset_index()
def ece(y,p,nb=10):
    b=np.minimum((p*nb).astype(int),nb-1); return sum(abs(y[b==k].mean()-p[b==k].mean())*np.mean(b==k) for k in range(nb) if (b==k).any())
rng=np.random.default_rng(0); perf=[];cauc=[]
for les in LES:
    E=ens(les); y=E.malignant.values; pats=E.patient_id.unique(); ix={p:np.where(E.patient_id.values==p)[0] for p in pats}
    macro=lambda ii,m:np.mean([roc_auc_score(E[c].values[ii],E[f"pc_{m}_{c}"].values[ii]) for c in C[les] if 0<E[c].values[ii].sum()<len(ii)])
    # recalibration: Platt on OOF logits of each seed, applied to that seed's test logit, then averaged
    pr={}; th={}
    for m in MODELS:
        L=[];t=[]
        for s in SEEDS:
            o=D[les,"train_oof",s]; lr=LogisticRegression(C=1e6).fit(logit(o["score_"+m].values)[:,None],o.malignant)
            L.append(lr.decision_function(logit(D[les,"test",s].set_index("lesion_id").loc[E.lesion_id,"score_"+m].values)[:,None]))
            f,tp,tt=roc_curve(o.malignant,o["score_"+m]); t.append(tt[np.argmax(tp-f)])
        pr[m]=sig(np.mean(L,0)); th[m]=np.median(t)
    bs={m:[] for m in MODELS}; cm={m:[] for m in ["cbm","proto4"]}
    for b in range(2000):
        ii=np.concatenate([ix[p] for p in rng.choice(pats,len(pats))])
        for m in MODELS: bs[m].append(roc_auc_score(y[ii],E["score_"+m].values[ii]))
        if b<500:
            for m in cm: cm[m].append(macro(ii,m))
    bs={m:np.array(v) for m,v in bs.items()}
    for m in MODELS:
        p=E["score_"+m].values; ps=[roc_auc_score(D[les,"test",s].malignant,D[les,"test",s]["score_"+m]) for s in SEEDS]
        r=dict(lesion=les,model=m,n=len(E),n_pat=len(pats),auc=roc_auc_score(y,p),lo=np.percentile(bs[m],2.5),hi=np.percentile(bs[m],97.5),s0=ps[0],s1=ps[1],s2=ps[2],seed_sd=np.std(ps,ddof=1))
        for ref in ["bb","cbm"]:
            if m!=ref: dl=bs[m]-bs[ref]; r.update({f"d_{ref}":r["auc"]-roc_auc_score(y,E["score_"+ref]),f"d_{ref}_lo":np.percentile(dl,2.5),f"d_{ref}_hi":np.percentile(dl,97.5)})
        r.update(ece=ece(y,p),ece_platt=ece(y,pr[m]),bal_acc=balanced_accuracy_score(y,p>=th[m]),mean_p=p.mean(),prev=y.mean()); perf.append(r)
    for c in C[les]: cauc.append(dict(lesion=les,concept=c,n_pos=int(E[c].sum()),**{m:roc_auc_score(E[c],E[f"pc_{m}_{c}"]) for m in ["cbm","proto4","proto"]}))
    dd=np.array(cm["proto4"])-np.array(cm["cbm"]); print(les,"concept macro diff proto4-cbm CI",np.percentile(dd,[2.5,97.5]).round(3))
perf=pd.DataFrame(perf); cauc=pd.DataFrame(cauc); print(perf.round(3).to_string()); print(cauc.round(3).to_string()); print(cauc.groupby("lesion")[["cbm","proto4","proto"]].mean().round(3))

perf.round(4).to_csv(f"{RESULTS}/m2v4_performance.csv",index=False); cauc.round(4).to_csv(f"{RESULTS}/m2v4_concept_auc.csv",index=False)
Q=[];PA=[]
for s in SEEDS:
    for r in json.load(open(f"{S4}train_log4_s{s}.json"))["runs"]:
        a=np.array(r["proto_auc"],float); Q.append(dict(lesion=r["lesion"],seed=s,fold=r["fold"],**{k:r[k] for k in ["loc_oof","loc_chance","loc_oof_v3zone","loc_chance_v3zone","proto_auc_mean","proto_auc_lt055","best_epoch"]},n_inv=int((a<.4).sum()),dmax=max(r["push_d_mean"])))
        for c,row in zip(C[r["lesion"]],a): PA+=[dict(lesion=r["lesion"],concept=c,seed=s,fold=r["fold"],proto=p,auc=x) for p,x in enumerate(row)]
Q=pd.DataFrame(Q);PA=pd.DataFrame(PA); print("order ok",[list(np.load(f"{S4}prototypes4_{l}_s0_fold0.npz")["concepts"])==C[l] for l in LES])
print(Q.groupby("lesion").agg(["mean","min","max"]).drop(columns=["seed","fold"]).round(3).T.to_string())
pq=PA.groupby(["lesion","concept"],sort=False).auc.agg(["mean","median","min","max",("lt55",lambda x:(x<.55).mean()),("lt40",lambda x:(x<.4).mean())]).reset_index(); print(pq.round(3).to_string())
pq.round(4).to_csv(f"{RESULTS}/m2v4_prototype_auc.csv",index=False); PA.to_csv(f"{RESULTS}/m2v4_prototype_auc_all.csv",index=False);  # one row per prototype, for Figure 2d
Q.round(4).to_csv(f"{RESULTS}/m2v4_fold_quality.csv",index=False)
for s in SEEDS:
    z=np.load(f"{S4}prototypes4_calc_s{s}_fold0.npz"); i=list(z["concepts"]).index("calc_fine_linear_branching"); d=D["calc","train_oof",s].set_index("lesion_id")
    print(s,d.loc[z["lesion_id"][3*i:3*i+3],C["calc"][:5]+["malignant"]].to_string(header=(s==0)))
def zf(sc,f):
    s=logit(np.asarray(sc)); z=np.empty_like(s); f=np.asarray(f)
    for k in np.unique(f): m=f==k; z[m]=(s[m]-s[m].mean())/s[m].std()
    return z
def aipw(t,y,X,g,K=5):
    n=len(t); e,m1,m0=np.zeros(n),np.zeros(n),np.zeros(n)
    for tr,te in GroupKFold(K).split(X,t,g):
        e[te]=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(X[tr],t[tr]).predict_proba(X[te])[:,1]
        for arm,mm in [(1,m1),(0,m0)]:
            q=tr[t[tr]==arm]; mm[te]=make_pipeline(StandardScaler(),Ridge(alpha=1.0)).fit(X[q],y[q]).predict(X[te])
    ec=np.clip(e,.05,.95); return (m1-m0+t*(y-m1)/ec-(1-t)*(y-m0)/(1-ec)).mean()
R=[]
for s in SEEDS:
  for les in LES:
    d=D[les,"train_oof",s]; te=D[les,"test",s]; iv=D[les,"iv4",s]; fd=pd.get_dummies(d.fold,drop_first=True).values.astype(float)
    y4,yb=zf(d.score_proto4,d.fold),zf(d.score_bb,d.fold)
    for g,cs in G[les].items():
      oth=[c for gg,cc in G[les].items() if gg!=g for c in cc]
      X=np.column_stack([d[oth].values,d.density,d.subtlety,d.lesion_area_log,d.area_na,fd]).astype(float)
      for c in cs:
        t=d[c].values.astype(int); R.append(dict(seed=s,lesion=les,concept=c,proto4_aipw=aipw(t,y4,X,d.patient_id.values),bb_aipw=aipw(t,yb,X,d.patient_id.values),
          proto4_interv=np.mean(logit(iv[f"proto4_do1_{c}"].values)-logit(iv[f"proto4_do0_{c}"].values))/logit(te.score_proto4.values).std()))
R=pd.DataFrame(R); M=R.groupby(["lesion","concept"],sort=False)[["proto4_aipw","bb_aipw","proto4_interv"]].mean().reset_index()
ref=pd.read_csv(f"{RESULTS}/m2v2_3seed_aipw_audit.csv")[["lesion","concept","bb_aipw","path_aipw","cbm_interv","cbm_aipw","proto_interv","proto_aipw","poor_overlap"]]
M=M.merge(ref,on=["lesion","concept"],suffixes=("","_v2file")); print("bb_aipw reproduces:",np.abs(M.bb_aipw-M.bb_aipw_v2file).max())
print(M.round(3).to_string()); M.round(4).to_csv(f"{RESULTS}/m2v4_aipw_faithfulness.csv",index=False)
sp=lambda a,b:round(float(spearmanr(a,b).correlation),3)
print("H2 proto4 vs path",sp(M.proto4_aipw,M.path_aipw),"| vs bb",sp(M.proto4_aipw,M.bb_aipw))
for les in LES:
    q=M[M.lesion==les]; print("faith",les,"proto4",sp(q.proto4_interv,q.proto4_aipw),"v2 proto",sp(q.proto_interv,q.proto_aipw),"cbm",sp(q.cbm_interv,q.cbm_aipw),"seeds",[sp(r.proto4_interv,r.proto4_aipw) for _,r in R[R.lesion==les].groupby("seed")])
# ---- BrEaST ----
U2=f"{OUTPUTS}/breast/";U4=f"{OUTPUTS}/breast_guided_early/"
P={}
for s in SEEDS:
    a=pd.read_csv(f"{U2}preds_us_oof_s{s}.csv");b=pd.read_csv(f"{U4}preds4_us_oof_s{s}.csv").rename(columns={"fold":"fold4"}).drop(columns="seed")
    P[s]=a.merge(b,on="lesion_id",validate="1:1").sort_values("lesion_id").reset_index(drop=True); assert len(P[s])==252 and (P[s].fold==P[s].fold4).all()
yu=P[0].malignant.values; Mu=["bb","cbm","proto4","proto","frozen"]; E={m:np.mean([zf(P[s]["score_"+m],P[s].fold) for s in SEEDS],0) for m in Mu}
rg=np.random.default_rng(0); BI=[rg.integers(0,252,252) for _ in range(2000)]; bs={m:np.array([roc_auc_score(yu[i],E[m][i]) for i in BI]) for m in Mu}; us=[]
for m in Mu:
    dl=bs[m]-bs["bb"]; fm=[np.mean([roc_auc_score(yu[P[s].fold==f],P[s]["score_"+m][P[s].fold==f]) for f in range(5)]) for s in SEEDS]
    us.append(dict(model=m,ens=roc_auc_score(yu,E[m]),lo=np.percentile(bs[m],2.5),hi=np.percentile(bs[m],97.5),d=roc_auc_score(yu,E[m])-roc_auc_score(yu,E["bb"]),dlo=np.percentile(dl,2.5),dhi=np.percentile(dl,97.5),pooled=np.mean([roc_auc_score(yu,P[s]["score_"+m]) for s in SEEDS]),foldmean=np.mean(fm)))
us=pd.DataFrame(us); print(us.round(3).to_string()); us.round(4).to_csv(f"{RESULTS}/m2v4_us_performance.csv",index=False)
CU=[c[10:] for c in P[0] if c.startswith("pc_proto4_")]
cu=pd.DataFrame([dict(concept=c,**{m:roc_auc_score(P[0][c],np.mean([P[s][f"pc_{m}_{c}"] for s in SEEDS],0)) for m in ["cbm","proto4","proto"]}) for c in CU]); print(cu.round(3).to_string()); print(cu.mean(numeric_only=True).round(3).to_dict())
L4=json.load(open(U4+"train_log4_us.json"))["runs"]; L2=[r for r in json.load(open(U2+"train_log_us.json"))["runs"] if r["kind"]=="proto"]
c4=np.array([r["curve"] for r in L4],float); print("v4 mean inner-val curve",c4.mean(0).round(3).tolist())
if all("curve" in r for r in L2): c2=np.array([r["curve"] for r in L2],float); print("v2 mean curve",c2.mean(0).round(3).tolist()); print("v2 best ep",[r["best_epoch"] for r in L2])
print("inner best before first push (ep<=5) mean",c4[:,:5].max(1).mean().round(3),"min over ep6-15",c4[:,6:15].min(1).mean().round(3))
cb={l:np.array([r["curve"] for s in SEEDS for r in json.load(open(f"{S4}train_log4_s{s}.json"))["runs"] if r["lesion"]==l],float).mean(0).round(3).tolist() for l in LES}; print("CBIS curves",cb)

def boot(y,p,g,fs,B=1000):
    r=np.random.default_rng(1); pats=np.unique(g); ix={q:np.where(g==q)[0] for q in pats}; o=[]
    for _ in range(B):
        ii=np.concatenate([ix[q] for q in r.choice(pats,len(pats))]); o.append([f(y[ii],p[ii]) for f in fs])
    return np.percentile(o,[2.5,97.5],axis=0)
rw=[]
for les in LES:
    E=ens(les); y=E.malignant.values
    for m in ["proto4","proto"]:
        p=E["score_"+m].values; t=[]
        for s in SEEDS:
            o=D[les,"train_oof",s]; f,tp,tt=roc_curve(o.malignant,o["score_"+m]); t.append(tt[np.argmax(tp-f)])
        th=np.median(t); q=boot(y,p,E.patient_id.values,[lambda a,b:balanced_accuracy_score(a,b>=th),ece])
        rw.append(dict(ds=les,model=m,ba=balanced_accuracy_score(y,p>=th),ba_lo=q[0,0],ba_hi=q[1,0],ece=ece(y,p),ece_lo=q[0,1],ece_hi=q[1,1],mean_p=p.mean()))
for m in ["proto4","proto"]:
    es,ba=[],[]
    for s in SEEDS:
        d=P[s]; p=d["score_"+m].values; pr_=np.zeros(252,bool)
        for f in range(5):
            o=d.fold!=f; a,b,t=roc_curve(yu[o],p[o]); pr_[~o]=p[~o]>=t[np.argmax(b-a)]
        es.append(ece(yu,p)); ba.append(balanced_accuracy_score(yu,pr_))
    rw.append(dict(ds="US",model=m,ba=np.mean(ba),ba_lo=min(ba),ba_hi=max(ba),ece=np.mean(es),ece_lo=min(es),ece_hi=max(es),mean_p=np.mean([P[s]["score_"+m].mean() for s in SEEDS])))
rw=pd.DataFrame(rw); print(rw.round(3).to_string()); rw.round(4).to_csv(f"{RESULTS}/m2v4_calibration_balacc.csv",index=False)
print(us[us.model=="proto4"].round(4).to_string())
for m in ["proto4"]:
    print(perf[perf.model==m].round(4).to_string())
q=M.dropna(); print("H2 bb",sp(M.bb_aipw,M.path_aipw)); print("d_max folds: mean push d",Q.dmax.max(), "folds", len(Q))
