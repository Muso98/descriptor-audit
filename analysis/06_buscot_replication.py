"""BUS-CoT replication: performance, AIPW audit, H2 with bootstrap interval, all sensitivity analyses.

Input: model_outputs/buscot/. Output: results/m2bc_*. The plan is in buscot_analysis_plan.md."""
from paths import OUTPUTS, RESULTS
import numpy as np, pandas as pd, json, os, shutil, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr, rankdata
S=f"{OUTPUTS}/buscot/"
SEEDS=[0,1,2]
P={s:pd.read_csv(f"{S}preds_bc_oof_s{s}.csv",dtype={"lesion_id":str}).sort_values("lesion_id").reset_index(drop=True) for s in SEEDS}
IV={s:pd.read_csv(f"{S}interv_bc_oof_s{s}.csv",dtype={"lesion_id":str}).sort_values("lesion_id").reset_index(drop=True) for s in SEEDS}
for s in SEEDS: assert (P[s].lesion_id==P[0].lesion_id).all() and (IV[s].lesion_id==P[0].lesion_id).all() and (P[s].group==P[0].group).all() and P[s].groupby("group").fold.nunique().max()==1
GRP={"edge":["edge_not_regular","edge_irregular"],"boundary":["boundary_not_clear","boundary_somewhat_unclear_or_worse","boundary_unclear"],"calc":["calc_definite","calc_micro"],"echo":["echo_hypoechoic","echo_anechoic","echo_complex_cystic_solid","echo_heterogeneous"]}
CON=sum(GRP.values(),[]); y=P[0].malignant.values
print(len(y),y.sum(),P[0].group.nunique(),"dup groups",P[0].patient_id.nunique()-P[0].group.nunique())
logit=lambda p:np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
def zf(d,c):
    s=logit(d[c].values); z=np.empty_like(s)
    for f in np.unique(d.fold): m=d.fold.values==f; z[m]=(s[m]-s[m].mean())/s[m].std()
    return z
ENS={m:np.mean([zf(P[s],"score_"+m) for s in SEEDS],0) for m in ["bb","cbm","frozen"]}
def auc(yy,s): r=rankdata(s); n1=yy.sum(); return (r[yy==1].sum()-n1*(n1+1)/2)/(n1*(len(yy)-n1))
gcode,gu=pd.factorize(P[0].group); members=[np.where(gcode==i)[0] for i in range(len(gu))]
def perf(mask,B=2000,seed=0):
    rng=np.random.default_rng(seed); gs=[m[mask[m]] for m in members]; gs=[g for g in gs if len(g)]
    bs=[]
    for _ in range(B):
        ii=np.concatenate([gs[i] for i in rng.integers(0,len(gs),len(gs))]); bs.append([auc(y[ii],ENS[m][ii]) for m in ENS])
    bs=np.array(bs); R=[]
    for k,m in enumerate(ENS):
        d=bs[:,k]-bs[:,0]; R.append(dict(model=m,n=int(mask.sum()),auc=auc(y[mask],ENS[m][mask]),lo=np.quantile(bs[:,k],.025),hi=np.quantile(bs[:,k],.975),delta=auc(y[mask],ENS[m][mask])-auc(y[mask],ENS["bb"][mask]),d_lo=np.quantile(d,.025),d_hi=np.quantile(d,.975)))
    return pd.DataFrame(R)
allm=np.ones(len(y),bool); noT=(P[0].source!="TFUSL").values; clean=((P[0].marker==0)&(P[0].annot==0)).values
SUB={"primary":allm,"no_TFUSL":noT,"no_marks":clean}
PF=pd.concat([perf(m,2000 if k=="primary" else 500).assign(set=k) for k,m in SUB.items()]); print(PF.round(3).to_string())
print("by source",{k:(int(m.sum()),round(auc(y[m],ENS["bb"][m]),3),round(auc(y[m],ENS["cbm"][m]),3)) for k in P[0].source.unique() for m in [(P[0].source==k).values]})
CA=pd.DataFrame([dict(concept=c,n_pos=int(P[0][c].sum()),cbm_auc=roc_auc_score(P[0][c],np.mean([P[s]["pc_cbm_"+c] for s in SEEDS],0))) for c in CON]); print(CA.round(3).to_string(),"macro",CA.cbm_auc.mean().round(3))
def aipw(t,yv,X,g,binary,K=5):
    n=len(t); e=np.zeros(n); m1=np.zeros(n); m0=np.zeros(n)
    for tr,te in GroupKFold(K).split(X,t,g):
        e[te]=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(X[tr],t[tr]).predict_proba(X[te])[:,1]
        if binary:
            om=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(np.column_stack([X[tr],t[tr]]),yv[tr])
            m1[te]=om.predict_proba(np.column_stack([X[te],np.ones(len(te))]))[:,1]; m0[te]=om.predict_proba(np.column_stack([X[te],np.zeros(len(te))]))[:,1]
        else:
            for arm,mm in [(1,m1),(0,m0)]:
                q=tr[t[tr]==arm]; mm[te]=make_pipeline(StandardScaler(),Ridge(alpha=1.0)).fit(X[q],yv[q]).predict(X[te])
    ec=np.clip(e,.05,.95); return m1-m0+t*(yv-m1)/ec-(1-t)*(yv-m0)/(1-ec), np.mean((e<.02)|(e>.98))
def audit(mask,size=True):
    PH={o:[] for o in ["bb","cbm","path"]}; poor=[]; iv=[]; raw=[]
    for s in SEEDS:
        d=P[s][mask].reset_index(drop=True); I=IV[s][mask].reset_index(drop=True); fd=pd.get_dummies(d.fold,drop_first=True).values.astype(float); sd_=pd.get_dummies(d.source,drop_first=True).values.astype(float)
        out={"bb":zf(d,"score_bb"),"cbm":zf(d,"score_cbm"),"path":d.malignant.values.astype(float)}; ph={o:[] for o in out}; pr=[]; ii=[]; rw=[]
        sdl=np.mean([logit(d.score_cbm.values[d.fold==f]).std() for f in range(5)])
        for g,cs in GRP.items():
            oth=[c for gg,cc in GRP.items() if gg!=g for c in cc]
            X=np.column_stack([d[oth].values,sd_,d.marker,d.annot,np.log(d.img_w),np.log(d.img_h),fd]+([d.lesion_area_log,d.aspect] if size else [])).astype(float); X=X[:,X.std(0)>0]
            for c in cs:
                t=d[c].values.astype(int)
                for o in out:
                    f_,p_=aipw(t,out[o],X,d.group.values,o=="path"); ph[o].append(f_)
                pr.append(p_); rw.append([out["bb"][t==1].mean()-out["bb"][t==0].mean(),out["path"][t==1].mean()-out["path"][t==0].mean()])
                ii.append(np.mean(logit(I["cbm_do1_"+c].values)-logit(I["cbm_do0_"+c].values))/sdl)
        for o in out: PH[o].append(np.array(ph[o]))
        poor.append(pr); iv.append(ii); raw.append(rw)
    return dict(ph={o:np.array(v) for o,v in PH.items()},poor=np.array(poor).max(0),iv=np.array(iv),raw=np.mean(raw,0),g=pd.factorize(P[0].group[mask])[0])
sp=lambda a,b:float(spearmanr(a,b).correlation)
def summ(A,B=2000):
    m={o:v.mean(0) for o,v in A["ph"].items()}; est={o:v.mean(1) for o,v in m.items()}; G=A["g"].max()+1; n=len(A["g"])
    cs={o:np.array([np.bincount(A["g"],r,G) for r in v]) for o,v in m.items()}; cn=np.bincount(A["g"],minlength=G); rng=np.random.default_rng(1); bt={o:[] for o in m}; r2=[];r3=[]
    for _ in range(B):
        w=np.bincount(rng.integers(0,G,G),minlength=G); b={o:cs[o]@w/(cn@w) for o in m}; [bt[o].append(b[o]) for o in m]; r2.append(sp(b["bb"],b["path"])); r3.append(sp(b["cbm"],b["path"]))
    T=pd.DataFrame(dict(concept=CON,poor=A["poor"],bb_raw=A["raw"][:,0],path_raw=A["raw"][:,1]))
    for o in m: T[o]=est[o]; T[o+"_lo"],T[o+"_hi"]=np.quantile(bt[o],[.025,.975],axis=0)
    T["interv"]=A["iv"].mean(0)
    H=dict(H2=sp(est["bb"],est["path"]),lo=np.quantile(r2,.025),hi=np.quantile(r2,.975),H2_cbm=sp(est["cbm"],est["path"]),cbm_lo=np.quantile(r3,.025),raw=sp(T.bb_raw,T.path),faith=sp(T.interv,T.cbm),per_seed=[sp(A["ph"]["bb"][k].mean(1),A["ph"]["path"][k].mean(1)) for k in range(3)])
    DRAWS.append(r2); return T,H
RES={}; DRAWS=[]
for k,m in SUB.items():
    RES[k]=summ(audit(m)); print("\n==",k,{a:np.round(b,3) for a,b in RES[k][1].items()}); print(RES[k][0].round(3).to_string())
pd.DataFrame(dict(zip(SUB,DRAWS))).round(4).to_csv(f"{RESULTS}/m2bc_h2_bootstrap.csv",index=False)  # draws for Figure S3
RES["nosize"]=summ(audit(allm,False)); print("\n== nosize",{a:np.round(b,3) for a,b in RES["nosize"][1].items()}); print(RES["nosize"][0][["concept","bb","path"]].round(3).to_string())
print("corr size: bb",np.corrcoef(P[0].lesion_area_log,ENS["bb"])[0,1].round(3),"cbm",np.corrcoef(P[0].lesion_area_log,ENS["cbm"])[0,1].round(3),"malignancy",np.corrcoef(P[0].lesion_area_log,y)[0,1].round(3))

print(PF.round(3).to_string()); print("by source",{k:(int(m.sum()),round(auc(y[m],ENS["bb"][m]),3),round(auc(y[m],ENS["cbm"][m]),3)) for k in P[0].source.unique() for m in [(P[0].source==k).values]}); print(CA.round(3).to_string())
for k in ["no_TFUSL","no_marks","nosize"]: print("\n==",k,{a:np.round(b,3) for a,b in RES[k][1].items()}); print(RES[k][0][["concept","poor","bb","bb_lo","bb_hi","path","path_lo","path_hi"]].round(3).to_string())
print("corr size: bb",np.corrcoef(P[0].lesion_area_log,ENS["bb"])[0,1].round(3),"cbm",np.corrcoef(P[0].lesion_area_log,ENS["cbm"])[0,1].round(3),"malignancy",np.corrcoef(P[0].lesion_area_log,y)[0,1].round(3))
# overlap-weighted (ATO) and trimmed (0.1-0.9) estimates, seed-averaged
rows=[]
for s in SEEDS:
    d=P[s]; o_={"bb":zf(d,"score_bb"),"path":y.astype(float)}; base=np.column_stack([pd.get_dummies(d.source,drop_first=True),d.marker,d.annot,np.log(d.img_w),np.log(d.img_h),pd.get_dummies(d.fold,drop_first=True),d.lesion_area_log,d.aspect]).astype(float)
    for g,cs in GRP.items():
        X=np.column_stack([d[[c for gg,cc in GRP.items() if gg!=g for c in cc]].values,base]).astype(float)
        for c in cs:
            t=d[c].values; e=np.zeros(len(t))
            for tr,te in GroupKFold(5).split(X,t,d.group): e[te]=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(X[tr],t[tr]).predict_proba(X[te])[:,1]
            w=np.where(t==1,1-e,e); k=(e>.1)&(e<.9); r=dict(concept=c,seed=s,keep=k.mean(),n1=int((k&(t==1)).sum()),n0=int((k&(t==0)).sum()))
            Z=np.column_stack([t,X]); Z=np.column_stack([np.ones(len(t)),Z])
            for o,v in o_.items():
                f=lambda W:np.linalg.lstsq(Z*np.sqrt(W)[:,None],v*np.sqrt(W),rcond=None)[0][1]
                r[o+"_ato"]=f(w); ww=np.where(k,np.where(t==1,1/np.clip(e,.1,1),1/np.clip(1-e,.1,1)),0); r[o+"_trim"]=f(ww)
            rows.append(r)
OV=pd.DataFrame(rows).groupby("concept",sort=False).mean().drop(columns="seed").reset_index(); print(OV.round(3).to_string())
print("rho ATO",round(sp(OV.bb_ato,OV.path_ato),3),"trim",round(sp(OV.bb_trim,OV.path_trim),3))
T=RES["primary"][0]; one=["edge_irregular","boundary_unclear","calc_definite","echo_hypoechoic"]; print(T[T.concept.isin(one)].round(3).to_string())
O=f"{RESULTS}/"
PF.round(4).to_csv(O+"m2bc_performance.csv",index=False); CA.round(4).to_csv(O+"m2bc_concept_auc.csv",index=False); OV.round(4).to_csv(O+"m2bc_overlap_sensitivity.csv",index=False)
for k in RES: RES[k][0].round(4).to_csv(O+f"m2bc_aipw_{k}.csv",index=False)
json.dump({k:{a:(np.round(b,4).tolist()) for a,b in v[1].items()} for k,v in RES.items()},open(O+"m2bc_h2_summary.json","w"),indent=1)
