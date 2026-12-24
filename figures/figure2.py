"""Figure 2: descriptor reliance against diagnostic weight in three datasets, and single-prototype AUROC.

Input: results/ (scripts 01, 02, 04, 06) and model_outputs/cbis_guided/train_log4_s*.json.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "analysis"))
from paths import OUTPUTS, RESULTS
from style import apply_style, panel_letter
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import json, glob, numpy as np, pandas as pd
from scipy.stats import spearmanr
mg=pd.read_csv(f"{RESULTS}/m2v2_3seed_aipw_audit.csv"); us=pd.read_csv(f"{RESULTS}/m2us_aipw_audit.csv")
q=pd.read_csv(f"{RESULTS}/m2v4_prototype_auc.csv")
print("rho",spearmanr(mg.bb_aipw,mg.path_aipw)[0],spearmanr(us.bb_aipw,us.path_aipw)[0],len(mg),len(us))
print("poor overlap >=.2:",(mg.poor_overlap>=.2).sum(),(us.poor_overlap>=.2).sum(), mg.groupby('good').poor_overlap.agg(['min','max']).to_string(), us.groupby('good').poor_overlap.agg(['min','max']).to_string())
def recs(o):
    if isinstance(o,dict):
        if "proto_auc" in o: yield o
        for v in o.values(): yield from recs(v)
    elif isinstance(o,list):
        for v in o: yield from recs(v)
rows=[]
for s in (0,1,2):
    seen=set()
    for r in recs(json.load(open(f"{OUTPUTS}/cbis_guided/train_log4_s{s}.json"))):
        if r["seed"]!=s or (r["lesion"],r["fold"]) in seen: continue
        seen.add((r["lesion"],r["fold"]))
        C=q[q.lesion==r["lesion"]].concept.tolist(); assert len(C)==len(r["proto_auc"])
        for c,a in zip(C,r["proto_auc"]):
            for p,v in enumerate(a): rows.append((r["lesion"],c,s,r["fold"],p,v))
pa=pd.DataFrame(rows,columns="lesion concept seed fold proto auc".split())
m=pa.groupby(["lesion","concept"]).auc.agg(["size","mean","median"]).reset_index().merge(q,on=["lesion","concept"])
print(m[["lesion","concept","size","median_x"]].to_string()); print("max diff to saved table",(m.mean_x-m.mean_y).abs().max())
print((pa.auc<.55).groupby(pa.lesion).mean(), pa.auc.min(), pa.auc.max())

N={"shape_irregular":"Irregular shape","shape_round_oval":"Round or oval shape","shape_lobulated":"Lobulated shape","shape_arch_distortion":"Architectural distortion","margin_spiculated":"Spiculated margin","margin_ill_defined":"Ill-defined margin","margin_circumscribed":"Circumscribed margin","margin_microlobulated":"Microlobulated margin","margin_obscured":"Obscured margin","calc_pleomorphic":"Pleomorphic","calc_fine_linear_branching":"Fine linear branching","calc_amorphous":"Amorphous","calc_punctate":"Punctate","calc_typically_benign":"Typically benign","dist_clustered":"Clustered","dist_linear_segmental":"Linear or segmental","dist_regional_diffuse":"Regional or diffuse",
"margin_not_circumscribed":"Not circumscribed","margin_angular":"Angular margin","posterior_shadowing":"Posterior shadowing","calc_present":"Calcifications","echo_hypoechoic":"Hypoechoic"}
COL={"mass":"#0072B2","calc":"#D55E00","us":"#5B4B9A"}; MK={"mass":"o","calc":"s","us":"D"}

def scat(ax,d,key):
    ax.axhline(0,color="#BBBBBB",lw=.7,zorder=0); ax.axvline(0,color="#BBBBBB",lw=.7,zorder=0)
    for _,r in d.iterrows():
        k=r[key] if key in d else "us"; c=COL[k]
        ax.plot([r.path_lo,r.path_hi],[r.bb_aipw]*2,color=c,lw=.7,alpha=.35,zorder=1); ax.plot([r.path_aipw]*2,[r.bb_lo,r.bb_hi],color=c,lw=.7,alpha=.35,zorder=1)
        ax.plot(r.path_aipw,r.bb_aipw,MK[k],ms=5,mfc=c if r.good else "white",mec=c,mew=1.1,zorder=3)
def lab(ax,d,L):
    for c,(x,y,ha) in L.items():
        r=d[d.concept==c].iloc[0]
        ax.annotate(N[c],(r.path_aipw,r.bb_aipw),(x,y),ha=ha,va="center",fontsize=8,zorder=5,arrowprops=dict(arrowstyle="-",lw=.6,color="#555555",shrinkA=1,shrinkB=3),bbox=dict(fc="white",ec="none",pad=.6,alpha=.85))

bc=pd.read_csv(f"{RESULTS}/m2bc_aipw_primary.csv").rename(columns={"bb":"bb_aipw","path":"path_aipw","poor":"poor_overlap"}); bc["good"]=bc.poor_overlap<=.10
print("rho",round(spearmanr(bc.bb_aipw,bc.path_aipw)[0],3),"good",bc[bc.good].concept.tolist())
N.update({"boundary_unclear":"Unclear boundary","edge_irregular":"Irregular edge","echo_anechoic":"Anechoic","calc_definite":"Definite calcification","echo_complex_cystic_solid":"Complex cystic-solid"})
apply_style()
fig=plt.figure(figsize=(7.1,7.6)); top=fig.add_gridspec(1,3,wspace=.07,left=.105,right=.985,top=.935,bottom=.60); bot=fig.add_gridspec(1,2,wspace=.62,left=.205,right=.985,top=.455,bottom=.065)
axA=fig.add_subplot(top[0,0]); axB=fig.add_subplot(top[0,1],sharey=axA,sharex=axA); axD=fig.add_subplot(top[0,2],sharey=axA,sharex=axA)
scat(axA,mg,"lesion"); scat(axB,us,"none"); scat(axD,bc,"none")
lab(axA,mg,{"margin_spiculated":(.26,1.38,"center"),"shape_arch_distortion":(-.05,1.13,"center"),"margin_circumscribed":(-.08,-1.12,"center"),"calc_typically_benign":(-.20,.30,"center")})
lab(axB,us,{"margin_spiculated":(.32,1.32,"center"),"posterior_shadowing":(-.10,1.12,"center"),"margin_not_circumscribed":(.30,-.36,"center"),"calc_present":(.32,-.95,"center")})
lab(axD,bc,{"boundary_unclear":(.26,1.25,"center"),"edge_irregular":(-.17,.95,"center"),"echo_anechoic":(-.22,-.75,"center"),"calc_definite":(.22,-.30,"center")})
axA.set_xlim(-.47,.66); axA.set_ylim(-1.45,1.5); axA.set_xticks([-.4,-.2,0,.2,.4,.6])
for a,t,r in ((axA,"Mammography, CBIS-DDSM\n(17 descriptors)","0.88"),(axB,"Ultrasound, BrEaST\n(252 lesions, 11 descriptors)","0.24"),(axD,"Ultrasound, BUS-CoT\n(3,815 lesions, 11 descriptors)","0.89")):
    a.set_title(t,fontsize=8); a.text(.97,.04,f"Spearman ρ = {r}",transform=a.transAxes,ha="right",fontsize=8)
axA.set_ylabel("Black-box reliance\n(change in output, SD)"); axB.set_xlabel("Diagnostic weight (change in probability of malignancy)")
for a in (axB,axD): a.tick_params(labelleft=False)
panel_letter(axA,"a"); panel_letter(axB,"b",dx=-.06); panel_letter(axD,"c",dx=-.06)
C=[]
for j,(l,t) in enumerate((("mass","Masses"),("calc","Calcifications"))):
    ax=fig.add_subplot(bot[0,j]); C.append(ax); s=pa[pa.lesion==l]; o=s.groupby("concept").auc.median().sort_values().index
    for i,c in enumerate(o):
        v=np.sort(s[s.concept==c].auc.values); off=(np.arange(len(v))*0.618%1-.5)*.5
        ax.plot(v,i+off,MK[l],ms=2.4,mfc=COL[l],mec="none",alpha=.45,zorder=2); ax.plot([np.median(v)]*2,[i-.36,i+.36],color="black",lw=1.8,zorder=4)
    ax.axvline(.5,color="#777777",lw=.8,ls=(0,(4,3)),zorder=0); ax.set_yticks(range(len(o)),[N[c] for c in o]); ax.tick_params(axis="y",length=0)
    ax.set_ylim(-.6,len(o)-.4); ax.set_xlim(.1,1); ax.set_xticks([.2,.4,.6,.8,1.0]); ax.set_title(t); ax.set_xlabel("AUROC of a single prototype\n(dashed line: chance)")
panel_letter(C[0],"d",dx=-.62)
h=[Line2D([],[],marker="o",ls="",color=COL["mass"],ms=5,label="Mass"),Line2D([],[],marker="s",ls="",color=COL["calc"],ms=5,label="Calcification"),Line2D([],[],marker="D",ls="",color=COL["us"],ms=5,label="Ultrasound"),Line2D([],[],marker="o",ls="",mfc="white",mec="#444444",ms=5,label="Open: poor overlap (> 10%)")]
fig.legend(handles=h,loc="center",bbox_to_anchor=(.54,.513),ncols=4,columnspacing=1.4,handletextpad=.3)
# Shows: Descriptor audit: scatter of black-box reliance against diagnostic weight for mammography and two ultrasound sets, plus single-prototype AUROC by descriptor. Spearman rho is 0.88 in CBIS-DDSM, 0.24 in BrEaST and 0.89 in BUS-CoT.
# Methods:
# 1. Took saved doubly robust (AIPW) estimates of each descriptor's effect on the black-box output and its adjusted association with malignancy, averaged over three seeds.
# 2. Plotted one against the other with 95% intervals; open markers have poor overlap in more than a tenth of cases.
# 3. Took the held-out AUROC of every single prototype of the guided mammography models, all seeds and folds, with none left out.
# 4. Drew each prototype as a dot, ordered descriptors by their median (black bar); the dashed line is chance.
fig.savefig(pathlib.Path(__file__).with_name("figure2.png")); plt.close(fig)
