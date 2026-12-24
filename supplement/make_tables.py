"""Build Supplementary Tables S1 to S9 of the paper from results/ (run the analysis scripts first).

Output: supplement/supplementary_tables.md."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "analysis"))
from paths import RESULTS
from decimal import Decimal, ROUND_HALF_UP
import pandas as pd
from scipy.stats import spearmanr
R=f"{RESULTS}/"; rd=lambda f: pd.read_csv(R+f)
a=rd("m2v4_concept_auc.csv"); u=rd("m2v4_us_latepush_concept_auc.csv"); b=rd("m2bc_concept_auc.csv"); m=rd("m2v2_3seed_aipw_audit.csv")
P=rd("m2bc_aipw_primary.csv").set_index("concept"); T={k:rd(f"m2bc_aipw_{k}.csv").set_index("concept") for k in ("no_TFUSL","no_marks","nosize")}

f3=lambda x:f"{x:.3f}"; sg=lambda x:("−" if round(x,2)<0 else "+")+f"{abs(x):.2f}"
ci=lambda m,l,h:f"{sg(m)} ({sg(l)}, {sg(h)})"
NM=dict(shape_irregular="Irregular shape",shape_round_oval="Round/oval shape",shape_lobulated="Lobulated shape",shape_arch_distortion="Architectural distortion",margin_spiculated="Spiculated margin",margin_ill_defined="Ill-defined margin",margin_circumscribed="Circumscribed margin",margin_microlobulated="Microlobulated margin",margin_obscured="Obscured margin",calc_pleomorphic="Pleomorphic",calc_fine_linear_branching="Fine linear branching",calc_amorphous="Amorphous",calc_punctate="Punctate",calc_typically_benign="Typically benign",dist_clustered="Clustered",dist_linear_segmental="Linear/segmental",dist_regional_diffuse="Regional/diffuse",
margin_not_circumscribed="Not circumscribed margin",margin_angular="Angular margin",margin_indistinct="Indistinct margin",echo_hypoechoic="Hypoechoic",posterior_shadowing="Posterior shadowing",posterior_enhancement="Posterior enhancement",halo_present="Halo",calc_present="Calcification",
edge_not_regular="Edge not regular",edge_irregular="Edge irregular",boundary_not_clear="Boundary not clear",boundary_somewhat_unclear_or_worse="Boundary somewhat unclear or worse",boundary_unclear="Boundary unclear",calc_definite="Calcification, definite",calc_micro="Calcification, micro",echo_anechoic="Anechoic",echo_complex_cystic_solid="Complex cystic-solid",echo_heterogeneous="Heterogeneous")
def tb(h,rows): return "| "+" | ".join(h)+" |\n|"+"---|"*len(h)+"\n"+"\n".join("| "+" | ".join(map(str,r))+" |" for r in rows)+"\n"
o={}
r=[]
for l,L in (("mass","Mass"),("calc","Calcification")):
    d=a[a.lesion==l]; r+=[(L,NM[x.concept],x.n_pos,f3(x.cbm),f3(x.proto),f3(x.proto4)) for x in d.itertuples()]+[(L,"Macro mean","",f3(d.cbm.mean()),f3(d.proto.mean()),f3(d.proto4.mean()))]
o[3]=tb(["Lesion","Descriptor","Lesions with it","CBM","Proto-CBM, initial","Proto-CBM, guided"],r)
o[4]=tb(["Descriptor","Lesions with it","CBM","Proto-CBM, initial","Guided, early push","Guided, late push"],[(NM[x.concept],x.n_pos,f3(x.cbm),f3(x.proto),f3(x.early),f3(x.late)) for x in u.itertuples()]+[("Macro mean","",f3(u.cbm.mean()),f3(u.proto.mean()),f3(u.early.mean()),f3(u.late.mean()))])
o[5]=tb(["Descriptor","Lesions with it","CBM"],[(NM[x.concept],x.n_pos,f3(x.cbm_auc)) for x in b.itertuples()]+[("Macro mean","",f3(b.cbm_auc.mean()))])
v=rd("m2v4_performance.csv"); MN=dict(bb="Black-box",cbm="CBM",proto="Proto-CBM, initial",proto4="Proto-CBM, guided",frozen="Frozen baseline")
r=[({"mass":"Mass","calc":"Calcification"}[x.lesion],MN.get(x.model,x.model),f3(x.s0),f3(x.s1),f3(x.s2),f3(x.auc)) for x in v.sort_values(["lesion","model"],key=lambda c:c.map({k:i for i,k in enumerate(["mass","calc",*MN])})).itertuples()]
o[1]=tb(["Lesion","Model","Seed 0","Seed 1","Seed 2","Ensemble"],r)
s=rd("m2_overlap_sensitivity_summary.csv"); g=lambda D,c,vv: s[(s.data==D)&(s.concepts==c)&(s.variant==vv)].iloc[0]
r=[]
for vv,n in (("main_clip05","Clip at 0.05 (main)"),("clip01","Clip at 0.01"),("trim05","Trim to [0.05, 0.95]"),("trim10","Trim to [0.10, 0.90]"),("ato","Overlap (ATO) weights")):
    q=g("CBIS","all",vv); w=g("CBIS","good",vv); z=g("BrEaST","all",vv); r.append((n,sg(q.rho_H2),f"{q.mean_kept:.0%}",sg(w.rho_H2),sg(z.rho_H2),f"{z.mean_kept:.0%}"))
o[6]=tb(["Handling of poor overlap","CBIS-DDSM, 17 concepts","Units kept","CBIS-DDSM, 6 good-overlap concepts","BrEaST, 11 concepts","Units kept"],r)
o[7]=tb(["Lesion","Descriptor","CBM reliance, AIPW (SD, 95% CI)","CBM intervention (SD)","Diagnostic weight"],[({"mass":"Mass","calc":"Calcification"}[x.lesion],NM[x.concept],ci(x.cbm_aipw,x.cbm_lo,x.cbm_hi),sg(x.cbm_interv),sg(x.path_aipw)) for x in m.itertuples()])
V=rd("m2bc_overlap_sensitivity.csv").set_index("concept")
r=[(NM[c],)+tuple(f"{sg(d.bb[c])} / {sg(d.path[c])}" for d in (P,T["no_TFUSL"],T["no_marks"],T["nosize"]))+(f"{sg(V.bb_ato[c])} / {sg(V.path_ato[c])}",f"{sg(V.bb_trim[c])} / {sg(V.path_trim[c])}") for c in P.index]
rh=lambda x,y:sg(spearmanr(x,y)[0]); r.append(("Spearman ρ",)+tuple(rh(d.bb,d.path) for d in (P,T["no_TFUSL"],T["no_marks"],T["nosize"]))+(rh(V.bb_ato,V.path_ato),rh(V.bb_trim,V.path_trim)))
o[9]=tb(["Descriptor","Primary","Without TFUSL","Without marked images","Without size","ATO weights","Trim to [0.10, 0.90]"],r)
# S2: calibration and balanced accuracy
h3=lambda x:str(Decimal(str(x)).quantize(Decimal("0.001"),ROUND_HALF_UP))
r3=lambda x,l,h:f"{h3(x)} ({h3(l)}–{h3(h)})"
c0=rd("m2_calibration_balacc.csv").set_index(["dataset","model"]); c4=rd("m2v4_calibration_balacc.csv").set_index(["ds","model"]); lp=rd("m2v4_us_latepush_performance.csv").set_index("model").loc["late"]
r=[]
for d,k,n in (("CBIS_mass","mass","CBIS-DDSM masses"),("CBIS_calc","calc","CBIS-DDSM calcifications"),("BrEaST_US","US","BrEaST")):
    old=lambda q:(n,MN[q],r3(*c0.loc[(d,q),["bal_acc","ba_lo","ba_hi"]]),r3(*c0.loc[(d,q),["ece","ece_lo","ece_hi"]]))
    v=c4.loc[(k,"proto4")]; r+=[old(q) for q in ("bb","cbm","proto")]
    r.append((n,MN["proto4"]+(" (early push)" if k=="US" else ""),r3(v.ba,v.ba_lo,v.ba_hi),r3(v.ece,v.ece_lo,v.ece_hi)))
    if k=="US": r.append((n,MN["proto4"]+" (late push, post hoc)",r3(lp.ba,lp.ba_min,lp.ba_max),r3(lp.ece,lp.ece_min,lp.ece_max)))
    r.append(old("frozen"))
o[2]=tb(["Dataset","Model","Balanced accuracy","ECE"],r)
# S8: concept audit of the black-box on BrEaST
o[8]=tb(["Descriptor","Raw contrast (SD)","Reliance (SD, 95% CI)","Diagnostic weight (95% CI)","CBM intervention (SD)","Poor overlap"],[(NM[x.concept],sg(x.bb_raw),ci(x.bb_aipw,x.bb_lo,x.bb_hi),ci(x.path_aipw,x.path_lo,x.path_hi),sg(x.cbm_interv),f"{x.poor_overlap:.0%}") for x in rd("m2us_aipw_audit.csv").itertuples()])
TITLE={1:"Malignancy AUROC per training seed on the CBIS-DDSM test split",2:"Balanced accuracy and expected calibration error (ECE)",3:"Concept AUROC in mammography",4:"Concept AUROC on BrEaST",5:"Concept AUROC of the CBM on BUS-CoT",6:"Spearman ρ between reliance and diagnostic weight under five ways of handling poor overlap",7:"Reliance and intervention effects of the CBM in mammography",8:"Concept audit of the black-box on BrEaST",9:"BUS-CoT sensitivity analyses: black-box reliance (SD) / diagnostic weight"}
t="# Supplementary tables\n\nGenerated by `make_tables.py`. Numbering follows the paper.\n\n"+"\n".join(f"## Table S{k}. {TITLE[k]}\n\n{o[k]}" for k in sorted(o))
open(pathlib.Path(__file__).with_name("supplementary_tables.md"),"w",encoding="utf-8").write(t); print("wrote tables",sorted(o))
