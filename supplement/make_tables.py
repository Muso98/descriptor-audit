"""Build supplementary tables S1 to S7 from results/ (run the analysis scripts first)."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "analysis"))
from paths import OUTPUTS, RESULTS
import pandas as pd, numpy as np, json, os
from scipy.stats import spearmanr
R=f"{RESULTS}/"; rd=lambda f: pd.read_csv(R+f)
pd.set_option("display.width",250,"display.max_columns",40,"display.max_rows",80)
a=rd("m2v4_concept_auc.csv"); print(a.round(3).to_string()); print(a.groupby("lesion")[["cbm","proto4","proto"]].mean().round(3))
u=rd("m2v4_us_latepush_concept_auc.csv"); print(u.round(3).to_string()); print(u.mean(numeric_only=True).round(3).to_dict())
b=rd("m2bc_concept_auc.csv"); print(b.round(3).to_string(), b.cbm_auc.mean().round(3))
print(rd("m2_overlap_sensitivity_summary.csv").round(3).to_string())
print(rd("m2v2_3seed_performance.csv").round(3).to_string()); print(rd("m2v4_performance.csv")[["lesion","model","auc","lo","hi","s0","s1","s2"]].round(3).to_string())
print(rd("m2bc_performance.csv").round(3).to_string())
P=rd("m2bc_aipw_primary.csv").set_index("concept"); T={k:rd(f"m2bc_aipw_{k}.csv").set_index("concept") for k in ("no_TFUSL","no_marks","nosize")}
for k,d in {"primary":P,**T}.items(): print(k,"H2",round(spearmanr(d.bb,d.path)[0],3),"raw",round(spearmanr(d.bb_raw,d.path)[0],3),"cbm interv vs aipw",round(spearmanr(d.interv,d.cbm)[0],3))
print(rd("m2bc_overlap_sensitivity.csv").round(3).to_string())
m=rd("m2v2_3seed_aipw_audit.csv"); print(m[["lesion","concept","cbm_aipw","cbm_lo","cbm_hi","cbm_interv","proto_aipw","proto_interv","path_aipw"]].round(3).to_string())
print(m.groupby("lesion")[["cbm_aipw","cbm_interv"]].apply(lambda d: spearmanr(d.cbm_aipw,d.cbm_interv)[0]))
print(json.load(open(R+"m2bc_h2_summary.json")))

f3=lambda x:f"{x:.3f}"; sg=lambda x:("−" if round(x,2)<0 else "+")+f"{abs(x):.2f}"
ci=lambda m,l,h:f"{sg(m)} ({sg(l)}, {sg(h)})"
NM=dict(shape_irregular="Irregular shape",shape_round_oval="Round/oval shape",shape_lobulated="Lobulated shape",shape_arch_distortion="Architectural distortion",margin_spiculated="Spiculated margin",margin_ill_defined="Ill-defined margin",margin_circumscribed="Circumscribed margin",margin_microlobulated="Microlobulated margin",margin_obscured="Obscured margin",calc_pleomorphic="Pleomorphic",calc_fine_linear_branching="Fine linear branching",calc_amorphous="Amorphous",calc_punctate="Punctate",calc_typically_benign="Typically benign",dist_clustered="Clustered",dist_linear_segmental="Linear/segmental",dist_regional_diffuse="Regional/diffuse",
margin_not_circumscribed="Not circumscribed margin",margin_angular="Angular margin",margin_indistinct="Indistinct margin",echo_hypoechoic="Hypoechoic",posterior_shadowing="Posterior shadowing",posterior_enhancement="Posterior enhancement",halo_present="Halo",calc_present="Calcification",
edge_not_regular="Edge not regular",edge_irregular="Edge irregular",boundary_not_clear="Boundary not clear",boundary_somewhat_unclear_or_worse="Boundary somewhat unclear or worse",boundary_unclear="Boundary unclear",calc_definite="Calcification, definite",calc_micro="Calcification, micro",echo_anechoic="Anechoic",echo_complex_cystic_solid="Complex cystic-solid",echo_heterogeneous="Heterogeneous")
def tb(h,rows): return "| "+" | ".join(h)+" |\n|"+"---|"*len(h)+"\n"+"\n".join("| "+" | ".join(map(str,r))+" |" for r in rows)+"\n"
o=[]
r=[]
for l,L in (("mass","Mass"),("calc","Calcification")):
    d=a[a.lesion==l]; r+=[(L,NM[x.concept],x.n_pos,f3(x.cbm),f3(x.proto),f3(x.proto4)) for x in d.itertuples()]+[(L,"Macro mean","",f3(d.cbm.mean()),f3(d.proto.mean()),f3(d.proto4.mean()))]
o.append("S1\n"+tb(["Lesion","Descriptor","Lesions with it","CBM","Proto-CBM, initial","Proto-CBM, guided"],r))
o.append("S2\n"+tb(["Descriptor","Lesions with it","CBM","Proto-CBM, initial","Guided, early push","Guided, late push"],[(NM[x.concept],x.n_pos,f3(x.cbm),f3(x.proto),f3(x.early),f3(x.late)) for x in u.itertuples()]+[("Macro mean","",f3(u.cbm.mean()),f3(u.proto.mean()),f3(u.early.mean()),f3(u.late.mean()))]))
o.append("S3\n"+tb(["Descriptor","Lesions with it","CBM"],[(NM[x.concept],x.n_pos,f3(x.cbm_auc)) for x in b.itertuples()]+[("Macro mean","",f3(b.cbm_auc.mean()))]))
v=rd("m2v4_performance.csv"); MN=dict(bb="Black-box",cbm="CBM",proto="Proto-CBM, initial",proto4="Proto-CBM, guided",frozen="Frozen + LR")
r=[({"mass":"Mass","calc":"Calcification"}[x.lesion],MN.get(x.model,x.model),f3(x.s0),f3(x.s1),f3(x.s2),f3(x.auc)) for x in v.itertuples()]
o.append("S4\n"+tb(["Lesion","Model","Seed 0","Seed 1","Seed 2","Ensemble"],r))
s=rd("m2_overlap_sensitivity_summary.csv"); g=lambda D,c,vv: s[(s.data==D)&(s.concepts==c)&(s.variant==vv)].iloc[0]
r=[]
for vv,n in (("main_clip05","Clip at 0.05 (main)"),("clip01","Clip at 0.01"),("trim05","Trim to [0.05, 0.95]"),("trim10","Trim to [0.10, 0.90]"),("ato","Overlap (ATO) weights")):
    q=g("CBIS","all",vv); w=g("CBIS","good",vv); z=g("BrEaST","all",vv); r.append((n,sg(q.rho_H2),f"{q.mean_kept:.0%}",sg(w.rho_H2),sg(z.rho_H2),f"{z.mean_kept:.0%}"))
o.append("S5\n"+tb(["Handling of poor overlap","CBIS-DDSM, 17 concepts","Units kept","CBIS-DDSM, 6 good-overlap concepts","BrEaST, 11 concepts","Units kept"],r))
o.append("S6\n"+tb(["Lesion","Descriptor","CBM reliance, AIPW (SD, 95% CI)","CBM intervention (SD)","Diagnostic weight"],[({"mass":"Mass","calc":"Calcification"}[x.lesion],NM[x.concept],ci(x.cbm_aipw,x.cbm_lo,x.cbm_hi),sg(x.cbm_interv),sg(x.path_aipw)) for x in m.itertuples()]))
V=rd("m2bc_overlap_sensitivity.csv").set_index("concept")
r=[(NM[c],)+tuple(f"{sg(d.bb[c])} / {sg(d.path[c])}" for d in (P,T["no_TFUSL"],T["no_marks"],T["nosize"]))+(f"{sg(V.bb_ato[c])} / {sg(V.path_ato[c])}",f"{sg(V.bb_trim[c])} / {sg(V.path_trim[c])}") for c in P.index]
rh=lambda x,y:sg(spearmanr(x,y)[0]); r.append(("Spearman ρ",)+tuple(rh(d.bb,d.path) for d in (P,T["no_TFUSL"],T["no_marks"],T["nosize"]))+(rh(V.bb_ato,V.path_ato),rh(V.bb_trim,V.path_trim)))
o.append("S7\n"+tb(["Descriptor","Primary","Without TFUSL","Without marked images","Without size","ATO weights","Trim to [0.10, 0.90]"],r))
t="\n".join(o); open(pathlib.Path(__file__).with_name("supplementary_tables.md"),"w",encoding="utf-8").write(t); print(t)
