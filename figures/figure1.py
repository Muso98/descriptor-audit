"""Figure 1: eight clear descriptor examples, picked by eye from the rule-based selection (see Figures S1 and S2).

Input: model_outputs/examples/ (from training/08_cbis_example_fields.py).
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "analysis"))
from paths import OUTPUTS, RESULTS
from style import apply_style
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from PIL import Image
S=f"{OUTPUTS}/examples/"
sel=pd.read_csv(S+"selection_v2.csv")
apply_style(9,8,8)
G=[[("mass","margin_spiculated","Spiculated margin"),("mass","margin_circumscribed","Circumscribed margin"),("mass","shape_irregular","Irregular shape"),("mass","shape_lobulated","Lobulated shape")],
   [("mass","shape_arch_distortion","Architectural distortion"),("calc","calc_pleomorphic","Pleomorphic calcification"),("calc","calc_fine_linear_branching","Fine linear branching"),("calc","calc_typically_benign","Typically benign calcification")]]
fig,A=plt.subplots(2,4,figsize=(7.0,4.45)); fig.subplots_adjust(left=.004,right=.996,top=.945,bottom=.085,wspace=.035,hspace=.33)
for i in range(2):
    for j,(l,c,t) in enumerate(G[i]):
        r=sel[(sel.lesion==l)&(sel.concept==c)&(sel.role=="highest_with")].iloc[0]; im=Image.open(f"{S}{l}_{r.lesion_id}.png")
        if im.size[0]>720: im=im.resize((720,720),Image.LANCZOS)
        x=np.asarray(im,float); lo,hi=np.percentile(x,(1,99.8)); a=A[i,j]
        a.imshow(x,cmap="gray",vmin=lo,vmax=hi,interpolation="lanczos"); a.set_xticks([]); a.set_yticks([]); [q.set_visible(False) for q in a.spines.values()]
        a.set_title(t,fontsize=8,loc="center",pad=3); a.set_xlabel(f"Descriptor score: {r.prob:.2f}\nPathology: {'malignant' if r.malignant else 'benign'}",fontsize=8,labelpad=2)
# Shows: Eight clear descriptor examples: grid of mammogram fields, one per BI-RADS descriptor, with the CBM's descriptor score and the pathology below each.
# Methods:
# 1. Averaged the CBM's concept probability over three seeds for each CBIS-DDSM test lesion.
# 2. Per descriptor took the highest-scoring lesion that carries it and whose square field passed the display filter.
# 3. Chose eight descriptors whose finding is clearly visible at print size.
# 4. Cut each field from the full mammogram, centred on the lesion, and stretched contrast linearly.
fig.savefig(pathlib.Path(__file__).with_name("figure1.png")); plt.close(fig)
