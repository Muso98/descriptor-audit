"""Figures S1 and S2: rule-based example grids (highest and median score with the descriptor, highest without).

Input: model_outputs/examples/. Regional/diffuse distribution is left out: only one lesion with it passed the field check.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "analysis"))
from paths import OUTPUTS, RESULTS
import numpy as np, pandas as pd
from PIL import Image
import style
import matplotlib.pyplot as plt

S = f"{OUTPUTS}/examples/"; OUT = str(pathlib.Path(__file__).parent)
sel = pd.read_csv(S + "selection_v2.csv")
CACHE = {k: ((np.asarray(Image.open(f"{S}{k[0]}_{k[1]}.png")),),) for k in set(zip(sel.lesion, sel.lesion_id))}
ROLES = [("highest_with", "Highest score,\ndescriptor present"), ("median_with", "Median score,\ndescriptor present"), ("highest_without", "Highest score,\ndescriptor absent")]
NAME = {"shape_irregular": "Irregular shape", "shape_round_oval": "Round/oval shape", "shape_lobulated": "Lobulated shape", "shape_arch_distortion": "Arch. distortion",
        "margin_spiculated": "Spiculated margin", "margin_ill_defined": "Ill-defined margin", "margin_circumscribed": "Circumscribed margin", "margin_microlobulated": "Microlobulated margin",
        "margin_obscured": "Obscured margin", "calc_pleomorphic": "Pleomorphic", "calc_fine_linear_branching": "Fine linear branching", "calc_amorphous": "Amorphous", "calc_punctate": "Punctate",
        "calc_typically_benign": "Typically benign", "dist_clustered": "Clustered", "dist_linear_segmental": "Linear/segmental", "dist_regional_diffuse": "Regional/diffuse"}
def show(ax, a, px=520):
    im = Image.fromarray(a)
    if im.size[0] > px: im = im.resize((px, px), Image.LANCZOS)
    x = np.asarray(im, float); lo, hi = np.percentile(x, (1, 99.8))
    ax.imshow(x, cmap="gray", vmin=lo, vmax=max(hi, lo + 1), interpolation="lanczos")       # linear contrast only, no other processing

def figure(blocks, fname, width=7.2):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 7})
    n = max(len(b[2]) for b in blocks); lab = .2; gap = .04; w = (width - lab * len(blocks)) / (3 * len(blocks)); rowh = w + .17; top = .5
    H = top + n * rowh; fig = plt.figure(figsize=(width, H))
    for bi, (title, les, cs) in enumerate(blocks):
        x0 = bi * (lab + 3 * w) + lab
        fig.text((x0 + 1.5 * w) / width, 1 - .02 / H, title, ha="center", va="top", fontsize=8, fontweight="bold")
        for j, (_, t) in enumerate(ROLES): fig.text((x0 + (j + .5) * w) / width, 1 - .19 / H, t, ha="center", va="top", fontsize=7)
        for i, c in enumerate(cs):
            y = H - top - i * rowh - w
            fig.text((x0 - .1) / width, (y + w / 2) / H, NAME[c], ha="center", va="center", rotation=90, fontsize=7.5)
            for j, (role, _) in enumerate(ROLES):
                r = sel[(sel.lesion == les) & (sel.concept == c) & (sel.role == role)]
                if not len(r): continue
                r = r.iloc[0]; ax = fig.add_axes([(x0 + j * w + gap / 2) / width, y / H, (w - gap) / width, (w - gap) / H]); ax.set_xticks([]); ax.set_yticks([])
                show(ax, CACHE[les, r.lesion_id][0][0]); [q.set_visible(False) for q in ax.spines.values()]
                ax.set_xlabel(f"{r.prob:.2f}, {'malignant' if r.malignant else 'benign'}", fontsize=7, labelpad=1.5)
    fig.savefig(f"{OUT}/{fname}.png", dpi=400); plt.show(); plt.close(fig); print("saved", fname)


figure([("Masses", "mass", ["margin_spiculated", "margin_circumscribed", "shape_irregular", "shape_arch_distortion"]),
        ("Calcifications", "calc", ["calc_pleomorphic", "calc_fine_linear_branching", "calc_amorphous", "calc_typically_benign"])], "figureS1")
figure([("Masses", "mass", ["shape_round_oval", "shape_lobulated", "margin_ill_defined", "margin_microlobulated", "margin_obscured"]),
        ("Calcifications", "calc", ["calc_punctate", "dist_clustered", "dist_linear_segmental"])], "figureS2")
