"""Cut square fields for the example figures from the full CBIS-DDSM mammograms (Kaggle, CPU).

Input: the CBIS-DDSM dataset and example_pool.csv, written by figures/make_example_pool.py (path in M2_POOL).
Copy the output folder to model_outputs/examples/.
"""
import os, re, io, json
import numpy as np, pandas as pd
from PIL import Image, ImageFilter
from scipy import ndimage as ndi
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

INPUT = os.environ.get("M2_INPUT", "/kaggle/input"); OUT = os.environ.get("M2_OUT", "/kaggle/working/cbm_examples_v2"); os.makedirs(OUT, exist_ok=True)
pool = pd.read_csv(os.environ.get("M2_POOL", "example_pool.csv"))                       # test lesions: label (t) and mean CBM probability over three seeds (p)
MINF = {"mass": 600, "calc": 400}; ZOOM = {"mass": 1.5, "calc": 1.25}   # field side: lesion size x ZOOM, at least MINF pixels

def roots():
    j = c = None
    for r, ds, fs in os.walk(INPUT):
        if "jpeg" in ds: j = os.path.join(r, "jpeg"); ds.remove("jpeg")
        if any("case_description" in f for f in fs): c = r
    assert j and c, "CBIS-DDSM not found: Add Input > awsaf49/cbis-ddsm-breast-cancer-image-dataset"
    return j, c
J, C = roots(); print("jpeg:", J)
parts = []
for les in ("mass", "calc"):
    d = pd.read_csv(f"{C}/{les}_case_description_test_set.csv")
    d.columns = [re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_") for c in d.columns]
    d["lesion"] = les; d["lesion_id"] = d.patient_id.astype(str) + "_" + d.left_or_right_breast.astype(str) + "_" + d.image_view.astype(str) + "_" + d.abnormality_id.astype(str) + "_test"
    parts.append(d)
meta = pd.concat(parts, ignore_index=True).drop_duplicates(["lesion", "lesion_id"]).set_index(["lesion", "lesion_id"])

def files(p):
    p = str(p).strip().split("/"); u = os.path.join(J, p[2].strip()) if len(p) >= 3 else ""
    return sorted(os.path.join(u, f) for f in os.listdir(u) if f.endswith(".jpg")) if os.path.isdir(u) else []
def find_mask(row):
    """ROI mask: the file that is almost only 0/255; the largest if there are several (crop and mask may be swapped in the folder)."""
    best = None
    for f in sorted(set(files(row.roi_mask_file_path) + files(row.cropped_image_file_path))):
        im = Image.open(f); size = im.size; im.draft("L", (256, 256)); a = np.asarray(im.convert("L").resize((64, 64)))
        if np.mean((a < 15) | (a > 240)) > .97 and (best is None or size[0] * size[1] > best[1]): best = (f, size[0] * size[1])
    return best[0] if best else None

CACHE = {}
def field(les, lid):
    """Square field centred on the lesion, cut from the full mammogram. Returns (image or None, reason)."""
    if (les, lid) in CACHE: return CACHE[les, lid]
    def go():
        row = meta.loc[(les, lid)]; fs = files(row.image_file_path); mp = find_mask(row)
        if not fs or mp is None: return None, "file not found"
        full = Image.open(fs[0]).convert("L"); msk = Image.open(mp).convert("L")
        r = (full.size[0] / full.size[1]) / (msk.size[0] / msk.size[1])
        if not .98 < r < 1.02: return None, "mask and mammogram aspect ratios differ"
        if msk.size != full.size: msk = msk.resize(full.size, Image.NEAREST)
        M = np.asarray(msk) > 127; ys, xs = np.where(M)
        if len(ys) == 0: return None, "mask is empty"
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2; big = max(np.ptp(ys), np.ptp(xs)) + 1
        s = int(round(max(ZOOM[les] * big, MINF[les]))); y0, x0 = int(round(cy - s / 2)), int(round(cx - s / 2)); W, H = full.size
        if y0 < 0 or x0 < 0 or y0 + s > H or x0 + s > W: return None, "field leaves the image"
        a = np.asarray(full)[y0:y0 + s, x0:x0 + s]; m = M[y0:y0 + s, x0:x0 + s]
        if np.mean(a < 12) > .05: return None, "black background > 5%"
        lb, n = ndi.label((a >= 250) & ~ndi.binary_dilation(m, iterations=5))       # pure white spot outside the lesion: label, film edge, metal marker
        if n and np.bincount(lb.ravel())[1:].max() > 150: return None, "white marker or film edge"
        return (a, dict(side=s, lesion=int(big))), "ok"
    CACHE[les, lid] = go(); return CACHE[les, lid]

# SELECTION: role order (highest score with / closest to the median with / highest score without; three different patients);
# unusable fields are skipped automatically, and every step is logged.
ROLES = [("highest_with", "Highest score,\ndescriptor present"), ("median_with", "Median score,\ndescriptor present"), ("highest_without", "Highest score,\ndescriptor absent")]
rows, log = [], []
for (les, c), g in pool.groupby(["lesion", "concept"], sort=False):
    used = set(); w, wo = g[g.t == 1], g[g.t == 0]; md = w.p.median()
    order = {"highest_with": w.sort_values(["p", "lesion_id"], ascending=[False, True]), "median_with": w.assign(k=(w.p - md).abs()).sort_values(["k", "lesion_id"]), "highest_without": wo.sort_values(["p", "lesion_id"], ascending=[False, True])}
    for role, _ in ROLES:
        for rank, r in enumerate(order[role].itertuples(index=False), 1):
            if r.patient_id in used: log.append((les, c, role, rank, r.lesion_id, r.p, "patient already in this row")); continue
            im, why = field(les, r.lesion_id); log.append((les, c, role, rank, r.lesion_id, r.p, why))
            if im is not None: used.add(r.patient_id); rows.append(dict(lesion=les, concept=c, role=role, rank=rank, lesion_id=r.lesion_id, prob=r.p, median_with=md, malignant=r.malignant, side_px=im[1]["side"], lesion_px=im[1]["lesion"])); break
        else: print("NO USABLE LESION:", les, c, role)
        for k in list(CACHE):                                                   # memory: drop what was not selected
            if CACHE[k][0] is not None and not any((x["lesion"], x["lesion_id"]) == k for x in rows): del CACHE[k]
sel = pd.DataFrame(rows); sel.to_csv(f"{OUT}/selection_v2.csv", index=False)
lg = pd.DataFrame(log, columns="lesion concept role rank lesion_id prob reason".split()); lg.to_csv(f"{OUT}/selection_log.csv", index=False)
print(lg.reason.value_counts().to_string()); print(sel.groupby("role")["rank"].describe().to_string())
for les, lid in sel[["lesion", "lesion_id"]].drop_duplicates().itertuples(index=False): Image.fromarray(CACHE[les, lid][0][0]).save(f"{OUT}/{les}_{lid}.png")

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
        ("Calcifications", "calc", ["calc_pleomorphic", "calc_fine_linear_branching", "calc_amorphous", "calc_typically_benign"])], "fig1_v2")
figure([("Masses", "mass", ["shape_round_oval", "shape_lobulated", "margin_ill_defined", "margin_microlobulated", "margin_obscured"]),
        ("Calcifications", "calc", ["calc_punctate", "dist_clustered", "dist_linear_segmental", "dist_regional_diffuse"])], "figS1_v2")
print("Done:", OUT)
