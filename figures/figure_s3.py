"""Figure S3: bootstrap distributions of the rank correlation between reliance and diagnostic weight.
Input: results/m2v2_3seed_h2_bootstrap.csv, m2bc_h2_bootstrap.csv and the two h2 json files (scripts 06 and 07)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis")); sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, pandas as pd
from paths import RESULTS
from style import plt, apply_style, panel_letter

apply_style()
cb, bc = pd.read_csv(RESULTS / "m2v2_3seed_h2_bootstrap.csv"), pd.read_csv(RESULTS / "m2bc_h2_bootstrap.csv")
jc, jb = json.load(open(RESULTS / "m2v2_3seed_h2_interval.json")), json.load(open(RESULTS / "m2bc_h2_summary.json"))
panels = [("Mammography, CBIS-DDSM\n17 descriptors", cb.bb, jc["bb"], jc["bb_ci"]),
          ("Ultrasound, BUS-CoT\n11 descriptors, all sources", bc.primary, jb["primary"]["H2"], (jb["primary"]["lo"], jb["primary"]["hi"])),
          ("Ultrasound, BUS-CoT\n11 descriptors, without TFUSL", bc.no_TFUSL, jb["no_TFUSL"]["H2"], (jb["no_TFUSL"]["lo"], jb["no_TFUSL"]["hi"]))]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7), sharex=True, sharey=True)
for ax, letter, (title, v, point, ci) in zip(axes, "abc", panels):
    ax.hist(v, bins=np.arange(.26, 1.021, .04), weights=np.full(len(v), 100 / len(v)), color="#B9CCE3", edgecolor="white", lw=.5)
    ax.axvspan(*ci, color="#6B6B6B", alpha=.13, lw=0, label="95% percentile interval")
    ax.axvline(v.median(), color="black", ls="--", lw=1.2, label="Bootstrap median")
    ax.axvline(point, color="#B5450B", lw=1.8, label="Estimate from all patients")
    ax.set_title(title); ax.set_xlim(.25, 1.02); ax.set_xticks([.4, .6, .8, 1.0]); panel_letter(ax, letter, dx=-.1, dy=1.04)
axes[0].set_ylabel("Resamples (%)"); axes[1].set_xlabel("Spearman ρ between reliance and diagnostic weight")
fig.tight_layout(); fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .02), ncol=3)
fig.savefig(Path(__file__).parent / "figS3_h2_bootstrap.png")
