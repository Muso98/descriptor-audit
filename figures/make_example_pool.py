"""Write the CBM test scores from which example lesions are selected (input of training/08_cbis_example_fields.py)."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "analysis"))
from paths import OUTPUTS, RESULTS
import json, pandas as pd
out = []
for les in ("mass", "calc"):
    P = [pd.read_csv(f"{OUTPUTS}/cbis/preds_{les}_test_s{s}.csv") for s in (0, 1, 2)]; assert all((p.lesion_id == P[0].lesion_id).all() for p in P)
    for pc in [c for c in P[0] if c.startswith("pc_cbm_")]:
        c = pc[7:]; out.append(pd.DataFrame(dict(lesion=les, concept=c, lesion_id=P[0].lesion_id, patient_id=P[0].lesion_id.str.extract(r"^(P_\d+)")[0], malignant=P[0].malignant.astype(int), t=P[0][c].astype(int), p=(sum(p[pc] for p in P) / 3).round(4))))
pool = pd.concat(out)
(OUTPUTS / "examples").mkdir(parents=True, exist_ok=True)
pool.to_csv(OUTPUTS / "examples" / "example_pool.csv", index=False)
