"""Folders used by the analysis and figure scripts.

AUDIT_OUTPUTS: per-lesion model outputs from the training notebooks (default: model_outputs/).
AUDIT_RESULTS: where result tables are written and read (default: results/).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = Path(os.environ.get("AUDIT_OUTPUTS", ROOT / "model_outputs"))
RESULTS = Path(os.environ.get("AUDIT_RESULTS", ROOT / "results"))
RESULTS.mkdir(parents=True, exist_ok=True)
