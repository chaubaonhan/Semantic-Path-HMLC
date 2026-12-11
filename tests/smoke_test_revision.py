"""Offline check of the revision code (no dataset, GPU or network).

* every module of src/kbs_r2 and src/kbs_r4 imports;
* the Round-4 presets resolve to the intended configurations (final configuration: gated F+S);
* the pre-registration files still match the SHA-256 receipts in prereg/.

    python tests/smoke_test_revision.py
"""
from __future__ import annotations

import hashlib
import importlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MODULES = [
    "kbs_r2.settings", "kbs_r2.models_r2", "kbs_r2.train_r2", "kbs_r2.stats_r2", "kbs_r2.dbpedia",
    "kbs_r2.colab",
    "kbs_r4.prereg", "kbs_r4.prereg_c4", "kbs_r4.prereg_c4_knobs", "kbs_r4.prereg_c4_knobs2",
    "kbs_r4.stats_r4", "kbs_r4.zs_tests", "kbs_r4.runs_r4", "kbs_r4.hpt", "kbs_r4.posthoc_la",
    "kbs_r4.stop_diag", "kbs_r4.runs_c3", "kbs_r4.c3_final_fs", "kbs_r4.c4_runs", "kbs_r4.c4_analysis",
    "kbs_r4.c4_knobs",
]


def check_imports():
    for name in MODULES:
        importlib.import_module(name)
    print(f"imports OK ({len(MODULES)} modules)")


def check_presets():
    from kbs_r2 import models_r2 as MR
    importlib.import_module("kbs_r4.runs_r4")  # registers the Round-4 presets
    fs = MR.SPH_PRESETS["sph_gated_FS"]
    assert fs["label_injection"] == "gated" and fs["use_semantic_fusion"] and not fs["use_semantic_loss"], fs
    f = MR.SPH_PRESETS["sph_gated_F"]
    assert f["label_injection"] == "gated" and not f["use_semantic_fusion"] and not f["use_semantic_loss"], f
    assert MR.SPH_PRESETS["sph_mlp"]["label_injection"] == "mlp"
    assert MR.SPH_PRESETS["sph_none"]["label_injection"] == "none"
    print("presets OK (final configuration sph_gated_FS = gated injection + semantic-logit fusion, no aux loss)")


def check_prereg_hashes():
    n = 0
    for receipt in sorted((ROOT / "prereg").glob("*.sha256")):
        for line in receipt.read_text().splitlines():
            m = re.match(r"^([0-9a-f]{64})\s+\*?(\S+)", line.strip())
            if not m:
                continue
            digest, rel = m.groups()
            path = ROOT / "src" / rel
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            assert actual == digest, f"{rel}: {actual} != receipt {digest} ({receipt.name})"
            n += 1
    assert n >= 3, "expected at least three pre-registration receipts"
    print(f"pre-registration receipts OK ({n} files)")


if __name__ == "__main__":
    check_imports()
    check_presets()
    check_prereg_hashes()
    print("\nALL REVISION SMOKE TESTS PASSED")
