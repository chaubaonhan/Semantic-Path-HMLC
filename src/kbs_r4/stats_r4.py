"""Supervised equivalence tests (TOST), cost table and the configuration decision (Concern 2)."""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from kbs_r2 import stats_r2 as SR
from . import prereg as P


def pred_file(out_dir: str, variant: str, seed: int, epochs: int = 12) -> Optional[str]:
    p = Path(out_dir) / "predictions" / f"{variant}__E{epochs}__seed{seed}.npz"
    return str(p) if p.exists() else None


def local_copy(src: str, cache_dir: str = "/content/npz_cache", retries: int = 6) -> str:
    """Copy a (large) .npz from Drive to local disk with size/zip checks and retries."""
    import shutil, time, zipfile
    if not src.startswith("/content/drive"):
        return src
    os.makedirs(cache_dir, exist_ok=True)
    dst = os.path.join(cache_dir, os.path.basename(src))
    for attempt in range(1, retries + 1):
        try:
            if not (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src)):
                shutil.copyfile(src, dst + ".part"); os.replace(dst + ".part", dst)
            with zipfile.ZipFile(dst) as zf:
                if zf.testzip() is None:
                    return dst
            raise OSError("corrupt copy")
        except Exception as e:  # noqa: BLE001
            print(f"  retry {attempt}/{retries} {os.path.basename(src)}: {e}")
            for f in (dst, dst + ".part"):
                if os.path.exists(f):
                    os.remove(f)
            time.sleep(5 * attempt)
    raise RuntimeError("could not copy " + src)


def load_variant(out_dir: str, variant: str, seeds: Sequence[int]):
    preds, used = [], []
    for s in seeds:
        f = pred_file(out_dir, variant, s)
        if f is None:
            print(f"  missing {variant} seed {s}")
            continue
        preds.append(SR.load_pred(local_copy(f))); used.append(s)
    return preds, used


def tost_two_level(y, pred_a, pred_b, labels, n_classes, pnm, n_boot=2000, seed=2026):
    """Δ = A − B. Two-level bootstrap: seeds (paired) and documents stratified by gold path,
    macro-F1 over the fixed label set. Returns point Δ and the 90% / 95% percentile intervals."""
    rng = np.random.default_rng(seed)
    S = pred_a.shape[0]
    pnm = pnm.astype(bool)
    by_class = [np.flatnonzero(y == c) for c in np.unique(y)]
    parts_a = [SR.micro_hf1_parts(y, pred_a[s], pnm) for s in range(S)]
    parts_b = [SR.micro_hf1_parts(y, pred_b[s], pnm) for s in range(S)]
    res = {"exact": [], "macro_f1": [], "hier_f1": []}
    for _ in range(n_boot):
        ss = rng.integers(0, S, S)
        idx = np.concatenate([c[rng.integers(0, len(c), len(c))] for c in by_class])
        yy = y[idx]
        ex, ma, hi = [], [], []
        for s in ss:
            a, b = pred_a[s][idx], pred_b[s][idx]
            ex.append((a == yy).mean() - (b == yy).mean())
            ma.append(SR.macro_f1_fixed(yy, a, labels, n_classes) - SR.macro_f1_fixed(yy, b, labels, n_classes))
            ia, pa, ga = (v[idx] for v in parts_a[s]); ib, pb, gb = (v[idx] for v in parts_b[s])
            hi.append(SR.micro_hf1_from_parts(ia, pa, ga) - SR.micro_hf1_from_parts(ib, pb, gb))
        res["exact"].append(np.mean(ex)); res["macro_f1"].append(np.mean(ma)); res["hier_f1"].append(np.mean(hi))
    obs = SR.point_deltas(y, pred_b, pred_a, n_classes, labels, pnm)   # point_deltas returns B' - A' -> A - B
    out = {}
    for k, v in res.items():
        v = np.asarray(v)
        q = np.quantile(v, [0.025, 0.05, 0.95, 0.975])
        d = P.SUPERVISED_DELTA[k]
        out[k] = {"delta": float(obs[k]), "ci95_low": float(q[0]), "ci90_low": float(q[1]),
                  "ci90_high": float(q[2]), "ci95_high": float(q[3]), "margin": d,
                  "equivalent": bool(q[1] > -d and q[2] < d),
                  "non_inferior": bool(q[1] > -d),
                  "superior": bool(q[1] > 0)}
    return out


def supervised_tost(out_dir: str, pairs: Sequence[tuple], meta: dict, seeds=P.SEEDS_SUPERVISED,
                    n_boot=2000) -> pd.DataFrame:
    """pairs: (variant_A, variant_B). Seeds are matched; only seeds present for both are used."""
    labels, pnm = meta["test_supported_labels"], meta["path_node_matrix"]
    n_classes = meta["n_paths"]
    rows = []
    for va, vb in pairs:
        pa, sa = load_variant(out_dir, va, seeds)
        pb, sb = load_variant(out_dir, vb, seeds)
        common = [s for s in sa if s in sb]
        pa = [p for p, s in zip(pa, sa) if s in common]
        pb = [p for p, s in zip(pb, sb) if s in common]
        if len(common) < 2:
            print("  not enough seeds for", va, vb); continue
        y, A = SR.stack_model(pa)
        y2, B = SR.stack_model(pb)
        assert np.array_equal(y, y2)
        r = tost_two_level(y, A, B, labels, n_classes, pnm, n_boot=n_boot)
        for k, v in r.items():
            rows.append({"A": va, "B": vb, "metric": k, "n_seeds": len(common), "seeds": common, **v})
        print(f"  {va} - {vb} (seeds {common}):",
              {k: f"{v['delta']*100:+.2f} [{v['ci90_low']*100:+.2f},{v['ci90_high']*100:+.2f}] eq={v['equivalent']}"
               for k, v in r.items()})
    return pd.DataFrame(rows)


def cost_table(out_dir: str, runs: Sequence[tuple]) -> pd.DataFrame:
    """runs: (label, run_id). Reads tables/cost__<run_id>.json written by runs_r4.export_and_profile
    (same measurement procedure for every configuration)."""
    rows = []
    for label, run_id in runs:
        f = Path(out_dir) / "tables" / f"cost__{run_id}.json"
        if not f.exists():
            print("  no cost file:", f.name); continue
        c = json.loads(f.read_text())
        rows.append({"configuration": label, "run_id": run_id,
                     "parameters": c.get("parameters"), "head_parameters": c.get("head_parameters"),
                     "train_seconds_per_epoch": (c["train_seconds"] / max(c.get("best_epoch") or 12, 1))
                     if c.get("train_seconds") else None,
                     "peak_train_gpu_mb": c.get("peak_train_gpu_mb"),
                     "peak_inference_gpu_mb": c.get("peak_inference_gpu_mb"),
                     "articles_per_second": c.get("articles_per_second"), "gpu": c.get("gpu")})
    return pd.DataFrame(rows)


def decide_configuration(zs_res: pd.DataFrame) -> Dict[str, str]:
    """Pre-registered rule (prereg.py)."""
    def ni(a):
        sub = zs_res[(zs_res.A == a) & (zs_res.B == "full")]
        return len(sub) == 2 and bool(sub["non_inferior"].all())
    if ni("F"):
        return {"final": "sph_gated_F", "reason": "F only is non-inferior to F+S+A on both zero-shot metrics"}
    if ni("FS"):
        return {"final": "sph_gated_FS", "reason": "F only is not; F+S is non-inferior on both zero-shot metrics"}
    return {"final": "sph_gated", "reason": "neither simplified configuration is non-inferior; S and A are kept "
                                            "for their zero-shot contribution"}
