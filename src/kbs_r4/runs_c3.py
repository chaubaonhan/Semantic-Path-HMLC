"""Runs for Reviewer #4, Concern 3 (all independent of the Concern-2 decision).

* 2 x 2 architecture x weighting on BN_VNNews1072 (12 epochs, seeds 13/21/42):
      Flat, unweighted            flat__E12                                      (existing)
      Flat, balanced              r4_flat_bal__E12                               (new)
      complete-path, unweighted   r4_free_unw__E12  (label-free core, no weights) (new)
      complete-path, balanced     semantic_path_hmlc_wo_label_semantics__E12      (existing)
  "balanced" = the capped inverse-square-root path weights of the paper, identical in both architectures.
* HPT on BN_VNNews1072 (r4_hpt__E12, same encoder, split, budget and selection rule as every BN model)
  and the reproduction check of the port on WOS-46985 (r4_hpt_wos, HPT's own recipe).
"""
from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch

from kbs_r2 import models_r2 as MR, train_r2 as TR
from . import hpt as HP

VARIANT_C3 = {"flat_bal": "r4_flat_bal", "free_unw": "r4_free_unw", "hpt": "r4_hpt"}
SEEDS_C3 = (13, 21, 42)
TWO_BY_TWO = {                                   # (architecture, weighting) -> variant
    ("flat", "unweighted"): "flat",
    ("flat", "balanced"): "r4_flat_bal",
    ("complete_path", "unweighted"): "r4_free_unw",
    ("complete_path", "balanced"): "semantic_path_hmlc_wo_label_semantics",
}


@contextlib.contextmanager
def cfg_override(cfg, **kw):
    old = {k: getattr(cfg, k) for k in kw}
    for k, v in kw.items():
        setattr(cfg, k, v)
    try:
        yield cfg
    finally:
        for k, v in old.items():
            setattr(cfg, k, v)


def model_factory(kind: str, seed: int, state: Dict[str, Any], label_text: str = "prefix", **hpt_kw):
    from semantic_path_hmlc.common import seed_everything
    cfg, tax = state["cfg"], state["tax"]
    if kind == "flat_bal":
        return lambda: MR.build_model_r2("flat", seed, tax, cfg, class_weights=state["path_class_weights"])
    if kind == "free_unw":
        return lambda: MR.build_model_r2("sph_none", seed, tax, cfg, path_counts=state["path_counts_train"],
                                         default_path_class_weights=state["path_class_weights"],
                                         loss_spec=MR.LossSpec("none"))
    if kind == "hpt":
        def make():
            seed_everything(seed, cfg.strict_determinism)
            return HP.HPTStyle(cfg.encoder_name, tax, cfg, label_text=label_text, **hpt_kw)
        return make
    raise ValueError(kind)


def _hpt_micro_batch(cfg) -> dict:
    """The MLM head over the full vocabulary adds ~10 GB at micro-batch 512: halve it, keep the effective batch."""
    if torch.cuda.is_available() and cfg.batch_size > 256:
        return {"batch_size": cfg.batch_size // 2, "grad_accum_steps": cfg.grad_accum_steps * 2,
                "eval_batch_size": min(cfg.eval_batch_size, 256)}
    return {}


def supervised_c3(kind: str, seed: int, state: Dict[str, Any], out_dir: str, local_dir: str,
                  epochs: int = 12, patience: int = 3) -> Dict[str, Any]:
    run_id = f"{VARIANT_C3[kind]}__E{epochs}__seed{seed}"
    cfg = state["cfg"]
    over = _hpt_micro_batch(cfg) if kind == "hpt" else {}
    with cfg_override(cfg, **over):
        m = TR.train_run(run_id, model_factory(kind, seed, state), state, seed=seed, epochs=epochs,
                         patience=patience, out_dir=out_dir, local_dir=local_dir, save_val=True,
                         save_nodes=(kind == "hpt"), meta={"experiment": "R4-C3", "kind": kind, **over})
    return m


# ---------------------------------------------------------------------------
# WOS-46985: reproduction check of the HPT port
# ---------------------------------------------------------------------------
HPT_WOS_REPORTED = {"node_micro_f1": 0.8716, "node_macro_f1": 0.8193}   # Wang et al. (2022), Table 2
WOS_RECIPE = dict(lr_encoder=3e-5, lr_head=3e-5, weight_decay=0.0, warmup_ratio=0.0,
                  batch_size=16, grad_accum_steps=1, eval_batch_size=64)   # official train.py defaults


def wos_state(parquet: str, token_cache_dir: str, local_dir: str, encoder: str = "bert-base-uncased",
              max_length: int = 512) -> Dict[str, Any]:
    """Same frame as the Round-1 WOS pipeline (HGCLR split, whitespace-normalised text)."""
    from semantic_path_hmlc.config import Config
    from semantic_path_hmlc.tokenization import build_token_cache
    cfg = Config()
    cfg.encoder_name, cfg.max_length = encoder, max_length
    cfg.encoder_max_length_overrides = {encoder: max_length}
    cfg.token_cache_dir, cfg.local_output_dir, cfg.run_mode = token_cache_dir, local_dir, "paper"
    raw = pd.read_parquet(parquet)
    df = pd.DataFrame({
        "text": raw["content"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip(),
        "year": pd.Series([pd.NA] * len(raw), dtype="Int64"),
        "paths": [[tuple(str(x).strip() for x in labels)] for labels in raw["sublabel"]],
        "split": raw["split"].astype(str).values,
    })
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    state = TR.make_state(cfg, df, "split")
    build_token_cache(state["df"], cfg, encoder, state["dataset_fingerprint"],
                      local_build_dir=Path(local_dir) / "wos_tok_build")
    for k, v in WOS_RECIPE.items():
        setattr(cfg, k, v)
    cfg.num_workers = 4 if torch.cuda.is_available() else 0
    print({"rows": len(df), "paths": len(state["tax"].paths), "split": df["split"].value_counts().to_dict()})
    return state


def wos_run(seed: int, state: Dict[str, Any], out_dir: str, local_dir: str, epochs: int = 20,
            patience: int = 6) -> Dict[str, Any]:
    run_id = f"r4_hpt_wos__E{epochs}__seed{seed}"
    fac = model_factory("hpt", seed, state, label_text="last")
    m = TR.train_run(run_id, fac, state, seed=seed, epochs=epochs, patience=patience, out_dir=out_dir,
                     local_dir=local_dir, save_val=True, save_nodes=True,
                     meta={"experiment": "R4-C3-WOS", **WOS_RECIPE})
    return m


def native_table(out_dir: str, run_ids, path_node_matrix, local=lambda f: f) -> pd.DataFrame:
    from kbs_r2 import stats_r2 as SR
    rows = []
    for rid in run_ids:
        f = Path(out_dir) / "predictions" / f"{rid}.npz"
        if not f.exists():
            print("  missing", f.name); continue
        p = SR.load_pred(local(str(f)))
        if "node_logits" not in p:
            print("  no node logits", f.name); continue
        rows.append({"run_id": rid, **HP.native_node_f1(p["node_logits"], p["y"], path_node_matrix),
                     "single_path_exact": float((p["pred"] == p["y"]).mean())})
    return pd.DataFrame(rows)
