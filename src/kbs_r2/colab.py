"""Notebook bootstrap helpers (Drive, repo, BN_VNNews1072 state, taxonomy metadata)."""
from __future__ import annotations

import os
import pickle
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

from . import settings as S


def bn_config(epochs: int = 12):
    from semantic_path_hmlc.config import Config
    cfg = Config()
    cfg.data_path = S.DATA_PATH
    cfg.token_cache_dir = S.TOKEN_CACHE_DIR
    cfg.output_dir = S.R2_OUTPUT_DIR
    cfg.local_output_dir = S.LOCAL_DIR
    cfg.run_mode = "paper"
    cfg.epochs = epochs
    cfg.patience = 3
    return cfg


def bn_state(epochs: int = 12, effective_batch: int = 512) -> Dict[str, Any]:
    """Load BN_VNNews1072 exactly as the paper pipeline does (same audit, split, taxonomy)."""
    from semantic_path_hmlc.pipeline import prepare_dataset
    from .train_r2 import set_effective_batch
    cfg = bn_config(epochs)
    state = prepare_dataset(cfg)
    set_effective_batch(cfg, effective_batch)
    state["local_cache_root"] = Path(S.LOCAL_DIR) / "token_cache"
    return state


def taxonomy_meta(force: bool = False, state: Dict[str, Any] = None) -> Dict[str, Any]:
    """Path list, train counts, depth, internal-terminal flag, test-supported labels.
    Computed once from the dataset (CPU) and cached to R2_OUTPUT_DIR/taxonomy_meta.pkl."""
    cache = Path(S.R2_OUTPUT_DIR) / "taxonomy_meta.pkl"
    if cache.exists() and not force:
        with open(cache, "rb") as f:
            return pickle.load(f)
    from semantic_path_hmlc.pipeline import prepare_dataset
    st = state if state is not None else prepare_dataset(bn_config())
    tax, df, sc = st["tax"], st["df"], st["split_col"]
    test_ids = np.array([tax.path_to_id[ps[0]] for ps in df.loc[df[sc] == "test", "paths"]])
    meta = {
        "paths": tax.paths,
        "n_paths": len(tax.paths),
        "path_node_matrix": tax.path_node_matrix.numpy().astype(bool),
        "path_counts_train": st["path_counts_train"].numpy(),
        "depth": np.array([len(p) for p in tax.paths]),
        "internal_terminal": np.array([len(tax.children.get(p, [])) > 0 for p in tax.paths]),
        "test_supported_labels": np.unique(test_ids),
        "nodes": tax.nodes,
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(meta, f)
    print({"n_paths": meta["n_paths"], "test_supported": len(meta["test_supported_labels"]),
           "internal_terminal_paths": int(meta["internal_terminal"].sum())})
    return meta


def taxonomy_object():
    """Rebuild the Taxonomy object from cached metadata (no dataset needed)."""
    from semantic_path_hmlc.taxonomy import Taxonomy
    return Taxonomy(taxonomy_meta()["paths"])
