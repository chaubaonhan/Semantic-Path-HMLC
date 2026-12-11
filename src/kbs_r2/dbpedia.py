"""Controlled single-path DBpedia variants (R1-C2, new Section 5.10).

Starts from the public three-level DBpedia hierarchy (9 / 70 / 219 classes;
train 240,942 / val 36,003 / test 60,794), in which every document has exactly
one complete path that always ends at level 3. Two properties of BN_VNNews1072
are then added one at a time, giving a 2x2 design:

  base   : original single-path labels (all paths end at a leaf; STOP forced)
  IT     : + internal terminal labels by *parent absorption*: for a random subset of
           parents, the documents of ONE randomly chosen child subtree are relabelled
           to the parent path, which therefore becomes a valid terminal that still
           has children (applied to train, val and test alike — it is a property of
           the taxonomy).
  LT     : + long tail by Zipf subsampling of the TRAINING split only: paths are
           ranked in random order and path r keeps max(min_docs, n_max * r^-alpha)
           training documents. Validation and test are untouched.
  IT+LT  : both.

Every document keeps exactly one path in every condition. All conditions share
the same rows in the same order (dropped training rows are marked "unused"), so
one token cache serves all four.

ALIGN the parameters below with the text you wrote in Section 5.10.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd


@dataclass
class DBpediaSpec:
    frac_l2_parents_absorbed: float = 0.5   # share of level-2 parents (with ≥2 children) that absorb one child
    frac_l1_parents_absorbed: float = 0.34  # share of level-1 parents (with ≥2 children) that absorb one child subtree
    zipf_alpha: float = 1.0
    zipf_min_docs: int = 5
    seed: int = 2026


def pretty(label: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", " ", str(label)).replace("_", " ").strip()


def load_dbpedia_raw(csv_dir: Optional[str] = None) -> pd.DataFrame:
    """Columns: text, l1, l2, l3, split. Tries the HF hub copy first, then Kaggle CSVs
    (DBPEDIA_train.csv / DBPEDIA_val.csv / DBPEDIA_test.csv) in `csv_dir`."""
    frames = []
    if csv_dir and Path(csv_dir).exists():
        for split, name in (("train", "DBPEDIA_train.csv"), ("val", "DBPEDIA_val.csv"), ("test", "DBPEDIA_test.csv")):
            f = pd.read_csv(Path(csv_dir) / name)
            f["split"] = split
            frames.append(f)
    else:
        from datasets import load_dataset
        ds = load_dataset("DeveloperOats/DBPedia_Classes")
        for split, name in (("train", "train"), ("val", "validation"), ("test", "test")):
            f = ds[name].to_pandas()
            f["split"] = split
            frames.append(f)
    df = pd.concat(frames, ignore_index=True)[["text", "l1", "l2", "l3", "split"]]
    print(df.groupby("split").size().to_dict(), {c: df[c].nunique() for c in ("l1", "l2", "l3")})
    return df


def _absorb(paths: pd.Series, spec: DBpediaSpec, rng) -> pd.Series:
    """paths: Series of 3-tuples. Returns relabelled paths (tuples of length 1–3)."""
    full = paths.copy()
    # level-1 absorption: one level-2 subtree folded into its level-1 parent
    l2_by_l1 = full.map(lambda p: p[:2]).groupby(full.map(lambda p: p[0])).agg(lambda s: sorted(set(s)))
    l1_cands = [k for k, v in l2_by_l1.items() if len(v) >= 2]
    n1 = int(round(spec.frac_l1_parents_absorbed * len(l1_cands)))
    chosen_l1 = rng.choice(l1_cands, size=n1, replace=False) if n1 else []
    absorbed_l2 = {tuple(l2_by_l1[k][rng.integers(len(l2_by_l1[k]))]) for k in chosen_l1}
    # level-2 absorption: one leaf folded into its level-2 parent (parents not already absorbed)
    l3_by_l2 = full.groupby(full.map(lambda p: p[:2])).agg(lambda s: sorted(set(s)))
    l2_cands = [k for k, v in l3_by_l2.items() if len(v) >= 2 and k not in absorbed_l2]
    n2 = int(round(spec.frac_l2_parents_absorbed * len(l2_cands)))
    idx = rng.choice(len(l2_cands), size=n2, replace=False) if n2 else []
    absorbed_l3 = {tuple(l3_by_l2[l2_cands[i]][rng.integers(len(l3_by_l2[l2_cands[i]]))]) for i in idx}

    def relabel(p):
        if p[:2] in absorbed_l2:
            return p[:1]
        if p in absorbed_l3:
            return p[:2]
        return p
    out = full.map(relabel)
    return out


def _zipf_keep(train_paths: pd.Series, spec: DBpediaSpec, rng) -> np.ndarray:
    counts = train_paths.value_counts()
    order = rng.permutation(counts.index.to_numpy())
    n_max = int(counts.max())
    keep_mask = np.zeros(len(train_paths), dtype=bool)
    pos = {p: i for i, p in enumerate(order)}
    target = {p: max(spec.zipf_min_docs, int(round(n_max * (pos[p] + 1) ** (-spec.zipf_alpha))))
              for p in order}
    values = train_paths.to_numpy()          # strings "a > b > c"
    for p in order:
        rows = np.flatnonzero(values == p)
        take = min(len(rows), target[p])
        keep_mask[rng.choice(rows, size=take, replace=False)] = True
    return keep_mask


def build_conditions(raw: pd.DataFrame, spec: DBpediaSpec = DBpediaSpec()) -> Dict[str, pd.DataFrame]:
    rng = np.random.default_rng(spec.seed)
    base_paths = pd.Series([(pretty(a), pretty(b), pretty(c)) for a, b, c in zip(raw.l1, raw.l2, raw.l3)])
    it_paths = _absorb(base_paths, spec, np.random.default_rng(spec.seed + 1))
    is_train = raw["split"].eq("train").to_numpy()
    out = {}
    for name, paths in (("base", base_paths), ("IT", it_paths)):
        df = pd.DataFrame({"text": raw["text"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip(),
                           "paths": [[p] for p in paths], "split": raw["split"].to_numpy()})
        out[name] = df
        keep = np.ones(len(df), dtype=bool)
        tr_idx = np.flatnonzero(is_train)
        k = _zipf_keep(paths[is_train].reset_index(drop=True).map(lambda p: " > ".join(p)), spec,
                       np.random.default_rng(spec.seed + 2))
        keep[tr_idx[~k]] = False
        lt = df.copy()
        lt.loc[~keep, "split"] = "unused"
        out[f"{name}+LT" if name == "IT" else "LT"] = lt
    out = {k: out[k] for k in ("base", "IT", "LT", "IT+LT")}
    return out


def describe_condition(df: pd.DataFrame) -> Dict[str, float]:
    tr = df[df.split == "train"]
    paths = [ps[0] for ps in df["paths"]]
    all_paths = set(paths)
    internal_terminal = {p for p in all_paths if any(len(q) > len(p) and q[:len(p)] == p for q in all_paths)}
    counts = pd.Series([ps[0] for ps in tr["paths"]]).value_counts()
    test = df[df.split == "test"]
    tpaths = [ps[0] for ps in test["paths"]]
    return {
        "n_train": int(len(tr)), "n_val": int((df.split == "val").sum()), "n_test": int(len(test)),
        "n_paths": len(all_paths), "n_internal_terminal_paths": len(internal_terminal),
        "pct_test_docs_internal_terminal": 100 * float(np.mean([p in internal_terminal for p in tpaths])),
        "pct_test_docs_depth1": 100 * float(np.mean([len(p) == 1 for p in tpaths])),
        "train_paths_lt_100_docs": int((counts < 100).sum()),
        "pct_test_docs_on_paths_lt_100_train": 100 * float(np.mean([counts.get(p, 0) < 100 for p in tpaths])),
        "max_train_count": int(counts.max()), "min_train_count": int(counts.min()),
    }
