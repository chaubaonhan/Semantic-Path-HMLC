"""Round 4, Reviewer #4 Concern 4: new GPU experiments.

E12  same-code reruns of MLP fusion and the label-free model in the controlled protocol
     (identical code, splits, seeds and epochs as the Round-4 gated runs of phase A), saving
     validation / held-out-dev scores so post-hoc calibration (E13) can be fitted on dev only.
E14  strict insertion: the held-out paths (dev and test) are REMOVED from the taxonomy used
     in training (no node, no name, no STOP action, no graph edge, no documents). After
     training, the full taxonomy is rebuilt, the trained shared parameters are copied, the
     label features of all nodes are encoded with the frozen pretrained encoder, and the
     ID embedding of each inserted node is initialised from its nearest trained ancestor
     ("parent") or with zeros ("zero"). Both initialisations are evaluated from the same
     checkpoint; the choice between them is made on held-out DEV paths only.
E15  temporal emergence: train 2019-2024, validation 2025, test 2026. The training taxonomy
     contains only the paths observed in 2019-2024; paths first observed later are inserted
     at inference exactly as in E14. Seen-path and new-path documents of 2026 are evaluated
     in the full output space (GZSL) and new paths also in the restricted space (ZSL).

Every run writes the same npz keys as kbs_r4.runs_r4.controlled_run, so the existing
zero-shot analysis code applies unchanged.
"""
from __future__ import annotations

import gc
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
import torch

from kbs_r2 import models_r2 as MR
from kbs_r2 import train_r2 as TR

STRICT_VARIANT = {"sph_gated_FS": "r4s_FS", "sph_mlp": "r4s_mlp", "sph_none": "r4s_free"}
TEMPORAL_VARIANT = {"sph_gated_FS": "r4t_FS", "sph_mlp": "r4t_mlp", "sph_none": "r4t_free"}
E12_VARIANT = {"sph_mlp": "r4_mlp", "sph_none": "r4_free"}
INITS = ("parent", "zero")


def pruned_taxonomy(tax, keep_paths: Iterable):
    from semantic_path_hmlc.taxonomy import Taxonomy
    return Taxonomy(sorted(set(keep_paths), key=lambda x: (len(x), x)))


def _nearest_known(node, known):
    while node not in known:
        node = node[:-1]
    return node  # the root () is always known


@torch.no_grad()
def insert_into_full(trained, preset: str, seed: int, train_tax, full_tax, cfg, init: str, device):
    """Build a model on the full taxonomy and copy every trained parameter into it."""
    assert init in INITS, init
    full = MR.build_model_r2(preset, seed, full_tax, cfg).to(device)
    if hasattr(full, "initialize_label_features"):
        full.initialize_label_features()          # frozen PRETRAINED encoder (weights not loaded yet)
    label_diff = None
    if hasattr(trained, "raw_label_features") and bool(getattr(trained, "use_label_semantics", False)):
        rows_full = [full_tax.node_to_id[n] for n in train_tax.nodes]
        a = full.raw_label_features[rows_full].float()
        b = trained.raw_label_features.float()
        label_diff = float((a - b).abs().max())
    src = dict(trained.named_parameters())
    own = dict(full.named_parameters())
    new_state = {}
    for name, p in own.items():
        v = src[name].detach()
        if name == "tree_encoder.embedding.weight":
            w = torch.zeros_like(p)
            for i, node in enumerate(full_tax.nodes):
                if node in train_tax.node_to_id:
                    w[i] = v[train_tax.node_to_id[node]]
                elif init == "parent":
                    w[i] = v[train_tax.node_to_id[_nearest_known(node, train_tax.node_to_id)]]
            new_state[name] = w
        elif name == "edge_bias":
            w = torch.zeros_like(p)
            index = {a: i for i, a in enumerate(train_tax.actions)}
            for i, a in enumerate(full_tax.actions):
                if a in index:
                    w[i] = v[index[a]]
            new_state[name] = w
        elif name.startswith("per_stop_head."):
            # Unused by the shared-STOP models evaluated here; keep rows of known STOP actions.
            src_stop = [train_tax.actions[int(i)][1] for i in trained.stop_action_indices.tolist()]
            pos = {parent: i for i, parent in enumerate(src_stop)}
            dst_stop = [full_tax.actions[int(i)][1] for i in full.stop_action_indices.tolist()]
            w = torch.zeros_like(p)
            for i, parent in enumerate(dst_stop):
                if parent in pos:
                    w[i] = v[pos[parent]]
            new_state[name] = w
        else:
            if v.shape != p.shape:
                raise RuntimeError(f"shape mismatch for shared parameter {name}: {tuple(v.shape)} vs {tuple(p.shape)}")
            new_state[name] = v
    missing, unexpected = full.load_state_dict(new_state, strict=False)
    not_loaded = [k for k in own if k not in new_state]
    if not_loaded or unexpected:
        raise RuntimeError(f"parameter transfer incomplete: {not_loaded} {unexpected}")
    n_new_nodes = sum(n not in train_tax.node_to_id for n in full_tax.nodes)
    n_new_actions = sum(a not in set(train_tax.actions) for a in full_tax.actions)
    full.eval()
    return full, {"label_feature_max_abs_diff": label_diff, "inserted_nodes": int(n_new_nodes),
                  "inserted_actions": int(n_new_actions)}


def _subsample(frame, n, seed=0):
    return frame if n is None or len(frame) <= n else frame.sample(n=n, random_state=seed).sort_index()


def _train_on_taxonomy(run_id, preset, seed, train_frame, val_frame, train_tax, state, out_dir, local_dir,
                       epochs, patience):
    from semantic_path_hmlc.zero_shot import make_frame_loader, protocol_class_weights
    from semantic_path_hmlc.common import seed_everything
    cfg, df = state["cfg"], state["df"]
    device, amp = state["device"], state["amp_dtype"]
    missing = {ps[0] for ps in train_frame["paths"]} - set(train_tax.paths)
    missing |= {ps[0] for ps in val_frame["paths"]} - set(train_tax.paths)
    if missing:
        raise RuntimeError(f"{run_id}: {len(missing)} training/validation paths are outside the training taxonomy")
    fp, n = state["dataset_fingerprint"], len(df)
    L = lambda frame, shuffle: make_frame_loader(frame, train_tax, cfg, cfg.encoder_name, seed, shuffle, fp, n,
                                                 state["cache_ram"])
    loaders = {"train": L(train_frame, True), "val": L(val_frame, False)}
    weights = protocol_class_weights(train_frame, train_tax, cfg)
    seed_everything(seed, cfg.strict_determinism)
    model = MR.build_model_r2(preset, seed, train_tax, cfg, class_weights=weights).to(device)
    if hasattr(model, "initialize_label_features"):
        model.initialize_label_features()
    t0 = time.perf_counter()
    best_epoch, history, resume_path, best_path = TR._fit(run_id, model, loaders, train_tax, cfg, device, amp,
                                                          epochs=epochs, patience=patience,
                                                          out_dir=out_dir, local_dir=local_dir)
    train_s = time.perf_counter() - t0
    del loaders
    return model, best_epoch, train_s, resume_path


def _evaluate_and_save(model, full_tax, frames: Dict[str, Any], dev_ids, test_ids, state, seed, out_npz: Path,
                       local_dir: Path, extra: Dict[str, Any], metrics_path: Path):
    from semantic_path_hmlc.metrics import evaluate_arrays, fit_temperature, scores_to_probabilities
    from semantic_path_hmlc.zero_shot import make_frame_loader, restricted_probabilities
    cfg, df = state["cfg"], state["df"]
    device, amp = state["device"], state["amp_dtype"]
    fp, n = state["dataset_fingerprint"], len(df)
    L = lambda frame: make_frame_loader(frame, full_tax, cfg, cfg.encoder_name, seed, False, fp, n, state["cache_ram"])
    pv = TR.predict_full(model, L(frames["seen_val"]), device, amp)
    T = fit_temperature(pv["scores"], pv["y"], device, cfg.temperature_max_iter)
    pd_ = TR.predict_full(model, L(frames["unseen_dev"]), device, amp) if len(frames["unseen_dev"]) else None
    ps = TR.predict_full(model, L(frames["seen_test"]), device, amp)
    pu = TR.predict_full(model, L(frames["unseen_test"]), device, amp)
    test_ids = np.asarray(test_ids, dtype=np.int64)
    p_seen = scores_to_probabilities(ps["scores"], T)
    p_un = scores_to_probabilities(pu["scores"], T)
    p_res = restricted_probabilities(p_un, test_ids)
    seen_m = evaluate_arrays(ps["y"], p_seen, full_tax)
    gz = evaluate_arrays(pu["y"], p_un, full_tax, supported_labels=test_ids)
    zs = evaluate_arrays(pu["y"], p_res, full_tax, supported_labels=test_ids)
    m = {**extra, "seed": seed, "temperature": float(T),
         "n_seen_test_documents": int(len(ps["y"])), "n_unseen_test_documents": int(len(pu["y"])),
         "n_unseen_test_paths": int(len(test_ids)), "n_unseen_dev_paths": int(len(dev_ids)),
         **{f"seen_{a}": b for a, b in seen_m.items()},
         **{f"unseen_gzsl_{a}": b for a, b in gz.items()},
         **{f"unseen_zsl_{a}": b for a, b in zs.items()}}
    empty_f = np.zeros((0, len(full_tax.paths)), dtype=np.float32)
    local_npz = local_dir / out_npz.name
    np.savez_compressed(
        local_npz,
        seen_y_true_path_id=ps["y"].astype(np.int64), seen_probs=p_seen.astype(np.float16),
        seen_row_ids=ps["rows"].astype(np.int64),
        unseen_y_true_path_id=pu["y"].astype(np.int64), unseen_probs=p_un.astype(np.float16),
        unseen_restricted_probs=p_res.astype(np.float16), unseen_row_ids=pu["rows"].astype(np.int64),
        heldout_path_ids=test_ids, few_shot_row_ids=np.zeros(0, dtype=np.int64),
        temperature=np.asarray(T, dtype=np.float32),
        seen_scores=ps["scores"].astype(np.float32), unseen_scores=pu["scores"].astype(np.float32),
        seen_val_scores=pv["scores"].astype(np.float32), seen_val_y=pv["y"].astype(np.int64),
        unseen_dev_scores=(pd_["scores"].astype(np.float32) if pd_ else empty_f),
        unseen_dev_y=(pd_["y"].astype(np.int64) if pd_ else np.zeros(0, dtype=np.int64)),
        dev_path_ids=np.asarray(dev_ids, dtype=np.int64))
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(local_npz, out_npz)
    local_npz.unlink(missing_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(m, ensure_ascii=False, indent=2, default=float))
    print({a: round(b, 4) for a, b in m.items() if a in (
        "seen_exact_path_accuracy", "unseen_zsl_exact_path_accuracy", "unseen_gzsl_exact_path_accuracy")}, flush=True)
    return m


def _insert_and_evaluate(model, preset, seed, train_tax, state, frames, dev_ids, test_ids, run_base, variant,
                         out_dir, local_dir, extra):
    for init in INITS:
        name = run_base.format(variant=f"{variant}_{init}")
        npz = out_dir / "predictions" / f"{name}.npz"
        mp = out_dir / "tables" / f"metrics__{name}.json"
        if npz.exists() and mp.exists():
            print("SKIP (done):", name, flush=True)
            continue
        full, info = insert_into_full(model, preset, seed, train_tax, state["tax"], state["cfg"], init,
                                      state["device"])
        _evaluate_and_save(full, state["tax"], frames, dev_ids, test_ids, state, seed, npz, local_dir,
                           {**extra, **info, "variant": f"{variant}_{init}", "init": init}, mp)
        del full
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None


def _done(out_dir: Path, run_base: str, variant: str) -> bool:
    return all((out_dir / "predictions" / f"{run_base.format(variant=f'{variant}_{i}')}.npz").exists()
               for i in INITS)


def _cleanup(out_dir: Path, local_dir: Path, run_id: str, resume_path: Optional[Path]):
    if resume_path is not None:
        Path(resume_path).unlink(missing_ok=True)
    for p in (local_dir / f"{run_id}.best.pt", local_dir / "resume.tmp"):
        p.unlink(missing_ok=True)


def strict_run(preset: str, protocol: Dict[str, Any], state: Dict[str, Any], *, seed: int, out_dir: str,
               local_dir: str, epochs: int = 5, patience: int = 2, smoke: bool = False) -> None:
    """E14: one training run on the pruned taxonomy, evaluated with both insertion inits."""
    cfg, tax = state["cfg"], state["tax"]
    out_dir, local_dir = Path(out_dir), Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    split = int(cfg.controlled_split_seed)
    variant = STRICT_VARIANT[preset]
    run_base = f"controlled_zs__{{variant}}__k0__split{split}__seed{seed}"
    run_id = run_base.format(variant=variant)
    if _done(out_dir, run_base, variant):
        print("SKIP (done):", run_id, flush=True)
        return
    dev_ids = np.asarray(protocol["dev_path_ids"], dtype=np.int64)
    test_ids = np.asarray(protocol["test_path_ids"], dtype=np.int64)
    removed = {tax.paths[int(i)] for i in np.concatenate([dev_ids, test_ids])}
    train_tax = pruned_taxonomy(tax, [p for p in tax.paths if p not in removed])
    sub = 4000 if smoke else None
    frames = {"seen_val": _subsample(protocol["seen_val"], 600 if smoke else None),
              "unseen_dev": _subsample(protocol["unseen_dev"], 400 if smoke else None),
              "seen_test": _subsample(protocol["seen_test"], 600 if smoke else None),
              "unseen_test": _subsample(protocol["unseen_test"], 400 if smoke else None)}
    model, best_epoch, train_s, resume_path = _train_on_taxonomy(
        run_id, preset, seed, _subsample(protocol["train"], sub), frames["seen_val"], train_tax, state,
        out_dir, local_dir, epochs, patience)
    extra = {"experiment": "E14_strict_insertion", "preset": preset, "split_seed": split, "k_shot": 0,
             "best_epoch": best_epoch, "train_seconds": train_s, "train_paths": len(train_tax.paths),
             "train_nodes": len(train_tax.nodes), "full_paths": len(tax.paths), "removed_paths": len(removed),
             "protocol_fingerprint": protocol["fingerprint"], "smoke": smoke}
    _insert_and_evaluate(model, preset, seed, train_tax, state, frames, dev_ids, test_ids, run_base, variant,
                         out_dir, local_dir, extra)
    _cleanup(out_dir, local_dir, run_id, resume_path)
    del model
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


def temporal_protocol(state: Dict[str, Any]) -> Dict[str, Any]:
    df, tax = state["df"], state["tax"]
    sc = df["split_temporal"]
    if not {"train", "val", "test"}.issubset(set(sc)):
        raise RuntimeError(f"temporal split unavailable: {sc.value_counts().to_dict()}")
    first = df["paths"].map(lambda ps: ps[0])
    train_paths = set(first[sc.eq("train")])
    known = first.isin(train_paths)
    pid = first.map(tax.path_to_id).to_numpy()
    out = {
        "train": df.loc[sc.eq("train")].copy(),
        "seen_val": df.loc[sc.eq("val") & known].copy(),
        "unseen_dev": df.loc[sc.eq("val") & ~known].copy(),
        "seen_test": df.loc[sc.eq("test") & known].copy(),
        "unseen_test": df.loc[sc.eq("test") & ~known].copy(),
        "train_paths": train_paths,
    }
    out["dev_path_ids"] = np.unique(pid[(sc.eq("val") & ~known).to_numpy()])
    out["test_path_ids"] = np.unique(pid[(sc.eq("test") & ~known).to_numpy()])
    print({k: len(v) for k, v in out.items() if hasattr(v, "__len__")}, flush=True)
    return out


def temporal_run(preset: str, protocol: Dict[str, Any], state: Dict[str, Any], *, seed: int, out_dir: str,
                 local_dir: str, epochs: int = 5, patience: int = 2, smoke: bool = False) -> None:
    """E15: train on 2019-2024 with the 2019-2024 taxonomy, insert later paths, test on 2026."""
    tax = state["tax"]
    out_dir, local_dir = Path(out_dir), Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    variant = TEMPORAL_VARIANT[preset]
    run_base = f"temporal__{{variant}}__seed{seed}"
    run_id = run_base.format(variant=variant)
    if _done(out_dir, run_base, variant):
        print("SKIP (done):", run_id, flush=True)
        return
    train_tax = pruned_taxonomy(tax, protocol["train_paths"])
    frames = {k: _subsample(protocol[k], (600 if "seen" in k else 400) if smoke else None)
              for k in ("seen_val", "unseen_dev", "seen_test", "unseen_test")}
    model, best_epoch, train_s, resume_path = _train_on_taxonomy(
        run_id, preset, seed, _subsample(protocol["train"], 4000 if smoke else None), frames["seen_val"],
        train_tax, state, out_dir, local_dir, epochs, patience)
    extra = {"experiment": "E15_temporal", "preset": preset, "best_epoch": best_epoch, "train_seconds": train_s,
             "train_years": "2019-2024", "val_year": 2025, "test_year": 2026,
             "train_paths": len(train_tax.paths), "full_paths": len(tax.paths), "smoke": smoke}
    _insert_and_evaluate(model, preset, seed, train_tax, state, frames, protocol["dev_path_ids"],
                         protocol["test_path_ids"], run_base, variant, out_dir, local_dir, extra)
    _cleanup(out_dir, local_dir, run_id, resume_path)
    del model
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


# ---------------------------------------------------------------------------
# Job lists (fixed before any result is seen)
# ---------------------------------------------------------------------------
MAIN_RUNS = ((3107, 13), (3107, 21), (3107, 42), (4219, 13), (5323, 13))   # prereg.ZS_RUNS
JOBS = {
    # A100: E14 strict insertion, all three configurations on the five pre-registered runs
    # (rebalanced 2026-12-04 08:40 UTC after measuring speed: split 5323 moved to B; no result seen)
    "A": [("E14", pr, split, seed) for split, seed in MAIN_RUNS if split != 5323
          for pr in ("sph_gated_FS", "sph_mlp", "sph_none")],
    "B0x": [("E14", "sph_gated_FS", 5323, 13), ("E14", "sph_none", 5323, 13)],
    "B1x": [("E14", "sph_mlp", 5323, 13)],
    # single-job queues used to rebalance the last split-5323 E14 runs (same jobs as B0x)
    "X_FS": [("E14", "sph_gated_FS", 5323, 13)],
    "X_free": [("E14", "sph_none", 5323, 13)],
    # RTX 4090 #0 / #1: E12 same-code reruns first, then E15
    "B0": [("E12", "sph_mlp", split, seed) for split, seed in MAIN_RUNS]
          + [("E15", "sph_gated_FS", None, s) for s in (13, 21, 42)] + [("E15", "sph_none", None, 13)],
    "B1": [("E12", "sph_none", split, seed) for split, seed in MAIN_RUNS]
          + [("E15", "sph_mlp", None, s) for s in (13, 21, 42)] + [("E15", "sph_none", None, s) for s in (21, 42)],
}
