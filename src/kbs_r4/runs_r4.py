"""Training helpers for Round 4 (built on kbs_r2)."""
from __future__ import annotations

import gc
import glob
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
import torch

from kbs_r2 import models_r2 as MR
from kbs_r2 import train_r2 as TR

# ---------------------------------------------------------------------------
# Presets: F = gated label injection, S = semantic-logit fusion, A = auxiliary loss
# ---------------------------------------------------------------------------
MR.SPH_PRESETS.setdefault("sph_gated_F", dict(label_injection="gated", use_semantic_fusion=False,
                                               use_semantic_loss=False))
MR.SPH_PRESETS.setdefault("sph_gated_FS", dict(label_injection="gated", use_semantic_fusion=True,
                                                use_semantic_loss=False))
VARIANT = {  # preset -> variant name used in file names (same convention as the existing runs)
    "sph_gated_F": "r4_Fgate_F",
    "sph_gated_FS": "r4_Fgate_FS",
    "sph_gated": "rev_Fgate",
    "sph_none": "semantic_path_hmlc_wo_label_semantics",
    "sph_mlp": "semantic_path_hmlc",
    "path_hmlc": "path_hmlc",
}


def find_output_dir(drive_root: str = "/content/drive/MyDrive") -> str:
    """Folder that holds predictions/rev_Fgate__E12__seed13.npz (the existing 12-epoch runs)."""
    hits = glob.glob(f"{drive_root}/**/predictions/rev_Fgate__E12__seed13.npz", recursive=True)
    if not hits:
        raise FileNotFoundError("predictions/rev_Fgate__E12__seed13.npz not found under " + drive_root)
    return str(Path(hits[0]).parents[1])


def count_parameters(model: torch.nn.Module, batch: Optional[dict] = None, device=None) -> Dict[str, int]:
    """Allocated parameters, and ACTIVE parameters = those that receive a gradient from the training
    loss on one batch (modules allocated but switched off, e.g. the semantic head when S and A are
    off, are not counted)."""
    total = sum(p.numel() for p in model.parameters())
    enc = getattr(model, "encoder", None)
    enc_ids = {id(p) for p in enc.parameters()} if enc is not None else set()
    out = {"parameters_allocated": int(total)}
    if batch is not None:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            ids = batch["input_ids"][:4].to(device, dtype=torch.long)
            mask = batch["attention_mask"][:4].to(device, dtype=torch.long)
            o = model(ids, mask)
            loss, _ = model.compute_loss(o, batch["path_ids"][:4].to(device, dtype=torch.long))
            loss.backward()
        act = [p for p in model.parameters() if p.grad is not None]
        out["parameters"] = int(sum(p.numel() for p in act))
        out["head_parameters"] = int(sum(p.numel() for p in act if id(p) not in enc_ids))
        model.zero_grad(set_to_none=True)
    return out


# ---------------------------------------------------------------------------
# Supervised 12-epoch run (kbs_r2.train_run) + cost measurements
# ---------------------------------------------------------------------------
def supervised_run(preset: str, seed: int, state: Dict[str, Any], out_dir: str, local_dir: str,
                   epochs: int = 12, patience: int = 3) -> Dict[str, Any]:
    cfg, tax = state["cfg"], state["tax"]
    run_id = f"{VARIANT[preset]}__E{epochs}__seed{seed}"
    fac = lambda: MR.build_model_r2(preset, seed, tax, cfg, path_counts=state["path_counts_train"],
                                    default_path_class_weights=state["path_class_weights"])
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    m = TR.train_run(run_id, fac, state, seed=seed, epochs=epochs, patience=patience,
                     out_dir=out_dir, local_dir=local_dir, save_val=True,
                     meta={"preset": preset, "experiment": "R4-C2"})
    mp = Path(out_dir) / "tables" / f"metrics__{run_id}.json"
    m = json.loads(mp.read_text())
    if "parameters" not in m:                      # add cost figures once
        model = fac()
        m.update(count_parameters(model))
        if torch.cuda.is_available() and "peak_gpu_mb" not in m:
            m["peak_gpu_mb"] = torch.cuda.max_memory_allocated() / 2**20
        m["train_seconds_per_epoch"] = m["train_seconds"] / max(m.get("best_epoch", epochs), 1)
        mp.write_text(json.dumps(m, ensure_ascii=False, indent=2, default=float))
        del model
    return m


def export_and_profile(preset: str, seed: int, state: Dict[str, Any], out_dir: str, epochs: int = 12,
                       variant: Optional[str] = None, save_actions: bool = True,
                       splits=("val", "test")) -> Dict[str, Any]:
    """From the checkpoint of a finished run: (i) save local EDGE/STOP action logits (val + test) for
    post-hoc STOP calibration, (ii) measure parameters, peak inference memory and test throughput with
    one common procedure for every configuration. Writes tables/cost__<run_id>.json."""
    import time as _t
    from semantic_path_hmlc.training import make_loaders
    cfg, tax = state["cfg"], state["tax"]
    variant = variant or VARIANT[preset]
    run_id = f"{variant}__E{epochs}__seed{seed}"
    cost_path = Path(out_dir) / "tables" / f"cost__{run_id}.json"
    dst = Path(out_dir) / "predictions" / f"actions__{run_id}.npz"
    if cost_path.exists() and (dst.exists() or not save_actions):
        print("SKIP (done):", run_id)
        return json.loads(cost_path.read_text())
    ck = Path(out_dir) / "checkpoints" / f"{run_id}.pt"
    st = torch.load(ck, map_location="cpu", weights_only=False) if ck.exists() else {"stub": True}
    model = MR.build_model_r2(preset, seed, tax, cfg, path_counts=state["path_counts_train"],
                              default_path_class_weights=state["path_class_weights"])
    if "model" in st:
        MR.load_state_dict_report(model, st["model"], cfg.hidden_dim)
        weights = "trained"
    elif save_actions:
        print("no trained weights:", ck.name); return {}
    else:
        print("stub checkpoint:", ck.name, "-> cost on untrained model"); weights = "untrained (cost only)"
    dev, amp = state["device"], state["amp_dtype"]
    model.to(dev).eval()
    if hasattr(model, "initialize_label_features"):
        model.initialize_label_features()
    loaders = make_loaders(cfg, tax, state["df"], state["split_col"], state["dataset_fingerprint"],
                           state["cache_ram"], cfg.encoder_name, seed, state.get("local_cache_root"))
    first = next(iter(loaders["test"]))
    arrays, cost = {}, {"run_id": run_id, "preset": preset, **count_parameters(model, first, dev),
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "weights": weights}
    for name in ("action_parent_ids", "action_child_ids", "stop_action_indices"):
        if hasattr(model, name):
            arrays[name] = getattr(model, name).cpu().numpy()
    if hasattr(model, "path_action_matrix"):
        pam = model.path_action_matrix
        arrays["path_action_matrix"] = (pam.to_dense() if pam.is_sparse else pam).cpu().numpy().astype(np.int8)
    for sp in splits:
        A, Y, R = [], [], []
        if torch.cuda.is_available():
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = _t.perf_counter()
        for b in loaders[sp]:
          with torch.inference_mode():
            ids = b["input_ids"].to(dev, dtype=torch.long)
            mask = b["attention_mask"].to(dev, dtype=torch.long)
            with torch.autocast(device_type=dev.type, dtype=amp, enabled=dev.type == "cuda"):
                out = model(ids, mask)
            if save_actions and "action_logits" in out:
                A.append(out["action_logits"].float().cpu().numpy().astype(np.float16))
            Y.append(b["path_ids"].numpy()); R.append(b["row_ids"].numpy())
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        el = _t.perf_counter() - t0
        n = int(sum(len(y) for y in Y))
        if sp == "test":
            cost.update({"test_documents": n, "test_inference_seconds": el, "articles_per_second": n / el,
                         "peak_inference_gpu_mb": (torch.cuda.max_memory_allocated() / 2**20)
                         if torch.cuda.is_available() else 0.0})
        if A:
            arrays[f"{sp}_action_logits"] = np.concatenate(A)
            arrays[f"{sp}_y"] = np.concatenate(Y); arrays[f"{sp}_row_ids"] = np.concatenate(R)
    if save_actions and any(k.endswith("_action_logits") for k in arrays):
        np.savez_compressed(dst, **arrays)
        print("saved", dst.name)
    mfile = Path(out_dir) / "tables" / f"metrics__{run_id}.json"
    if mfile.exists():
        m = json.loads(mfile.read_text())
        cost["train_seconds"] = m.get("train_seconds"); cost["best_epoch"] = m.get("best_epoch")
        cost["train_gpu"] = m.get("gpu"); cost["peak_train_gpu_mb"] = m.get("peak_gpu_mb")
    cost_path.write_text(json.dumps(cost, indent=2, default=float))
    print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in cost.items()})
    del model, loaders
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return cost


# ---------------------------------------------------------------------------
# Controlled class-holdout run, saved in the ORIGINAL controlled_zs format
# ---------------------------------------------------------------------------
def controlled_run(preset: str, protocol: Dict[str, Any], state: Dict[str, Any], *, seed: int,
                   out_dir: str, local_dir: str, k: int = 0, epochs: int = 5, patience: int = 2,
                   force: bool = False) -> Dict[str, Any]:
    from semantic_path_hmlc.metrics import evaluate_arrays, fit_temperature, scores_to_probabilities
    from semantic_path_hmlc.zero_shot import (add_few_shot_examples, make_frame_loader,
                                              protocol_class_weights, restricted_probabilities)
    from semantic_path_hmlc.common import seed_everything

    cfg, tax, df = state["cfg"], state["tax"], state["df"]
    device, amp = state["device"], state["amp_dtype"]
    split_seed = int(cfg.controlled_split_seed)
    run_id = f"controlled_zs__{VARIANT[preset]}__k{k}__split{split_seed}__seed{seed}"
    out_dir, local_dir = Path(out_dir), Path(local_dir)
    for d in (out_dir / "tables", out_dir / "predictions", local_dir):
        d.mkdir(parents=True, exist_ok=True)
    mpath = out_dir / "tables" / f"metrics__{run_id}.json"
    ppath = out_dir / "predictions" / f"{run_id}.npz"
    if mpath.exists() and ppath.exists() and not force:
        print("SKIP (done):", run_id)
        return json.loads(mpath.read_text())

    train_frame, unseen_eval, shots = add_few_shot_examples(protocol, df, tax, k, seed)
    fp, n = state["dataset_fingerprint"], len(df)
    L = lambda frame, shuffle: make_frame_loader(frame, tax, cfg, cfg.encoder_name, seed, shuffle, fp, n,
                                                 state["cache_ram"])
    loaders = {"train": L(train_frame, True), "val": L(protocol["seen_val"], False)}
    weights = protocol_class_weights(train_frame, tax, cfg)
    seed_everything(seed, cfg.strict_determinism)
    model = MR.build_model_r2(preset, seed, tax, cfg, class_weights=weights).to(device)
    if hasattr(model, "initialize_label_features"):
        model.initialize_label_features()
    t0 = time.perf_counter()
    best_epoch, history, resume_path, _ = TR._fit(run_id, model, loaders, tax, cfg, device, amp,
                                                  epochs=epochs, patience=patience,
                                                  out_dir=out_dir, local_dir=local_dir)
    train_s = time.perf_counter() - t0
    pv = TR.predict_full(model, loaders["val"], device, amp)
    T = fit_temperature(pv["scores"], pv["y"], device, cfg.temperature_max_iter)
    pd_ = TR.predict_full(model, L(protocol["unseen_dev"], False), device, amp)
    ps = TR.predict_full(model, L(protocol["seen_test"], False), device, amp)
    pu = TR.predict_full(model, L(unseen_eval, False), device, amp)
    test_ids = np.asarray(protocol["test_path_ids"], dtype=np.int64)
    p_seen = scores_to_probabilities(ps["scores"], T)
    p_un = scores_to_probabilities(pu["scores"], T)
    p_res = restricted_probabilities(p_un, test_ids)
    seen_m = evaluate_arrays(ps["y"], p_seen, tax)
    gz = evaluate_arrays(pu["y"], p_un, tax, supported_labels=test_ids)
    zs = evaluate_arrays(pu["y"], p_res, tax, supported_labels=test_ids)
    m = {"variant": VARIANT[preset], "preset": preset, "seed": seed, "k_shot": k, "split_seed": split_seed,
         "best_epoch": best_epoch, "temperature": float(T), "train_seconds": train_s,
         "n_seen_test_documents": int(len(ps["y"])), "n_unseen_test_documents": int(len(pu["y"])),
         **{f"seen_{a}": b for a, b in seen_m.items()},
         **{f"unseen_gzsl_{a}": b for a, b in gz.items()},
         **{f"unseen_zsl_{a}": b for a, b in zs.items()}}
    np.savez_compressed(
        local_dir / f"{run_id}.npz",
        # original format (identical keys to the existing controlled_zs files)
        seen_y_true_path_id=ps["y"].astype(np.int64), seen_probs=p_seen.astype(np.float16),
        seen_row_ids=ps["rows"].astype(np.int64),
        unseen_y_true_path_id=pu["y"].astype(np.int64), unseen_probs=p_un.astype(np.float16),
        unseen_restricted_probs=p_res.astype(np.float16), unseen_row_ids=pu["rows"].astype(np.int64),
        heldout_path_ids=test_ids, few_shot_row_ids=np.asarray(shots, dtype=np.int64),
        temperature=np.asarray(T, dtype=np.float32),
        # extra: raw float32 scores, also for seen-val / unseen-dev (calibrated stacking on dev)
        seen_scores=ps["scores"].astype(np.float32), unseen_scores=pu["scores"].astype(np.float32),
        seen_val_scores=pv["scores"].astype(np.float32), seen_val_y=pv["y"].astype(np.int64),
        unseen_dev_scores=pd_["scores"].astype(np.float32), unseen_dev_y=pd_["y"].astype(np.int64),
        dev_path_ids=np.asarray(protocol.get("dev_path_ids", []), dtype=np.int64))
    shutil.copy2(local_dir / f"{run_id}.npz", ppath)
    mpath.write_text(json.dumps(m, ensure_ascii=False, indent=2, default=float))
    resume_path.unlink(missing_ok=True)
    del model, loaders
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print({a: round(b, 4) for a, b in m.items() if a in ("seen_exact_path_accuracy",
          "unseen_zsl_exact_path_accuracy", "unseen_gzsl_exact_path_accuracy")})
    return m
