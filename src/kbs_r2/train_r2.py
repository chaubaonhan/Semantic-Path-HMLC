"""Colab-friendly training loop for Round-2 runs.

Same optimisation as `semantic_path_hmlc.training.train_one` (AdamW with
encoder/head learning rates, 10% warm-up + linear decay, grad clipping 1.0,
bf16/fp16 autocast, checkpoint = best validation hierarchical F1, early-stopping
patience, one validation temperature fitted afterwards), plus:

* configurable epochs / patience (12 / 3 for the revised protocol);
* effective batch 512 on smaller GPUs via gradient accumulation;
* **resume after a Colab disconnect** — full state (model, optimiser, scheduler,
  scaler, history, sampler epoch) is written to Drive after every epoch;
* epoch hook (`model.current_epoch`) for deferred re-weighting (LDAM-DRW);
* validation metrics at the selected epoch stored in the metrics JSON
  (needed for validation-based selection, R2-C8);
* optional saving of node logits (BCE baselines) and of validation scores.
"""
from __future__ import annotations

import gc
import json
import math
import shutil
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup

from semantic_path_hmlc.common import seed_everything, stable_text_hash
from semantic_path_hmlc.config import Config
from semantic_path_hmlc.metrics import evaluate_arrays, fit_temperature, scores_to_probabilities
from semantic_path_hmlc.taxonomy import Taxonomy, compute_path_class_weights
from semantic_path_hmlc.tokenization import dataset_token_fingerprint
from semantic_path_hmlc.training import build_optimizer, make_loaders

try:
    from torch.amp import GradScaler as _GradScaler

    def _make_scaler(enabled):
        return _GradScaler("cuda", enabled=enabled)
except ImportError:  # older torch
    from torch.cuda.amp import GradScaler as _GradScaler

    def _make_scaler(enabled):
        return _GradScaler(enabled=enabled)


# ---------------------------------------------------------------------------
# Device / batch
# ---------------------------------------------------------------------------
def set_effective_batch(cfg: Config, effective: int = 512, max_length: Optional[int] = None) -> None:
    """Keep the effective batch of the paper (512) on any GPU via accumulation."""
    if not torch.cuda.is_available():
        cfg.batch_size, cfg.grad_accum_steps, cfg.eval_batch_size = 16, max(1, effective // 16), 64
        return
    mem = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    L = max_length or cfg.max_length
    scale = 256 / max(L, 1)                      # shorter sequences → bigger micro-batch
    if mem >= 70:
        micro = 512
    elif mem >= 35:
        micro = 256
    elif mem >= 20:
        micro = 64
    else:
        micro = 32
    micro = int(min(effective, max(8, micro * scale)))
    while effective % micro:
        micro -= 1
    cfg.batch_size = micro
    cfg.grad_accum_steps = effective // micro
    cfg.eval_batch_size = min(512, micro * 2)
    import os
    cfg.num_workers = min(8, max(2, (os.cpu_count() or 2) - 1))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"GPU {torch.cuda.get_device_name(0)} {mem:.0f} GB -> micro-batch {micro} x accum "
          f"{cfg.grad_accum_steps} = effective {micro * cfg.grad_accum_steps}")


def get_device_and_amp():
    from semantic_path_hmlc.common import get_device_and_amp_dtype
    return get_device_and_amp_dtype()


# ---------------------------------------------------------------------------
# State construction (generic, used for DBpedia; BN uses prepare_dataset)
# ---------------------------------------------------------------------------
def make_state(cfg: Config, df: pd.DataFrame, split_col: str) -> Dict[str, Any]:
    """df needs columns text, paths (list with one tuple), and `split_col` ∈ {train,val,test,unused}."""
    if "text_hash" not in df:
        df = df.copy()
        df["text_hash"] = df["text"].map(stable_text_hash)
    all_paths = sorted({p for ps in df["paths"] for p in ps})
    tax = Taxonomy(all_paths)
    device, amp_dtype = get_device_and_amp()
    counts, weights = compute_path_class_weights(df[df[split_col] == "train"], tax, cfg)
    return {"cfg": cfg, "df": df, "split_col": split_col, "tax": tax, "device": device,
            "amp_dtype": amp_dtype, "path_counts_train": counts, "path_class_weights": weights,
            "dataset_fingerprint": dataset_token_fingerprint(df), "cache_ram": {},
            "competing_stop_paths": [p for p in tax.paths if tax.children.get(p)]}


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
@torch.inference_mode()
def predict_full(model, loader, device, amp_dtype, want_nodes: bool = False):
    model.eval()
    S, Y, R, NODES = [], [], [], []
    for batch in tqdm(loader, desc="predict", leave=False):
        ids = batch["input_ids"].to(device, dtype=torch.long, non_blocking=True)
        mask = batch["attention_mask"].to(device, dtype=torch.long, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            out = model(ids, mask)
        S.append(out["path_logits"].float().cpu().numpy())
        if want_nodes and "node_logits" in out:
            NODES.append(out["node_logits"].float().cpu().numpy())
        Y.append(batch["path_ids"].numpy().astype(np.int64))
        R.append(batch["row_ids"].numpy())
    res = {"y": np.concatenate(Y), "scores": np.concatenate(S), "rows": np.concatenate(R)}
    if NODES:
        res["node_logits"] = np.concatenate(NODES)
    return res


# ---------------------------------------------------------------------------
# Generic epoch loop with resume
# ---------------------------------------------------------------------------
def _fit(run_id: str, model, loaders: Dict[str, Any], tax: Taxonomy, cfg: Config, device, amp_dtype,
         *, epochs: int, patience: int, out_dir: Path, local_dir: Path, select_on: str = "hierarchical_f1"):
    resume_dir = out_dir / "resume"
    ckpt_dir = out_dir / "checkpoints"
    for d in (resume_dir, ckpt_dir, out_dir / "tables", local_dir):
        d.mkdir(parents=True, exist_ok=True)
    resume_path = resume_dir / f"{run_id}.resume.pt"
    best_path = ckpt_dir / f"{run_id}.pt"
    local_best = local_dir / f"{run_id}.best.pt"

    optimizer, _ = build_optimizer(model, cfg, device)
    steps_per_epoch = math.ceil(len(loaders["train"]) / cfg.grad_accum_steps)
    total = steps_per_epoch * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total * cfg.warmup_ratio), total)
    scaler = _make_scaler(device.type == "cuda" and amp_dtype == torch.float16)
    start_epoch, best, patience_left, history = 1, -1.0, patience, []

    if resume_path.exists():
        st = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        scaler.load_state_dict(st["scaler"])
        start_epoch, best, patience_left, history = st["epoch"] + 1, st["best"], st["patience_left"], st["history"]
        loaders["train"].batch_sampler.epoch = st["epoch"]
        print(f"RESUME {run_id} from epoch {st['epoch']} (best {select_on}={best:.4f})")
        del st
        if patience_left <= 0:
            start_epoch = epochs + 1

    for epoch in range(start_epoch, epochs + 1):
        if hasattr(model, "current_epoch"):
            model.current_epoch = epoch
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = Counter()
        n_batches = len(loaders["train"])
        it = tqdm(loaders["train"], desc=f"{run_id} e{epoch}/{epochs}", dynamic_ncols=True)
        for step, batch in enumerate(it, start=1):
            ids = batch["input_ids"].to(device, dtype=torch.long, non_blocking=True)
            mask = batch["attention_mask"].to(device, dtype=torch.long, non_blocking=True)
            gold = batch["path_ids"].to(device, dtype=torch.long, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                out = model(ids, mask)
                loss, pieces = model.compute_loss(out, gold)
                loss = loss / cfg.grad_accum_steps
            scaler.scale(loss).backward()
            if step % cfg.grad_accum_steps == 0 or step == n_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            running["loss"] += float(loss.detach()) * cfg.grad_accum_steps
            for k, v in pieces.items():
                running[k] += float(v)
            if step % 50 == 0:
                it.set_postfix(loss=f"{running['loss'] / step:.4f}")

        pv = predict_full(model, loaders["val"], device, amp_dtype)
        vm = evaluate_arrays(pv["y"], scores_to_probabilities(pv["scores"]), tax)
        row = {"epoch": epoch, **{f"train_{k}": v / n_batches for k, v in running.items()},
               **{f"val_{k}": v for k, v in vm.items()}}
        history.append(row)
        print({k: round(v, 4) for k, v in row.items() if k in (
            "epoch", "train_loss", "val_exact_path_accuracy", "val_path_macro_f1_supported", "val_hierarchical_f1")})
        if vm[select_on] > best:
            best, patience_left = vm[select_on], patience
            torch.save({"model": model.state_dict(), "epoch": epoch, "config": asdict(cfg)}, local_best)
            shutil.copy2(local_best, best_path)
        else:
            patience_left -= 1
        pd.DataFrame(history).to_csv(out_dir / "tables" / f"history__{run_id}.csv", index=False)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best": best, "patience_left": patience_left, "history": history},
                   local_dir / "resume.tmp")
        shutil.copy2(local_dir / "resume.tmp", resume_path)
        if patience_left <= 0:
            print(f"early stop at epoch {epoch}")
            break

    src = local_best if local_best.exists() else best_path
    st = torch.load(src, map_location=device, weights_only=False)
    model.load_state_dict(st["model"])
    del optimizer, scheduler, scaler
    return int(st["epoch"]), history, resume_path, best_path


def _val_row(history, best_epoch):
    for r in history:
        if r["epoch"] == best_epoch:
            return {k: v for k, v in r.items() if k.startswith("val_")}
    return {}


def train_run(run_id: str, model_factory: Callable[[], torch.nn.Module], state: Dict[str, Any], *,
              seed: int, epochs: int = 12, patience: int = 3, out_dir, local_dir,
              save_val: bool = False, save_nodes: bool = False, force: bool = False,
              meta: Optional[dict] = None) -> Dict[str, Any]:
    """Train one run on the primary split of `state` and score the test split."""
    cfg, tax, df = state["cfg"], state["tax"], state["df"]
    device, amp_dtype = state["device"], state["amp_dtype"]
    out_dir, local_dir = Path(out_dir), Path(local_dir)
    metrics_path = out_dir / "tables" / f"metrics__{run_id}.json"
    pred_path = out_dir / "predictions" / f"{run_id}.npz"
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    if metrics_path.exists() and pred_path.exists() and not force:
        print(f"SKIP (done): {run_id}")
        return json.loads(metrics_path.read_text())

    loaders = make_loaders(cfg, tax, df, state["split_col"], state["dataset_fingerprint"],
                           state["cache_ram"], cfg.encoder_name, seed,
                           state.get("local_cache_root"))
    seed_everything(seed, cfg.strict_determinism)
    model = model_factory().to(device)
    if hasattr(model, "initialize_label_features"):
        model.initialize_label_features()
    t0 = time.perf_counter()
    best_epoch, history, resume_path, best_path = _fit(
        run_id, model, loaders, tax, cfg, device, amp_dtype, epochs=epochs, patience=patience,
        out_dir=out_dir, local_dir=local_dir)
    train_s = time.perf_counter() - t0

    pv = predict_full(model, loaders["val"], device, amp_dtype)
    T = fit_temperature(pv["scores"], pv["y"], device, cfg.temperature_max_iter) \
        if getattr(model, "use_calibration", True) else 1.0
    val_cal = evaluate_arrays(pv["y"], scores_to_probabilities(pv["scores"], T), tax)
    pt = predict_full(model, loaders["test"], device, amp_dtype, want_nodes=save_nodes)
    p_test = scores_to_probabilities(pt["scores"], T)
    m = evaluate_arrays(pt["y"], p_test, tax)
    m.update({"run_id": run_id, "seed": seed, "best_epoch": best_epoch, "epochs_budget": epochs,
              "patience": patience, "temperature": float(T), "train_seconds": train_s,
              "effective_batch": cfg.batch_size * cfg.grad_accum_steps,
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
              **{f"selected_{k}": v for k, v in _val_row(history, best_epoch).items()},
              **{f"val_calibrated_{k}": v for k, v in val_cal.items()},
              **(meta or {})})
    arrays = dict(y_true_path_id=pt["y"].astype(np.int64), raw_path_scores=pt["scores"].astype(np.float16),
                  probs=p_test.astype(np.float16), row_ids=pt["rows"].astype(np.int64),
                  predicted_path_id=p_test.argmax(1).astype(np.int64),
                  temperature=np.asarray(T, dtype=np.float32))
    if "node_logits" in pt:
        arrays["node_logits"] = pt["node_logits"].astype(np.float16)
    np.savez_compressed(local_dir / f"{run_id}.npz", **arrays)
    shutil.copy2(local_dir / f"{run_id}.npz", pred_path)
    if save_val:
        np.savez_compressed(out_dir / "predictions" / f"val__{run_id}.npz",
                            y_true_path_id=pv["y"], raw_path_scores=pv["scores"].astype(np.float16),
                            row_ids=pv["rows"], temperature=np.asarray(T, dtype=np.float32))
    metrics_path.write_text(json.dumps(m, ensure_ascii=False, indent=2, default=float))
    resume_path.unlink(missing_ok=True)
    del model, loaders
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print({k: round(m[k], 4) for k in ("exact_path_accuracy", "path_macro_f1_supported", "hierarchical_f1")})
    return m


# ---------------------------------------------------------------------------
# Controlled class-holdout runs (R2-C4): saves raw scores for every pool
# ---------------------------------------------------------------------------
def train_controlled_run(run_id: str, model_factory: Callable[[torch.Tensor], torch.nn.Module],
                         protocol: Dict[str, Any], state: Dict[str, Any], *, seed: int, k: int = 0,
                         epochs: int = 5, patience: int = 2, out_dir, local_dir,
                         force: bool = False) -> Dict[str, Any]:
    from semantic_path_hmlc.zero_shot import (add_few_shot_examples, make_frame_loader,
                                              protocol_class_weights, restricted_probabilities)
    from . import stats_r2 as SR

    cfg, tax, df = state["cfg"], state["tax"], state["df"]
    device, amp_dtype = state["device"], state["amp_dtype"]
    out_dir, local_dir = Path(out_dir), Path(local_dir)
    metrics_path = out_dir / "tables" / f"metrics__{run_id}.json"
    pred_path = out_dir / "predictions" / f"{run_id}.npz"
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    if metrics_path.exists() and pred_path.exists() and not force:
        print(f"SKIP (done): {run_id}")
        return json.loads(metrics_path.read_text())

    train_frame, unseen_eval, shots = add_few_shot_examples(protocol, df, tax, k, seed)
    fp, n = state["dataset_fingerprint"], len(df)

    def L(frame, shuffle):
        return make_frame_loader(frame, tax, cfg, cfg.encoder_name, seed, shuffle, fp, n, state["cache_ram"])

    loaders = {"train": L(train_frame, True), "val": L(protocol["seen_val"], False)}
    weights = protocol_class_weights(train_frame, tax, cfg)
    seed_everything(seed, cfg.strict_determinism)
    model = model_factory(weights).to(device)
    if hasattr(model, "initialize_label_features"):
        model.initialize_label_features()
    t0 = time.perf_counter()
    best_epoch, history, resume_path, _ = _fit(run_id, model, loaders, tax, cfg, device, amp_dtype,
                                               epochs=epochs, patience=patience, out_dir=out_dir,
                                               local_dir=local_dir)
    train_s = time.perf_counter() - t0
    pv = predict_full(model, loaders["val"], device, amp_dtype)
    T = fit_temperature(pv["scores"], pv["y"], device, cfg.temperature_max_iter)
    pools = {"seen_val": pv,
             "unseen_dev": predict_full(model, L(protocol["unseen_dev"], False), device, amp_dtype),
             "seen_test": predict_full(model, L(protocol["seen_test"], False), device, amp_dtype),
             "unseen_test": predict_full(model, L(unseen_eval, False), device, amp_dtype)}
    seen_paths = (weights > 0).cpu().numpy()
    test_ids = protocol["test_path_ids"]
    p_seen = scores_to_probabilities(pools["seen_test"]["scores"], T)
    p_un = scores_to_probabilities(pools["unseen_test"]["scores"], T)
    seen_m = evaluate_arrays(pools["seen_test"]["y"], p_seen, tax)
    gz = evaluate_arrays(pools["unseen_test"]["y"], p_un, tax, supported_labels=test_ids)
    zs = evaluate_arrays(pools["unseen_test"]["y"], restricted_probabilities(p_un, test_ids), tax,
                         supported_labels=test_ids)
    sc = {k2: (v["scores"] / T, v["y"]) for k2, v in pools.items()}
    cal = SR.calibrated_stacking(sc["seen_val"], sc["unseen_dev"], sc["seen_test"], sc["unseen_test"], seen_paths)
    au = SR.ausuc(*sc["seen_test"], *sc["unseen_test"], seen_paths)
    margin = SR.true_minus_best_seen(pools["unseen_test"]["scores"], pools["unseen_test"]["y"], seen_paths)
    H = 2 * seen_m["exact_path_accuracy"] * gz["exact_path_accuracy"] / max(
        seen_m["exact_path_accuracy"] + gz["exact_path_accuracy"], 1e-12)
    m = {"run_id": run_id, "seed": seed, "k_shot": k, "protocol_seed": cfg.controlled_split_seed,
         "best_epoch": best_epoch, "temperature": float(T), "train_seconds": train_s,
         "seen_exact_path_accuracy": seen_m["exact_path_accuracy"],
         "unseen_gzsl_exact_path_accuracy": gz["exact_path_accuracy"],
         "raw_H": float(H),
         "unseen_zsl_exact_path_accuracy": zs["exact_path_accuracy"],
         "unseen_zsl_path_macro_f1_supported": zs["path_macro_f1_supported"],
         "ausuc": au["ausuc"], **cal,
         "median_true_minus_best_seen_raw": float(np.median(margin))}
    np.savez_compressed(local_dir / f"{run_id}.npz",
                        **{f"{k2}_scores": v["scores"].astype(np.float32) for k2, v in pools.items() if k2 != "seen_val"},
                        **{f"{k2}_y": v["y"] for k2, v in pools.items()},
                        seen_paths=seen_paths, test_path_ids=test_ids, temperature=np.float32(T))
    shutil.copy2(local_dir / f"{run_id}.npz", pred_path)
    metrics_path.write_text(json.dumps(m, indent=2, default=float))
    resume_path.unlink(missing_ok=True)
    del model, loaders, pools
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print({k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in m.items()})
    return m
