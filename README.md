# Semantic Path-HMLC

> **Title:** Semantic Path-HMLC: Complete-Path Decoding with Gated Label Semantics for Long-Tail Single-Path Hierarchical Text Classification
>
> **Authors:** Bao Nhan Chau¹, Phuoc Tran² (corresponding author)
> ¹ Faculty of Information Technology, Ton Duc Thang University, Ho Chi Minh City, Vietnam
> ² Natural Language Processing and Knowledge Discovery Research Group, Faculty of Information Technology, Ton Duc Thang University, Ho Chi Minh City, Vietnam
>
> **Status:** Under review. Details will be added once the paper is accepted.

**Citation** (to be updated on acceptance):
```bibtex
@unpublished{chau_semantic_path_hmlc,
  title  = {Semantic Path-HMLC: Complete-Path Decoding with Gated Label Semantics for Long-Tail Single-Path Hierarchical Text Classification},
  author = {Chau, Bao Nhan and Tran, Phuoc},
  note   = {Manuscript under review},
  year   = {2026},
  url    = {https://github.com/chaubaonhan/Semantic-Path-HMLC}
}
```

---

## What this repository is

This repository is a cleaned, general-purpose extraction of the code used to
produce the results reported in the paper above. It has three layers:

| Layer | Location | Used for |
|---|---|---|
| Core pipeline (original submission) | `src/semantic_path_hmlc/`, `scripts/01`–`07` | data audit, split, taxonomy, models, training, metrics, encoder grid |
| Revision code, rounds 2–3 | `src/kbs_r2/` | switchable F/S/A model (`SPHR2`), gated injection, STOP forms, resumable training, statistics, DBpedia variants |
| Revision code, round 4 | `src/kbs_r4/`, `scripts/run_revision_r4.py`, `prereg/` | round-4 configurations, HPT port, 2 × 2 design, STOP bias, unseen-path protocols E12–E16b |

The core pipeline was reorganized from the
original research notebooks into an installable package plus a sequence of
CLI scripts, one per paper section, so the pipeline can be inspected, re-run,
and adapted without Google Colab or Google Drive. The revision packages
(`kbs_r2`, `kbs_r4`) are the code that produced the revision results, copied
unchanged; they build on `semantic_path_hmlc` and do not modify it.

**What changed relative to the research notebooks:** only execution
plumbing -- Colab/Drive mounting is gone, hardcoded personal filesystem paths
became configurable (CLI flags / environment variables), and the code is
split into modules. **What did not change:** every model architecture, loss
function, hyperparameter default, random seed, split procedure, evaluation
metric, and ablation switch. See [`src/semantic_path_hmlc`](src/semantic_path_hmlc)
docstrings for the paper section each module implements (section numbers in
the core package refer to the original submission).

**What this repository does *not* include:** the underlying news corpus
(434,478 VnExpress articles), any trained model checkpoint, or any
prediction/output file produced by running the pipeline. See
[Data availability](#data-availability) below.

## Repository structure

```
src/semantic_path_hmlc/
  config.py              Config dataclass (paths, hyperparameters, seeds, variant lists)
  common.py               seeding, device/AMP setup, small text utilities
  data.py                 schema resolution + taxonomy-path parsing (Sec. "Problem Formulation")
  audit.py                single-path task audit + assertion (Sec. 3.1)
  splits.py                leakage-safe grouped/stratified train-val-test split (Sec. 5.3)
  taxonomy.py              Taxonomy graph + action factorization + class weights (Sec. 3.2-3.3)
  tokenization.py          token-cache build (offline) and load (train-time), datasets/samplers
  models.py                Flat, Hierarchical-Softmax/Path-HMLC, Label-Semantic, Semantic Path-HMLC (Sec. 4)
  metrics.py               exact/macro-F1/hierarchical-F1/calibration metrics (Sec. 5.5)
  training.py              model construction, loaders, the single-run training loop (Sec. 5, Alg. 1-2)
  tables.py                mean±SD tables, subgroup/seen-unseen tables, paired bootstrap (Sec. 6.1-6.4)
  zero_shot.py             controlled known-taxonomy zero/few-shot protocol (Sec. 5.6, 6.5)
  encoder_robustness.py    five-encoder robustness grid (Sec. 6.6)
  evidence.py              machine-readable evidence-package export
  qualitative.py           qualitative example / error-analysis tables (Sec. 7.1)
  packaging.py             bundle tables/predictions/audit into one zip

scripts/
  01_tokenize_cache.py                Phase 01: build token caches (run once, per encoder)
  02_run_core_and_ablations.py        Phase 02: train 5 core variants + 5 ablations x 3 seeds
  03_build_tables.py                  Phase 03: subgroup/seen-unseen/calibration/bootstrap tables
  04_zero_shot_few_shot.py            Phase 04: controlled zero-example + few-shot evaluation
  05_encoder_robustness.py            Phase 05: 5-encoder robustness grid
  06_export_evidence_and_qualitative.py  Phase 06: evidence package + qualitative tables
  07_package_results.py               Phase 07: zip everything (excluding checkpoints)

src/kbs_r2/                Revision rounds 2-3 (KBS)
  settings.py              shared paths and file-name patterns (env KBS_DRIVE_ROOT)
  colab.py                 loads BN_VNNews1072 exactly as the core pipeline does; taxonomy metadata cache
  models_r2.py             SPHR2: switches F (label features into node states), S (semantic-logit fusion),
                           A (auxiliary loss); label injection none/mlp/gated; STOP mlp/bilinear/per-terminal;
                           long-tail losses; BERT-BCE node baseline
  train_r2.py              resumable training loop, effective batch 512 by gradient accumulation
  stats_r2.py              fixed-label macro-F1, paired randomization tests + Holm, hierarchical bootstrap,
                           power analysis, GZSL curves / calibrated stacking / AUSUC, node-level decoding
  dbpedia.py               controlled single-path DBpedia variants (internal terminals x long tail)

src/kbs_r4/                Revision round 4 (Reviewer #4)
  prereg.py                margins and decision rule for the final configuration (fixed before the runs)
  runs_r4.py               presets sph_gated_F / sph_gated_FS, supervised and controlled unseen-path runs
  stats_r4.py              TOST equivalence / non-inferiority, cost table, configuration decision   (Concern 2)
  zs_tests.py              paired tests for unseen-path runs (restricted accuracy, AUSUC)          (Concerns 2, 4)
  hpt.py                   HPT (Wang et al., 2022) port into the shared pipeline                     (Concern 3)
  runs_c3.py               2 x 2 architecture x weighting runs, HPT on BN_VNNews1072 and WOS-46985   (Concern 3)
  stop_diag.py             internal-terminal error profile, post-hoc STOP bias chosen on validation  (Concern 3)
  posthoc_la.py            post-hoc logit adjustment applied identically to every model              (Concern 3)
  c3_final_fs.py           Concern-3 rows for the final F+S configuration (CPU)
  prereg_c4.py             rules for E12-E15, written before any result                             (Concern 4)
  c4_runs.py               E12 same-code reruns, E14 strict node insertion, E15 temporal split      (Concern 4)
  c4_analysis.py           E12-E15 analysis incl. E13 dev-only calibration (CPU)                    (Concern 4)
  prereg_c4_knobs*.py      rules for the post-hoc, exploratory E16 / E16b                           (Concern 4)
  c4_knobs.py              E16 / E16b inference-time gate and semantic-logit rescaling              (Concern 4)

prereg/                    SHA-256 receipts of the pre-registration files (checked by the revision smoke test)

scripts/
  run_revision_r4.py       Round-4 GPU runner (Concern 2 phases A/B, Concern 4 queues)

tests/
  smoke_test.py                  offline test of taxonomy/model forward+loss/metrics (no GPU, no network)
  smoke_test_data_pipeline.py    offline test of schema/audit/splits/tokenization plumbing
  smoke_test_revision.py         imports of kbs_r2/kbs_r4, final presets, pre-registration hashes
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .          # makes semantic_path_hmlc, kbs_r2 and kbs_r4 importable (python -m kbs_r4...)
```

Tested with the dependency versions pinned in `requirements.txt`. The
original experiments used Python 3.13, PyTorch 2.11 (CUDA 12.8), and an
NVIDIA A100-80GB GPU; training also runs on a CPU or a smaller GPU, just
much slower, and the batch size auto-tunes down accordingly
(`semantic_path_hmlc.config.autotune_for_device`).

Run the offline smoke tests any time (no dataset, GPU, or network required)
to check your environment before committing to a full run:

```bash
python tests/smoke_test.py
python tests/smoke_test_data_pipeline.py
python tests/smoke_test_revision.py
```

## Data availability

The metadata and annotations of BN_VNNews1072 are available at
<https://huggingface.co/datasets/BaoNhan/BN_VNNews1072>. The article texts are
derived from VnExpress; the authors do not claim ownership of the publisher's
content or a right to redistribute it, so neither this repository nor the
dataset page contains them. Requests for access to the underlying texts may be
directed to the corresponding author and are considered case by case, subject
to copyright and publisher terms; access cannot be guaranteed.

This repository does not redistribute the underlying article corpus. To run
the pipeline, provide your own parquet file with (at minimum) a text column
and a taxonomy-path column. By default (`Config.text_col="content"`,
`Config.paths_col="sublabel"`) it expects the same schema used for the
paper's dataset:

| column     | meaning                                                              |
|------------|-----------------------------------------------------------------------|
| `content`  | raw article text                                                       |
| `sublabel` | the article's full gold taxonomy path, root -> leaf, e.g. `["giao duc", "tuyen sinh"]` |
| `year`     | (optional) publication year, used only for the diagnostic temporal split |

Point `Config.data_path` (or the `SPHMLC_DATA_PATH` environment variable, or
`--data-path` on every script) at your parquet file. If your schema differs,
either rename your columns or set `Config.text_col` / `Config.paths_col` /
`Config.level_cols` / `Config.path_delimiter` accordingly -- see
`src/semantic_path_hmlc/data.py`.

## Reproducing the paper

### Core pipeline (original submission)

All configuration lives in `semantic_path_hmlc.config.Config`; every script
below accepts `--data-path`, `--output-dir`, `--token-cache-dir`, and
`--run-mode {paper,smoke}` (or the equivalent `SPHMLC_*` environment
variables) instead of the notebooks' hardcoded Drive paths. `--run-mode
smoke` runs a fast, small-scale sanity pass (a `smoke_rows`-sized sample,
one seed, two variants) -- never use it to produce numbers for a paper or
report.

Run the phases in order from the repository root:

```bash
export SPHMLC_DATA_PATH=/path/to/your/dataset.parquet
export SPHMLC_OUTPUT_DIR=./outputs
export SPHMLC_TOKEN_CACHE_DIR=./token_cache

python scripts/01_tokenize_cache.py            # once per encoder; required before any training
python scripts/02_run_core_and_ablations.py    # 5 core variants + 5 ablations x 3 seeds -> outputs/tables/
python scripts/03_build_tables.py              # subgroup / seen-unseen / calibration / bootstrap tables
python scripts/04_zero_shot_few_shot.py        # controlled known-taxonomy zero- and few-shot protocol
python scripts/05_encoder_robustness.py        # retrain flat + semantic_path_hmlc on 5 encoders
python scripts/06_export_evidence_and_qualitative.py   # paper_evidence.json + qualitative tables
python scripts/07_package_results.py           # zip outputs/{audit,tables,predictions} for archiving
```

Each phase is independently re-runnable: `train_one` / `train_controlled_one`
skip a (variant, seed[, encoder]) run whose cached metrics/checkpoint/
prediction files already match the current pipeline-version tag, so
interrupting and resuming a long run is safe. Every training script shares
the same `Config` defaults (seeds, hyperparameters, variant lists), so
running them against the same dataset file reproduces the same taxonomy and
train/val/test split every time.

Outputs land under `Config.output_dir` (default `./outputs`):
`audit/` (taxonomy audit), `splits/` (split manifest + controlled zero-shot
manifest), `checkpoints/`, `predictions/` (per-run `.npz` score arrays),
`tables/` (every CSV/LaTeX/JSON table referenced above), and
`paper_evidence.json` (a single machine-readable summary of every audited
statistic and result, meant to make it easy to double-check a number quoted
in the paper against the artifact that produced it).

### Round-4 revision experiments

The revision code reuses the core pipeline's dataset loading, audit, split and
taxonomy (`kbs_r2.colab.bn_state`), so the same parquet and PhoBERT-base-v2
token cache (`phobert-base-v2__L256`, built by `scripts/01_tokenize_cache.py`)
are needed. Protocol: 12 epochs, patience 3, effective batch 512, seeds
13/21/42/7/99 for supervised runs and the five pre-registered (split, seed)
pairs of `kbs_r4.prereg.ZS_RUNS` for unseen-path runs. Margins and decision
rules are in `src/kbs_r4/prereg*.py`; their SHA-256 receipts are in `prereg/`.

```bash
pip install -e .
export SPHMLC_DATA_PATH=/path/to/BN_VNNews1072.parquet
export SPHMLC_TOKEN_CACHE_DIR=./token_cache
export SPHMLC_OUTPUT_DIR=./outputs_r4
# export SPHMLC_SKIP_SIZE_CHECK=1   # if your copy of the inputs differs byte-wise from the study's

python scripts/run_revision_r4.py preflight

# Concern 2: necessity of the semantic components, choice of the final configuration
python scripts/run_revision_r4.py a-train       # unseen-path runs of F, F+S, F+S+A (5 + 2 runs)
python scripts/run_revision_r4.py a-analyse     # non-inferiority against F+S+A -> final configuration
python scripts/run_revision_r4.py b-train       # F, F+S, F+A, F+S+A, label-free, Path-HMLC x 5 seeds
python scripts/run_revision_r4.py b-profile     # parameters, time per epoch, throughput, memory
python scripts/run_revision_r4.py b-analyse     # TOST equivalence + S x A factorial

# Concern 4: unseen paths (E12 same-code reruns, E14 strict insertion, E15 temporal split)
python scripts/run_revision_r4.py c4-train --queue A    # also B0, B1, B0x, B1x (see kbs_r4.c4_runs.JOBS)
python -m kbs_r4.c4_analysis --pred outputs_r4/A --pred outputs_r4/C4 --out outputs_r4/C4_analysis   # E12-E15 + E13

# Concern 3: rows of the final F+S configuration (CPU, on stored predictions)
python -m kbs_r4.c3_final_fs --meta <taxonomy_meta.pkl> --pred outputs_r4/B/predictions --out outputs_r4/stats
```

The Concern-3 training runs (2 × 2 design, HPT on BN_VNNews1072 and its
reproduction on WOS-46985) and the post-hoc E16/E16b analyses are library
functions (`kbs_r4.runs_c3`, `kbs_r4.c4_knobs`) that were driven from notebooks;
their docstrings describe inputs and outputs. E16 and E16b were added after the
E12 results were known and are exploratory, as stated in their pre-registration
files.

## Notes on fidelity to the original experiments

- Hyperparameters, seeds (13/21/42), the five core variants, the five
  ablation switches, the controlled zero-shot protocol parameters, and the
  five-encoder robustness grid are unchanged `Config` defaults -- see
  `src/semantic_path_hmlc/config.py`.
- The single-path task audit and assertion (`audit.run_taxonomy_audit`)
  still runs before any row is dropped or subsampled, so smoke-mode
  sampling can never contaminate reported dataset statistics.
- Post-hoc temperature scaling is calibration-only by construction
  (`metrics.fit_temperature` / `tables.build_calibration_ablation` assert
  that argmax predictions are unchanged before and after scaling).

- The revision packages `kbs_r2` and `kbs_r4` are the code that produced the
  revision results, copied without change; only the round-4 runner
  (`scripts/run_revision_r4.py`, originally `run_kbs.py`) was edited, to make
  its input and output paths configurable and its messages English.

## License

Code in this repository is released under the [MIT License](LICENSE). This
does not extend to the underlying news corpus, which is not included here.
