"""CẤU HÌNH DÙNG CHUNG cho mọi notebook Round 2.

==> CHỈ CẦN SỬA FILE NÀY MỘT LẦN (đường dẫn Drive + tên file dự đoán cũ). <==

Mọi notebook đều `from kbs_r2 import settings as S` rồi dùng S.DATA_PATH, ...
Đường dẫn mặc định giả định bạn để mọi thứ trong
    /content/drive/MyDrive/SemanticPathHMLC/
Hãy đổi cho khớp với cấu trúc Drive thật của bạn.
"""
from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# 1. Thư mục gốc trên Google Drive
# ---------------------------------------------------------------------------
DRIVE_ROOT = os.environ.get("KBS_DRIVE_ROOT", "/content/drive/MyDrive/SemanticPathHMLC")

# Parquet đầy đủ (có cột `content` và `sublabel`) — bản nội bộ có văn bản bài báo.
DATA_PATH = f"{DRIVE_ROOT}/data/BN_VNNews1072.parquet"

# Token cache đã build ở Phase 01 (phobert-base-v2__L256.pt + .meta.json).
TOKEN_CACHE_DIR = f"{DRIVE_ROOT}/token_cache"

# Thư mục output của các lần chạy 12-epoch ĐÃ CÓ (vòng 1): chứa predictions/*.npz,
# tables/metrics__*.json, tables/history__*.csv, checkpoints/*.pt
EXISTING_OUTPUT_DIR = f"{DRIVE_ROOT}/outputs"

# Thư mục output MỚI cho Round 2 (notebook sẽ tự tạo).
R2_OUTPUT_DIR = f"{DRIVE_ROOT}/outputs_round2"

# Ổ đĩa cục bộ của Colab (nhanh hơn Drive) để copy token cache / checkpoint tạm.
LOCAL_DIR = "/content/local_runs"

SEEDS = (13, 21, 42)

# ---------------------------------------------------------------------------
# 2. Tên file dự đoán TEST của các run 12-epoch đã có (trong EXISTING_OUTPUT_DIR/predictions)
#    {seed} sẽ được thay bằng 13/21/42. Chạy ô "liệt kê file" ở notebook 00 để
#    xem tên thật rồi sửa các mẫu dưới đây cho đúng.
#    Mỗi file .npz cần có: y_true_path_id, probs (hoặc raw_path_scores), row_ids.
# ---------------------------------------------------------------------------
PRED_PATTERNS = {
    "Flat": "flat__seed{seed}.npz",
    "Hierarchical Softmax": "hierarchical_softmax__seed{seed}.npz",
    "Label Semantic": "label_semantic__seed{seed}.npz",
    "Path-HMLC": "path_hmlc__seed{seed}.npz",
    "BERT-BCE": "bert_bce__seed{seed}.npz",
    "HiMatch-style": "himatch__seed{seed}.npz",
    "HGCLR-style": "hgclr__seed{seed}.npz",
    "SPH (MLP fusion)": "semantic_path_hmlc__seed{seed}.npz",
    "SPH w/o label sem.": "semantic_path_hmlc_wo_label_semantics__seed{seed}.npz",
    "SPH (gated)": "semantic_path_hmlc_gated__seed{seed}.npz",
}

# 12 cặp so sánh của Table 7 (A − B), đúng thứ tự trong bảng.
TABLE7_PAIRS = [
    ("Flat", "Path-HMLC"),
    ("SPH (MLP fusion)", "Flat"),
    ("SPH (MLP fusion)", "Label Semantic"),
    ("SPH (MLP fusion)", "Path-HMLC"),
    ("SPH w/o label sem.", "SPH (MLP fusion)"),
    ("SPH (gated)", "SPH (MLP fusion)"),
    ("SPH (gated)", "SPH w/o label sem."),
    ("SPH w/o label sem.", "Path-HMLC"),
    ("SPH (MLP fusion)", "BERT-BCE"),
    ("SPH (MLP fusion)", "HiMatch-style"),
    ("SPH (MLP fusion)", "HGCLR-style"),
    ("Path-HMLC", "HGCLR-style"),
]

# Ba baseline node-level (R2-C1): file chứa NODE LOGITS (N x 1072) trên tập test.
# Tên khoá trong .npz được dò tự động trong NODE_LOGIT_KEYS.
NODE_LEVEL_BASELINES = ["BERT-BCE", "HiMatch-style", "HGCLR-style"]
NODE_LOGIT_KEYS = ("node_logits", "raw_node_scores", "node_scores", "node_logit", "logits_nodes")

# ---------------------------------------------------------------------------
# 3. Dự đoán của giao thức class-holdout (R2-C5): protocol 3107, SPH MLP fusion
#    (hàng few-shot của Table 14 dùng cấu hình MLP fusion).
# ---------------------------------------------------------------------------
CONTROLLED_PATTERNS = {
    0: "controlled_zs__semantic_path_hmlc__k0__split3107__seed{seed}.npz",
    1: "controlled_zs__semantic_path_hmlc__k1__split3107__seed{seed}.npz",
}
CONTROLLED_CKPT_PATTERNS = {
    0: "controlled_zs__semantic_path_hmlc__k0__split3107__seed{seed}.pt",
    1: "controlled_zs__semantic_path_hmlc__k1__split3107__seed{seed}.pt",
}

# Checkpoint của cấu hình tham chiếu (gated) và label-free để KIỂM TRA TƯƠNG ĐƯƠNG
# giữa code Round 2 (kbs_r2) và code bạn đã dùng (notebook 10, bước 0).
CHECKPOINT_PATTERNS = {
    "SPH (gated)": "semantic_path_hmlc_gated__seed{seed}.pt",
    "SPH w/o label sem.": "semantic_path_hmlc_wo_label_semantics__seed{seed}.pt",
}

# ---------------------------------------------------------------------------
# 4. Lịch sử huấn luyện của sweep số mũ cân bằng lớp (Figure 9, R2-C3).
#    Mỗi run có file tables/history__<run_id>.csv chứa cột val_* theo epoch.
#    {power} là số mũ (vd 0.0, 0.25, 0.5, 0.75, 1.0).
# ---------------------------------------------------------------------------
HPARAM_SWEEP_HISTORY_PATTERN = "history__sph_balance_power{power}__seed13.csv"
HPARAM_SWEEP_METRICS_PATTERN = "metrics__sph_balance_power{power}__seed13.json"
HPARAM_SWEEP_POWERS = (0.0, 0.25, 0.5, 0.75, 1.0)


def pred_path(label: str, seed: int, base: str = None) -> str:
    base = base or EXISTING_OUTPUT_DIR
    return f"{base}/predictions/{PRED_PATTERNS[label].format(seed=seed)}"
