"""Standardized Cross-Radiologist Evaluation, Confusion Matrix & Ablation Compiler.

Owner: Hossein (REQ-04, REQ-05, EXP-01..EXP-06)

Capabilities:
  1. Computes Accuracy, Macro-F1, AUROC, and PR-AUC (Average Precision) for both
     binary (anomaly / MIL) and multi-class (10-class organ) tasks.
  2. Supports bidirectional cross-radiologist protocols: R1 -> R2 and R2 -> R1,
     with explicit 0% MD5 leakage verification (REQ-01).
  3. Integrates TTARunner (AdaBN, TTAug, TENT, combined) and TTA hyperparameter sweep.
  4. Generates publication-ready confusion matrices and top confused-pair error analysis.
  5. Compiles/updates the central reports/ablation_results.csv table across EXP-01..EXP-06.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import yaml

# Allow running both as `python src/evaluation/cross_rad_eval.py` and `python -m src.evaluation.cross_rad_eval`
SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from adaptation.tta_runner import TTAConfig, TTARunner
from models.abmil import GatedAttentionMIL
from models.baseline import ImageBaseline


ABLATION_COLUMNS = [
    "experiment_id",
    "task",
    "data_version",
    "model",
    "tta_method",
    "protocol",
    "accuracy_pct",
    "macro_f1_pct",
    "auroc",
    "pr_auc",
    "n_eval",
    "status",
    "owner",
    "notes",
]


# ---------------------------------------------------------------------------
# Pure-NumPy / SciPy-safe Metrics (works identically with or without sklearn)
# ---------------------------------------------------------------------------

def _binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]

    # Distinct threshold indices
    distinct = np.where(np.diff(s_sorted))[0]
    thresh_idx = np.r_[distinct, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[thresh_idx]
    fps = (1 + thresh_idx) - tps

    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    return float(np.trapz(tpr, fpr))


def _binary_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Average Precision (step-wise precision-recall area, matching sklearn average_precision_score)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return float("nan")

    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]

    distinct = np.where(np.diff(s_sorted))[0]
    thresh_idx = np.r_[distinct, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[thresh_idx]
    fps = (1 + thresh_idx) - tps

    precision = tps / np.maximum(tps + fps, 1)
    recall = tps / n_pos
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= int(t) < num_classes and 0 <= int(p) < num_classes:
            cm[int(t), int(p)] += 1
    return cm


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_classes: Optional[int] = None,
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Compute Accuracy, Macro-F1, AUROC, PR-AUC, Confusion Matrix and per-class stats."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    is_binary_1d = (y_prob.ndim == 1) or (y_prob.ndim == 2 and y_prob.shape[1] == 1)
    if is_binary_1d:
        probs_pos = y_prob.reshape(-1)
        y_pred = (probs_pos >= threshold).astype(np.int64)
        n_cls = 2
        auroc = _binary_auroc(y_true, probs_pos)
        pr_auc = _binary_pr_auc(y_true, probs_pos)
    else:
        n_cls = num_classes or y_prob.shape[1]
        y_pred = np.argmax(y_prob, axis=1).astype(np.int64)
        if n_cls == 2:
            auroc = _binary_auroc(y_true, y_prob[:, 1])
            pr_auc = _binary_pr_auc(y_true, y_prob[:, 1])
        else:
            aurocs, pr_aucs = [], []
            for c in range(n_cls):
                bin_true = (y_true == c).astype(np.int64)
                if bin_true.sum() > 0 and bin_true.sum() < len(bin_true):
                    aurocs.append(_binary_auroc(bin_true, y_prob[:, c]))
                    pr_aucs.append(_binary_pr_auc(bin_true, y_prob[:, c]))
            auroc = float(np.mean(aurocs)) if aurocs else float("nan")
            pr_auc = float(np.mean(pr_aucs)) if pr_aucs else float("nan")

    cm = compute_confusion_matrix(y_true, y_pred, n_cls)
    accuracy = float(np.mean(y_true == y_pred)) if len(y_true) > 0 else float("nan")

    per_class = []
    f1s = []
    for c in range(n_cls):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        support = int(cm[c, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if support > 0:
            f1s.append(f1)
        per_class.append({
            "class_id": c,
            "support": support,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        })

    macro_f1 = float(np.mean(f1s)) if f1s else float("nan")
    return {
        "accuracy": accuracy,
        "accuracy_pct": round(accuracy * 100.0, 2) if np.isfinite(accuracy) else float("nan"),
        "macro_f1": macro_f1,
        "macro_f1_pct": round(macro_f1 * 100.0, 2) if np.isfinite(macro_f1) else float("nan"),
        "auroc": round(auroc, 4) if np.isfinite(auroc) else float("nan"),
        "pr_auc": round(pr_auc, 4) if np.isfinite(pr_auc) else float("nan"),
        "n_eval": int(len(y_true)),
        "confusion_matrix": cm,
        "per_class": per_class,
    }


def top_confused_pairs(
    cm: np.ndarray,
    class_names: Sequence[str],
    top_k: int = 8,
) -> List[Dict[str, object]]:
    """Extract the most frequent off-diagonal misclassifications."""
    pairs = []
    n = cm.shape[0]
    for i in range(n):
        row_sum = max(int(cm[i].sum()), 1)
        for j in range(n):
            if i == j or cm[i, j] == 0:
                continue
            pairs.append({
                "true_class": class_names[i],
                "predicted_class": class_names[j],
                "count": int(cm[i, j]),
                "error_rate_pct": round(100.0 * cm[i, j] / row_sum, 2),
            })
    pairs.sort(key=lambda r: (-r["count"], -r["error_rate_pct"]))
    return pairs[:top_k]


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    title: str,
    save_path: Union[str, Path],
    normalize: bool = True,
) -> Path:
    """Save a clear, annotated confusion matrix figure."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), np.maximum(row_sums, 1)) * 100.0
    display_mat = cm_norm if normalize else cm.astype(np.float64)

    n = len(class_names)
    fig_size = (6.2, 5.4) if n <= 3 else (9.5, 8.2)
    fig, ax = plt.subplots(figsize=fig_size, dpi=180)
    im = ax.imshow(display_mat, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0 if normalize else None)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized %" if normalize else "Count", fontsize=9)

    short_labels = [lbl if len(lbl) <= 18 else lbl[:15] + "..." for lbl in class_names]
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(short_labels, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(short_labels, fontsize=9)
    ax.set_xlabel("Predicted Label", fontsize=10, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=10, fontweight="bold")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=12)

    thresh = display_mat.max() * 0.55 if display_mat.size else 50.0
    for i in range(n):
        for j in range(n):
            val = display_mat[i, j]
            txt = f"{cm[i, j]}\n({cm_norm[i, j]:.1f}%)" if normalize else f"{cm[i, j]}"
            ax.text(
                j, i, txt,
                ha="center", va="center",
                color="white" if val > thresh else "#111111",
                fontsize=8 if n > 4 else 10,
                fontweight="bold" if i == j else "normal",
            )

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------------------
# Leakage-Checked Dataset Loader (no pandas dependency required)
# ---------------------------------------------------------------------------

def read_csv_rows(path: Union[str, Path]) -> List[Dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify_zero_md5_leakage(rows: List[Dict[str, str]], rad_col: str = "radiologist", hash_col: str = "md5") -> int:
    r1_hashes = {r[hash_col] for r in rows if r.get(rad_col) == "R1" and r.get(hash_col)}
    r2_hashes = {r[hash_col] for r in rows if r.get(rad_col) == "R2" and r.get(hash_col)}
    overlap = len(r1_hashes.intersection(r2_hashes))
    if overlap > 0:
        raise RuntimeError(f"REQ-01 VIOLATION: Found {overlap} overlapping MD5 hashes between R1 and R2!")
    return overlap


class SplitImageDataset(Dataset):
    """Cross-radiologist single-image dataset for evaluation & TTA."""

    def __init__(
        self,
        rows: List[Dict[str, str]],
        image_root: Union[str, Path],
        path_col: str,
        label_col: str,
        transform,
    ) -> None:
        self.rows = rows
        self.image_root = Path(image_root)
        self.path_col = path_col
        self.label_col = label_col
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        img_path = self.image_root / row[self.path_col]
        if not img_path.exists():
            raise FileNotFoundError(
                f"Image not found: {img_path}. Ensure dataset images exist under '{self.image_root}'."
            )
        img = Image.open(img_path).convert("RGB")
        return self.transform(img), int(row[self.label_col])


class SimplePatientBagDataset(Dataset):
    """Patient-level MIL bag dataset (pure csv, matching Yigit's PatientBagDataset protocol)."""

    def __init__(self, csv_path: Union[str, Path], image_root: Union[str, Path], transform) -> None:
        self.image_root = Path(image_root)
        self.transform = transform
        rows = read_csv_rows(csv_path)
        by_pid: Dict[int, List[Dict[str, str]]] = {}
        for r in rows:
            pid = int(r["patient_id"])
            by_pid.setdefault(pid, []).append(r)
        self.patient_ids = sorted(by_pid.keys())
        self.by_pid = by_pid

    def __len__(self) -> int:
        return len(self.patient_ids)

    @staticmethod
    def _resolve_label(bag_rows: List[Dict[str, str]]) -> int:
        matched = [r["matched_r2_anomaly_label"] for r in bag_rows if r.get("matched_r2_anomaly_label") not in ("", "unmatched", None)]
        tags = matched if matched else [r.get("remark_tag", "") for r in bag_rows]
        # mode
        counts: Dict[str, int] = {}
        for t in tags:
            counts[t] = counts.get(t, 0) + 1
        mode_tag = max(counts.items(), key=lambda kv: kv[1])[0]
        return 1 if mode_tag in {"abnormal", "abnormal_candidate"} else 0

    def __getitem__(self, idx: int):
        pid = self.patient_ids[idx]
        bag_rows = self.by_pid[pid]
        label = self._resolve_label(bag_rows)

        seen = set()
        tensors = []
        for r in bag_rows:
            rel = r["rel_path"]
            if rel in seen:
                continue
            seen.add(rel)
            img_path = self.image_root / rel
            if not img_path.exists():
                raise FileNotFoundError(f"MIL frame not found: {img_path}")
            img = Image.open(img_path).convert("RGB")
            tensors.append(self.transform(img))

        return torch.stack(tensors, dim=0), torch.tensor(label, dtype=torch.float32), pid


# ---------------------------------------------------------------------------
# Checkpoint Evaluation + TTA Comparison
# ---------------------------------------------------------------------------

def load_checkpoint_model(
    checkpoint_path: Union[str, Path],
    model_type: str,
    num_classes: int,
    device: torch.device,
) -> torch.nn.Module:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    if model_type == "abmil":
        mil_cfg = ckpt.get("config", {}).get("mil", {}) if isinstance(ckpt, dict) else {}
        model = GatedAttentionMIL(
            embedding_dim=int(mil_cfg.get("embedding_dim", 512)),
            attention_dim=int(mil_cfg.get("attention_dim", 128)),
            dropout=float(mil_cfg.get("dropout", 0.25)),
            pretrained=False,
            freeze_early_layers=True,
        )
    else:
        model = ImageBaseline(num_classes=num_classes)

    model.load_state_dict(state_dict)
    return model.to(device).eval()


def evaluate_checkpoint(
    tta_config_path: Union[str, Path],
    checkpoint_path: Union[str, Path],
    task: str,
    data_version: str,
    protocol: str,
    tta_methods: Sequence[str],
    experiment_id: str,
    model_label: str,
    owner: str = "Hossein",
    append_ablation: bool = True,
) -> List[Dict[str, object]]:
    """Evaluate a trained CNN or ABMIL checkpoint across one or more TTA methods."""
    cfg = yaml.safe_load(Path(tta_config_path).read_text(encoding="utf-8"))
    splits_cfg = yaml.safe_load(Path(cfg["splits_config"]).read_text(encoding="utf-8"))
    device = torch.device("cuda" if (cfg["device"] == "auto" and torch.cuda.is_available()) else "cpu")

    image_root = Path(splits_cfg["paths"]["image_versions"][data_version])
    task_cfg = splits_cfg["tasks"][task]
    eval_transform = transforms.Compose([
        transforms.Resize((cfg["image_size"], cfg["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(cfg["normalization"]["mean"], cfg["normalization"]["std"]),
    ])

    is_mil = task == "patient_wise_mil"
    if is_mil:
        dataset = SimplePatientBagDataset(task_cfg["split_csv"], image_root, eval_transform)
        class_names = ["normal", "abnormal"]
        num_classes = 2
        model = load_checkpoint_model(checkpoint_path, "abmil", num_classes=1, device=device)
    else:
        all_rows = read_csv_rows(task_cfg["split_csv"])
        verify_zero_md5_leakage(all_rows, rad_col=task_cfg["radiologist_col"], hash_col=task_cfg["hash_col"])
        test_rad = splits_cfg["dataset"]["protocols"][protocol]["test_radiologist"]
        test_rows = [r for r in all_rows if r[task_cfg["radiologist_col"]] == test_rad]
        dataset = SplitImageDataset(
            test_rows, image_root, task_cfg["path_col"], task_cfg["label_col"], eval_transform
        )
        loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])
        num_classes = int(task_cfg["num_classes"])
        class_names = [task_cfg["class_names"][i] for i in range(num_classes)]
        model = load_checkpoint_model(checkpoint_path, "cnn", num_classes=num_classes, device=device)

    cm_dir = Path(cfg["evaluation"]["confusion_matrix_dir"])
    tta_out_dir = Path(cfg["evaluation"]["tta_results_dir"])
    tta_out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, object]] = []
    for method in tta_methods:
        tta_cfg = TTAConfig.from_yaml(tta_config_path, method=method)
        runner = TTARunner(model, tta_cfg, device=device, is_mil=is_mil)

        if is_mil:
            y_true, y_prob, _, _, tta_stats = runner.predict_mil_dataset(dataset)
        else:
            y_true, y_prob, tta_stats = runner.predict_loader(loader)

        res = compute_classification_metrics(
            y_true, y_prob, num_classes=num_classes, threshold=float(cfg["evaluation"]["decision_threshold"])
        )
        pairs = top_confused_pairs(res["confusion_matrix"], class_names)

        cm_file = cm_dir / f"cm_{experiment_id.lower()}_{task}_{protocol}_{method}.png"
        plot_confusion_matrix(
            res["confusion_matrix"],
            class_names,
            title=f"{experiment_id} | {task} | {protocol} | TTA={method}\nAcc={res['accuracy_pct']}% | F1={res['macro_f1_pct']}% | AUROC={res['auroc']}",
            save_path=cm_file,
        )

        detail_json = tta_out_dir / f"{experiment_id.lower()}_{task}_{protocol}_{method}_report.json"
        detail_json.write_text(
            json.dumps(
                {
                    "experiment_id": experiment_id,
                    "task": task,
                    "data_version": data_version,
                    "protocol": protocol,
                    "tta_method": method,
                    "metrics": {k: v for k, v in res.items() if k != "confusion_matrix"},
                    "confusion_matrix": res["confusion_matrix"].tolist(),
                    "top_confused_pairs": pairs,
                    "tta_stats": tta_stats,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        row = {
            "experiment_id": experiment_id,
            "task": task,
            "data_version": data_version,
            "model": model_label,
            "tta_method": method,
            "protocol": protocol,
            "accuracy_pct": res["accuracy_pct"],
            "macro_f1_pct": res["macro_f1_pct"],
            "auroc": res["auroc"],
            "pr_auc": res["pr_auc"],
            "n_eval": res["n_eval"],
            "status": "completed",
            "owner": owner,
            "notes": f"rollbacks={tta_stats['rollbacks']}, avg_ent={tta_stats['avg_entropy']:.3f}",
        }
        summary_rows.append(row)
        print(
            f"[{experiment_id} | {protocol} | {method:11s}] "
            f"Acc={res['accuracy_pct']:5.2f}% | Macro-F1={res['macro_f1_pct']:5.2f}% | "
            f"AUROC={res['auroc']:.4f} | PR-AUC={res['pr_auc']:.4f} | rollbacks={tta_stats['rollbacks']}"
        )

    if append_ablation:
        upsert_ablation_rows(cfg["evaluation"]["ablation_csv"], summary_rows)

    return summary_rows


# ---------------------------------------------------------------------------
# Central Ablation Table Compiler (EXP-01..EXP-06)
# ---------------------------------------------------------------------------

def upsert_ablation_rows(ablation_csv: Union[str, Path], new_rows: List[Dict[str, object]]) -> Path:
    """Insert or update rows in reports/ablation_results.csv keyed by (experiment_id, task, protocol, tta_method)."""
    ablation_csv = Path(ablation_csv)
    ablation_csv.parent.mkdir(parents=True, exist_ok=True)

    existing: Dict[Tuple[str, str, str, str], Dict[str, object]] = {}
    if ablation_csv.exists():
        for r in read_csv_rows(ablation_csv):
            key = (r["experiment_id"], r["task"], r["protocol"], r["tta_method"])
            existing[key] = r

    for r in new_rows:
        key = (str(r["experiment_id"]), str(r["task"]), str(r["protocol"]), str(r["tta_method"]))
        existing[key] = {col: r.get(col, "") for col in ABLATION_COLUMNS}

    ordered = sorted(existing.values(), key=lambda x: (str(x["experiment_id"]), str(x["task"]), str(x["protocol"]), str(x["tta_method"])))
    with open(ablation_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ABLATION_COLUMNS)
        writer.writeheader()
        writer.writerows(ordered)
    return ablation_csv


def compile_existing_reports(tta_config_path: Union[str, Path]) -> Path:
    """Aggregate already-completed team outputs into reports/ablation_results.csv
    and compute confusion matrix + PR-AUC for existing patient-level ABMIL predictions.
    """
    cfg = yaml.safe_load(Path(tta_config_path).read_text(encoding="utf-8"))
    ablation_csv = Path(cfg["evaluation"]["ablation_csv"])
    cm_dir = Path(cfg["evaluation"]["confusion_matrix_dir"])
    rows: List[Dict[str, object]] = []

    # 0. Verify REQ-01 0% MD5 overlap on both cross-rad CSVs
    splits_cfg = yaml.safe_load(Path(cfg["splits_config"]).read_text(encoding="utf-8"))
    for task_key in ("organ_10class", "anomaly_binary"):
        t_cfg = splits_cfg["tasks"][task_key]
        t_rows = read_csv_rows(t_cfg["split_csv"])
        overlap = verify_zero_md5_leakage(t_rows, rad_col=t_cfg["radiologist_col"], hash_col=t_cfg["hash_col"])
        print(f"[REQ-01 Audit] {task_key}: {len(t_rows)} images, R1∩R2 MD5 overlap = {overlap} (PASS)")

    # 1. EXP-02: Text-only shortcut control (already computed by Ufuk/eval script)
    exp02_path = Path("reports/exp02_text_shortcut_results.csv")
    if exp02_path.exists():
        for r in read_csv_rows(exp02_path):
            proto = r["protocol"]
            rows.append({
                "experiment_id": "EXP-02",
                "task": "organ_10class",
                "data_version": "text_only_control",
                "model": "Frozen ResNet-18 + LogReg (Control)",
                "tta_method": "none",
                "protocol": proto,
                "accuracy_pct": float(r["accuracy_pct"]),
                "macro_f1_pct": float(r["macro_f1_pct"]),
                "auroc": "",
                "pr_auc": "",
                "n_eval": 2390 if "R1_5fold" in proto else 990,
                "status": "completed",
                "owner": "Ufuk + Hossein",
                "notes": f"Shortcut proof (majority={r['majority_baseline_pct']}%, chance=10%)",
            })

    # 2. EXP-04 (Anomaly Baseline on inpainted_telea — Yigit's baseline_metrics.csv)
    base_path = Path("reports/model_outputs/baseline_metrics.csv")
    if base_path.exists():
        for r in read_csv_rows(base_path):
            rows.append({
                "experiment_id": "EXP-04",
                "task": "anomaly_binary",
                "data_version": "inpainted_telea",
                "model": "Single-Image ResNet-18 (Baseline)",
                "tta_method": "none",
                "protocol": r["protocol"],
                "accuracy_pct": round(float(r["accuracy"]) * 100.0, 2),
                "macro_f1_pct": round(float(r["macro_f1"]) * 100.0, 2),
                "auroc": round(float(r["auroc"]), 4),
                "pr_auc": "",
                "n_eval": int(r["n_test"]),
                "status": "completed",
                "owner": "Yigit",
                "notes": f"Trained on R1 inpainted (n_train={r['n_train']}), tested on R2",
            })

    # 3. EXP-05 (ABMIL 5-fold CV on Patient_Wise inpainted_telea — Yigit's outputs)
    abmil_cv_path = Path("reports/model_outputs/abmil_cross_validation_metrics.csv")
    if abmil_cv_path.exists():
        cv_rows = read_csv_rows(abmil_cv_path)
        mean_acc = float(np.mean([float(r["accuracy"]) for r in cv_rows])) * 100.0
        std_acc = float(np.std([float(r["accuracy"]) for r in cv_rows], ddof=1)) * 100.0
        mean_f1 = float(np.mean([float(r["macro_f1"]) for r in cv_rows])) * 100.0
        mean_auc = float(np.mean([float(r["auroc"]) for r in cv_rows]))
        total_val = sum(int(r["n_val"]) for r in cv_rows)
        rows.append({
            "experiment_id": "EXP-05",
            "task": "patient_wise_mil",
            "data_version": "inpainted_telea",
            "model": "Gated Attention MIL (ResNet-18 Pretrained)",
            "tta_method": "none",
            "protocol": "Patient_Wise_5Fold_CV",
            "accuracy_pct": round(mean_acc, 2),
            "macro_f1_pct": round(mean_f1, 2),
            "auroc": round(mean_auc, 4),
            "pr_auc": "",
            "n_eval": total_val,
            "status": "completed",
            "owner": "Yigit",
            "notes": f"5-fold patient-disjoint CV mean +/- std acc: {mean_acc:.2f}% +/- {std_acc:.2f}%",
        })

    # Also evaluate abmil_patient_predictions.csv directly for PR-AUC & Confusion Matrix!
    abmil_pred_path = Path("reports/model_outputs/abmil_patient_predictions.csv")
    if abmil_pred_path.exists():
        pred_rows = read_csv_rows(abmil_pred_path)
        y_true = np.array([int(r["true_label"]) for r in pred_rows], dtype=np.int64)
        y_prob = np.array([float(r["pred_prob"]) for r in pred_rows], dtype=np.float64)
        res = compute_classification_metrics(y_true, y_prob, num_classes=2, threshold=0.5)
        cm_file = cm_dir / "cm_exp05_abmil_patient_wise_best_ckpt.png"
        plot_confusion_matrix(
            res["confusion_matrix"],
            ["Normal (0)", "Abnormal (1)"],
            title=(
                f"EXP-05 Gated-Attention MIL (170 Patients, Best Checkpoint)\n"
                f"Acc={res['accuracy_pct']}% | Macro-F1={res['macro_f1_pct']}% | "
                f"AUROC={res['auroc']} | PR-AUC={res['pr_auc']}"
            ),
            save_path=cm_file,
        )
        print(
            f"[EXP-05 Patient Predictions Audit] n={res['n_eval']} | "
            f"Acc={res['accuracy_pct']}% | Macro-F1={res['macro_f1_pct']}% | "
            f"AUROC={res['auroc']} | PR-AUC={res['pr_auc']} | CM saved -> {cm_file}"
        )

    # 4. Placeholders for pending experiments so the EXP-01..EXP-06 matrix is tracked transparently
    pending_entries = [
        ("EXP-01", "organ_10class", "raw", "Single-Image CNN (Baseline)", "none", "R1_to_R2", 990, "Yigit", "Pending raw images & trained checkpoint (ref target: 62.31%)"),
        ("EXP-01", "organ_10class", "raw", "Single-Image CNN (Baseline)", "none", "R2_to_R1", 2390, "Yigit + Hossein", "Reverse cross-radiologist protocol (REQ-04)"),
        ("EXP-03", "organ_10class", "masked_black", "Single-Image CNN", "none", "R1_to_R2", 990, "Ufuk + Yigit", "Pending masked_black images & checkpoint"),
        ("EXP-04", "organ_10class", "inpainted_telea", "Single-Image CNN", "none", "R1_to_R2", 990, "Ufuk + Yigit", "Pending organ inpainted checkpoint"),
        ("EXP-06", "anomaly_binary", "inpainted_telea", "Single-Image CNN + TTA (AdaBN/TENT/TTAug)", "tent_ttaug", "R1_to_R2", 901, "Hossein", "Ready to run once baseline_resnet18.pt & images are available"),
        ("EXP-06", "patient_wise_mil", "inpainted_telea", "ABMIL + TTA (AdaBN/TENT/TTAug)", "tent_ttaug", "Patient_Wise_R2", 170, "Hossein", "Ready to run once ABMIL_weights.pt & images are available"),
    ]
    for exp_id, task, dver, mdl, tta_m, proto, n_ev, own, note in pending_entries:
        rows.append({
            "experiment_id": exp_id,
            "task": task,
            "data_version": dver,
            "model": mdl,
            "tta_method": tta_m,
            "protocol": proto,
            "accuracy_pct": "",
            "macro_f1_pct": "",
            "auroc": "",
            "pr_auc": "",
            "n_eval": n_ev,
            "status": "pending_data_or_ckpt",
            "owner": own,
            "notes": note,
        })

    out_path = upsert_ablation_rows(ablation_csv, rows)
    print(f"\n[Ablation Compiler] Updated central table -> {out_path}")
    return out_path


def _run_self_test() -> None:
    """Verify metric calculations, confusion matrix plotting, and synthetic TTA evaluation."""
    rng = np.random.default_rng(42)
    # Binary metric test
    y_true_bin = np.array([0, 0, 0, 1, 1, 1, 1, 0])
    y_prob_bin = np.array([0.1, 0.2, 0.6, 0.8, 0.9, 0.4, 0.95, 0.15])
    m_bin = compute_classification_metrics(y_true_bin, y_prob_bin)
    assert 0.0 <= m_bin["auroc"] <= 1.0 and 0.0 <= m_bin["pr_auc"] <= 1.0
    assert m_bin["confusion_matrix"].shape == (2, 2)

    # 10-class metric test
    y_true_10 = rng.integers(0, 10, size=120)
    logits_10 = rng.normal(0, 1, size=(120, 10))
    logits_10[np.arange(120), y_true_10] += 1.5
    probs_10 = np.exp(logits_10) / np.exp(logits_10).sum(axis=1, keepdims=True)
    m_10 = compute_classification_metrics(y_true_10, probs_10, num_classes=10)
    assert m_10["confusion_matrix"].shape == (10, 10)
    assert m_10["accuracy_pct"] > 50.0
    print(f"[Cross-Rad Eval Self-Test] Binary={m_bin['accuracy_pct']}% (AUROC={m_bin['auroc']}, PR-AUC={m_bin['pr_auc']})")
    print(f"[Cross-Rad Eval Self-Test] 10-Class={m_10['accuracy_pct']}% (AUROC={m_10['auroc']}, PR-AUC={m_10['pr_auc']})")
    print("[Cross-Rad Eval Self-Test] All checks passed!")


def main() -> None:
    parser = argparse.ArgumentParser(description="SonoDebias-MIL Cross-Radiologist Evaluator & Ablation Compiler")
    parser.add_argument("--config", default="configs/train_abmil_tta.yaml")
    parser.add_argument("--compile-existing", action="store_true", help="Compile existing team reports into ablation_results.csv and audit REQ-01.")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic metric verification tests.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained .pt checkpoint to evaluate.")
    parser.add_argument("--task", choices=["organ_10class", "anomaly_binary", "patient_wise_mil"], default="anomaly_binary")
    parser.add_argument("--data-version", choices=["raw", "text_only_control", "masked_black", "inpainted_telea"], default="inpainted_telea")
    parser.add_argument("--protocol", choices=["R1_to_R2", "R2_to_R1", "Patient_Wise_R2"], default="R1_to_R2")
    parser.add_argument("--tta-methods", nargs="+", default=["none", "adabn", "ttaug", "tent", "adabn_ttaug", "tent_ttaug"])
    parser.add_argument("--experiment-id", default="EXP-06")
    parser.add_argument("--model-label", default="ResNet-18 + TTA")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
    if args.compile_existing:
        compile_existing_reports(args.config)
    if args.checkpoint:
        evaluate_checkpoint(
            tta_config_path=args.config,
            checkpoint_path=args.checkpoint,
            task=args.task,
            data_version=args.data_version,
            protocol=args.protocol,
            tta_methods=args.tta_methods,
            experiment_id=args.experiment_id,
            model_label=args.model_label,
        )


if __name__ == "__main__":
    main()
