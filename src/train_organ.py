"""Train 10-class Organ CNN baselines (EXP-01, EXP-03, EXP-04 organ) for SonoDebias-MIL.

Compatible with Hossein's cross_rad_eval.py and gradcam_audit.py
(uses ImageBaseline(num_classes=10) and saves under reports/model_outputs/).
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models.baseline import ImageBaseline

VERSION_CONFIG = {
    "raw": {
        "image_root": Path("data/raw/dataset publish"),
        "ckpt_name": "organ_raw_resnet18.pt",
        "exp_id": "EXP-01",
    },
    "masked_black": {
        "image_root": Path("data/processed/masked_black"),
        "ckpt_name": "organ_masked_black_resnet18.pt",
        "exp_id": "EXP-03",
    },
    "inpainted_telea": {
        "image_root": Path("data/processed/inpainted_telea"),
        "ckpt_name": "organ_inpainted_resnet18.pt",
        "exp_id": "EXP-04",
    },
}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_rows(csv_path: Path) -> List[Dict[str, str]]:
    with open(csv_path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def stratified_split(rows: List[Dict[str, str]], val_ratio: float = 0.15, seed: int = 42) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    rng = random.Random(seed)
    by_cls: Dict[int, List[Dict[str, str]]] = {}
    for r in rows:
        by_cls.setdefault(int(r["class_id"]), []).append(r)

    train_rows, val_rows = [], []
    for cid in sorted(by_cls.keys()):
        items = list(by_cls[cid])
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_ratio)))
        val_rows.extend(items[:n_val])
        train_rows.extend(items[n_val:])
    return train_rows, val_rows


class OrganDataset(Dataset):
    def __init__(self, rows: List[Dict[str, str]], image_root: Path, transform) -> None:
        self.rows = rows
        self.image_root = image_root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        img_path = self.image_root / r["rel_path"]
        img = Image.open(img_path).convert("RGB")
        return self.transform(img), int(r["class_id"])


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int = 10) -> Tuple[float, float]:
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        preds = logits.argmax(dim=1).cpu().numpy()
        y_pred.append(preds)
        y_true.append(y.numpy())

    y_true_arr = np.concatenate(y_true)
    y_pred_arr = np.concatenate(y_pred)
    acc = float(np.mean(y_true_arr == y_pred_arr))

    f1s = []
    for c in range(num_classes):
        tp = int(((y_true_arr == c) & (y_pred_arr == c)).sum())
        fp = int(((y_true_arr != c) & (y_pred_arr == c)).sum())
        fn = int(((y_true_arr == c) & (y_pred_arr != c)).sum())
        if (tp + fn) == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    return acc, macro_f1


def train_one_version(
    version: str,
    csv_path: Path,
    out_dir: Path,
    protocol: str = "R1_to_R2",
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 3e-4,
    seed: int = 42,
) -> Dict[str, object]:
    set_seed(seed)
    cfg = VERSION_CONFIG[version]
    image_root: Path = cfg["image_root"]
    if not image_root.exists():
        raise FileNotFoundError(f"Görüntü klasörü bulunamadı: {image_root}")

    train_rad, test_rad = ("R1", "R2") if protocol == "R1_to_R2" else ("R2", "R1")
    all_rows = read_rows(csv_path)
    src_rows = [r for r in all_rows if r["radiologist"] == train_rad]
    test_rows = [r for r in all_rows if r["radiologist"] == test_rad]
    train_rows, val_rows = stratified_split(src_rows, val_ratio=0.15, seed=seed)

    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=8),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_loader = DataLoader(OrganDataset(train_rows, image_root, train_tf), batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(OrganDataset(val_rows, image_root, eval_tf), batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(OrganDataset(test_rows, image_root, eval_tf), batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ImageBaseline(num_classes=10).to(device)

    # Sınıf dengesizliğine karşı ters frekans ağırlığı
    counts = np.bincount([int(r["class_id"]) for r in train_rows], minlength=10).astype(np.float32)
    weights = counts.sum() / np.maximum(counts * 10.0, 1.0)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_f1 = -1.0
    best_state = None

    print(f"\n=== [{cfg['exp_id']}] {version} | {protocol} | device={device} ===")
    print(f"Train={len(train_rows)}, Val={len(val_rows)}, Test({test_rad})={len(test_rows)}")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * x.size(0)

        scheduler.step()
        val_acc, val_f1 = evaluate(model, val_loader, device)
        avg_loss = running_loss / max(len(train_rows), 1)
        print(f"Epoch {epoch:02d}/{epochs} | loss={avg_loss:.4f} | val_acc={val_acc*100:.2f}% | val_f1={val_f1*100:.2f}%")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    test_acc, test_f1 = evaluate(model, test_loader, device)
    print(f"--> TEST ({protocol}, {version}): Acc={test_acc*100:.2f}% | Macro-F1={test_f1*100:.2f}%")

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = cfg["ckpt_name"] if protocol == "R1_to_R2" else cfg["ckpt_name"].replace(".pt", f"_{protocol.lower()}.pt")
    ckpt_path = out_dir / ckpt_name
    torch.save(
        {
            "model_state_dict": best_state,
            "version": version,
            "protocol": protocol,
            "num_classes": 10,
            "test_acc": test_acc,
            "test_macro_f1": test_f1,
        },
        ckpt_path,
    )
    print(f"--> Checkpoint kaydedildi: {ckpt_path}")

    return {
        "experiment_id": cfg["exp_id"],
        "version": version,
        "protocol": protocol,
        "n_train": len(src_rows),
        "n_test": len(test_rows),
        "accuracy_pct": round(test_acc * 100.0, 2),
        "macro_f1_pct": round(test_f1 * 100.0, 2),
        "checkpoint": str(ckpt_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 10-class Organ CNN models (EXP-01, EXP-03, EXP-04).")
    parser.add_argument(
        "--versions",
        nargs="+",
        default=["raw", "masked_black", "inpainted_telea"],
        choices=["raw", "masked_black", "inpainted_telea"],
    )
    parser.add_argument("--protocol", default="R1_to_R2", choices=["R1_to_R2", "R2_to_R1"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--csv", default="data/processed/organ_cross_rad.csv")
    parser.add_argument("--out-dir", default="reports/model_outputs")
    args = parser.parse_args()

    results = []
    for ver in args.versions:
        res = train_one_version(
            version=ver,
            csv_path=Path(args.csv),
            out_dir=Path(args.out_dir),
            protocol=args.protocol,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        results.append(res)

    metrics_csv = Path(args.out_dir) / "organ_metrics.csv"
    with open(metrics_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nTüm sonuçlar kaydedildi -> {metrics_csv}")


if __name__ == "__main__":
    main()
