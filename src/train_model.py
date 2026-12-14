
import argparse
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from datasets.patient_mil_dataset import PatientBagDataset
from models.abmil import GatedAttentionMIL
from models.baseline import ImageBaseline


class SpeckleAndGamma:
    def __init__(self, speckle_std: float, gamma_range: list[float]):
        self.speckle_std = speckle_std
        self.gamma_range = gamma_range

    def __call__(self, image: Image.Image):
        arr = np.asarray(image).astype(np.float32) / 255.0
        if random.random() < 0.75:
            arr = np.clip(arr + np.random.normal(0.0, self.speckle_std, arr.shape) * arr, 0.0, 1.0)
        gamma = random.uniform(*self.gamma_range)
        arr = np.power(arr, gamma)
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)


class CrossRadiologistImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_root: Path, transform):
        self.df = df.reset_index(drop=True)
        self.image_root = image_root
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        image = Image.open(self.image_root / row["rel_path"]).convert("RGB")
        return self.transform(image), int(row["label"])


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def metrics(y_true, y_prob, threshold: float = 0.5):
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    y_true = np.asarray(y_true)
    result = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    if len(np.unique(y_true)) == 2:
        result["auroc"] = roc_auc_score(y_true, y_prob)
    else:
        result["auroc"] = float("nan")
    return result


def train_baseline(cfg, device):
    image_root = Path(cfg["paths"]["inpainted"])
    output_dir = Path(cfg["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cfg["paths"]["anomaly_csv"])
    r1 = df[df["radiologist"] == "R1"].reset_index(drop=True)
    r2 = df[df["radiologist"] == "R2"].reset_index(drop=True)

    aug = cfg["augmentation"]
    train_transform = transforms.Compose([
        transforms.Resize((cfg["image_size"], cfg["image_size"])),
        transforms.RandomHorizontalFlip(aug["horizontal_flip_probability"]),
        transforms.RandomRotation(aug["rotation_degrees"]),
        SpeckleAndGamma(aug["speckle_std"], aug["gamma_range"]),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    test_transform = transforms.Compose([
        transforms.Resize((cfg["image_size"], cfg["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_loader = DataLoader(
        CrossRadiologistImageDataset(r1, image_root, train_transform),
        batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"],
    )
    test_loader = DataLoader(
        CrossRadiologistImageDataset(r2, image_root, test_transform),
        batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"],
    )

    model = ImageBaseline(num_classes=2).to(device)
    counts = r1["label"].value_counts().sort_index()
    weights = torch.tensor([len(r1) / (2.0 * counts.get(i, 1)) for i in range(2)], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["baseline"]["learning_rate"], weight_decay=cfg["baseline"]["weight_decay"])

    for epoch in range(cfg["baseline"]["epochs"]):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(y)
        print(f"[Baseline] Epoch {epoch + 1}/{cfg['baseline']['epochs']} loss={running / len(r1):.4f}")

    model.eval()
    true_labels, probs = [], []
    with torch.no_grad():
        for x, y in test_loader:
            probability = torch.softmax(model(x.to(device)), dim=1)[:, 1].cpu().numpy()
            probs.extend(probability.tolist())
            true_labels.extend(y.numpy().tolist())

    result = metrics(true_labels, probs)
    torch.save({"model_state_dict": model.state_dict(), "config": cfg, "radiologist_protocol": "R1_to_R2"}, output_dir / "baseline_resnet18.pt")
    pd.DataFrame([{"protocol": "R1_to_R2", **result, "n_train": len(r1), "n_test": len(r2)}]).to_csv(output_dir / "baseline_metrics.csv", index=False)
    print("[Baseline]", result)


def patient_label(df: pd.DataFrame, patient_id: int) -> int:
    bag = df[df["patient_id"] == patient_id]
    matched = bag["matched_r2_anomaly_label"].replace("unmatched", pd.NA).dropna()
    if len(matched) > 0:
        name = matched.mode().iloc[0]
    else:
        name = bag["remark_tag"].mode().iloc[0]
    return int(name in {"abnormal", "abnormal_candidate"})


def evaluate_bag_dataset(model, dataset, criterion, device):
    model.eval()
    total_loss = 0.0
    y_true, y_prob = [], []
    with torch.no_grad():
        for index in range(len(dataset)):
            bag, label, _ = dataset[index]
            bag, label = bag.to(device), label.to(device)
            logit, _ = model(bag)
            total_loss += criterion(logit.view(-1), label.view(-1)).item()
            y_true.append(int(label.item()))
            y_prob.append(torch.sigmoid(logit).item())
    avg_loss = total_loss / len(dataset)
    val_metrics = metrics(y_true, y_prob)
    return avg_loss, val_metrics, y_true, y_prob


def train_mil(cfg, device):
    patient_csv = Path(cfg["paths"]["patient_csv"])
    image_root = Path(cfg["paths"]["inpainted"])
    output_dir = Path(cfg["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(patient_csv)
    patient_ids = sorted(df["patient_id"].unique().tolist())
    labels = np.array([patient_label(df, pid) for pid in patient_ids])

    aug = cfg["augmentation"]
    train_transform = transforms.Compose([
        transforms.Resize((cfg["image_size"], cfg["image_size"])),
        transforms.RandomHorizontalFlip(aug["horizontal_flip_probability"]),
        transforms.RandomRotation(aug["rotation_degrees"]),
        SpeckleAndGamma(aug["speckle_std"], aug["gamma_range"]),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((cfg["image_size"], cfg["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    fold_rows = []
    oof_true, oof_prob = [], []
    skf = StratifiedKFold(n_splits=cfg["mil"]["num_folds"], shuffle=True, random_state=cfg["seed"])
    best_state = None
    best_global_score = -1.0

    for fold, (train_idx, val_idx) in enumerate(skf.split(patient_ids, labels), start=1):
        train_ids = [patient_ids[i] for i in train_idx]
        val_ids = [patient_ids[i] for i in val_idx]
        train_dataset = PatientBagDataset(patient_csv, image_root, train_ids, train_transform, cfg["mil"]["max_bag_size"])
        val_dataset = PatientBagDataset(patient_csv, image_root, val_ids, eval_transform, 256)

        train_labels = np.array([patient_label(df, pid) for pid in train_ids])
        count = np.bincount(train_labels, minlength=2)
        positive_weight = float((count[0] / max(count[1], 1)) ** 0.5)

        model = GatedAttentionMIL(
            cfg["mil"]["embedding_dim"],
            cfg["mil"]["attention_dim"],
            cfg["mil"]["dropout"],
            pretrained=True,
            freeze_early_layers=True,
        ).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([positive_weight], dtype=torch.float32, device=device))

        base_lr = cfg["mil"]["learning_rate"]
        backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": base_lr * 0.25},
                {"params": model.embedding.parameters(), "lr": base_lr},
                {"params": model.attention_v.parameters(), "lr": base_lr},
                {"params": model.attention_u.parameters(), "lr": base_lr},
                {"params": model.attention_w.parameters(), "lr": base_lr},
                {"params": model.classifier.parameters(), "lr": base_lr},
            ],
            weight_decay=cfg["mil"]["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["mil"]["epochs"])

        fold_best_state = None
        fold_best_score = -1.0
        fold_best_epoch = 0
        epochs_no_improve = 0
        min_epochs = 8
        patience = 10
        accum_steps = 4

        for epoch in range(cfg["mil"]["epochs"]):
            model.train()
            order = list(range(len(train_dataset)))
            random.shuffle(order)
            optimizer.zero_grad(set_to_none=True)

            for step, index in enumerate(order, start=1):
                bag, label, _ = train_dataset[index]
                bag, label = bag.to(device), label.to(device)
                logit, _ = model(bag)
                loss = criterion(logit.view(-1), label.view(-1)) / accum_steps
                loss.backward()

                if step % accum_steps == 0 or step == len(order):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            scheduler.step()

            val_loss, val_m, _, _ = evaluate_bag_dataset(model, val_dataset, criterion, device)
            auroc = val_m["auroc"] if not np.isnan(val_m["auroc"]) else val_m["macro_f1"]
            val_score = 0.5 * auroc + 0.5 * val_m["macro_f1"]

            if (epoch + 1) >= 4 and val_score > fold_best_score:
                fold_best_score = val_score
                fold_best_epoch = epoch + 1
                fold_best_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
            elif (epoch + 1) >= 4:
                epochs_no_improve += 1

            if (epoch + 1) % 5 == 0:
                print(
                    f"[ABMIL fold {fold}] Epoch {epoch + 1}/{cfg['mil']['epochs']} "
                    f"val_loss={val_loss:.4f} acc={val_m['accuracy']:.4f} "
                    f"f1={val_m['macro_f1']:.4f} auroc={auroc:.4f} (best_ep={fold_best_epoch})"
                )

            if (epoch + 1) >= min_epochs and epochs_no_improve >= patience:
                print(f"[ABMIL fold {fold}] Early stopping at epoch {epoch + 1} (best_ep={fold_best_epoch}, best_score={fold_best_score:.4f})")
                break

        if fold_best_state is not None:
            model.load_state_dict(fold_best_state)
            if fold_best_score > best_global_score:
                best_global_score = fold_best_score
                best_state = copy.deepcopy(fold_best_state)

        val_loss, fold_metrics, y_true, y_prob = evaluate_bag_dataset(model, val_dataset, criterion, device)
        oof_true.extend(y_true)
        oof_prob.extend(y_prob)
        fold_rows.append({"fold": fold, **fold_metrics, "best_epoch": fold_best_epoch, "val_loss": val_loss, "n_val": len(val_dataset)})
        print(f"[ABMIL] fold {fold} (ep {fold_best_epoch}): {fold_metrics}")

    metrics_df = pd.DataFrame(fold_rows)
    metrics_df.to_csv(output_dir / "abmil_cross_validation_metrics.csv", index=False)

    oof_metrics = metrics(oof_true, oof_prob)
    print(
        f"\n[ABMIL 5-Fold Mean] accuracy={metrics_df['accuracy'].mean():.4f} +/- {metrics_df['accuracy'].std():.4f} | "
        f"macro_f1={metrics_df['macro_f1'].mean():.4f} | auroc={metrics_df['auroc'].mean():.4f}"
    )
    print(f"[ABMIL Out-of-Fold] {oof_metrics}")

    if best_state is not None:
        torch.save({
            "model_state_dict": best_state,
            "config": cfg,
            "patient_labeling": "matched_r2_anomaly_label, fallback remark_tag",
            "backbone_weights": "ResNet18_Weights.DEFAULT (early layers frozen)",
        }, output_dir / "ABMIL_weights.pt")
    print(f"[ABMIL] saved {output_dir / 'ABMIL_weights.pt'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--skip-mil", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    set_seed(cfg["seed"])
    if cfg["device"] == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg["device"])
    print("Device:", device)

    if not args.skip_baseline:
        train_baseline(cfg, device)
    if not args.skip_mil:
        train_mil(cfg, device)


if __name__ == "__main__":
    main()
