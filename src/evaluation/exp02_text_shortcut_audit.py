"""EXP-02: Quantify burned-in text shortcut using text_only_control images."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

PROC_ROOT = Path("data/processed")
TEXT_ONLY_ROOT = PROC_ROOT / "text_only_control"
OUT_CSV = Path("reports/exp02_text_shortcut_results.csv")
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)


class TextOnlyDataset(Dataset):
    """Load text-only control images listed in organ_cross_rad.csv."""

    def __init__(self, df: pd.DataFrame, root: Path, transform) -> None:
        self.paths = [root / p for p in df["rel_path"]]
        self.labels = df["class_id"].to_numpy()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]


@torch.no_grad()
def extract_features(df: pd.DataFrame, model: torch.nn.Module, transform, device: str, batch_size: int = 64):
    """Extract frozen ResNet-18 penultimate embeddings."""
    loader = DataLoader(TextOnlyDataset(df, TEXT_ONLY_ROOT, transform), batch_size=batch_size, shuffle=False)
    feats, labels = [], []
    for x, y in loader:
        emb = model(x.to(device)).cpu().numpy()
        feats.append(emb)
        labels.append(y.numpy())
    return np.vstack(feats), np.concatenate(labels)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running EXP-02 (Text-Only Shortcut Audit) on {device}...")

    df = pd.read_csv(PROC_ROOT / "organ_cross_rad.csv")
    r1_df = df[df["radiologist"] == "R1"].reset_index(drop=True)
    r2_df = df[df["radiologist"] == "R2"].reset_index(drop=True)

    weights = models.ResNet18_Weights.DEFAULT
    backbone = models.resnet18(weights=weights)
    backbone.fc = torch.nn.Identity()
    backbone = backbone.to(device).eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    print(f"Extracting embeddings for R1 ({len(r1_df)}) and R2 ({len(r2_df)}) text-only images...")
    x_r1, y_r1 = extract_features(r1_df, backbone, transform, device)
    x_r2, y_r2 = extract_features(r2_df, backbone, transform, device)

    clf = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")

    # 1. Within-R1 5-fold CV (measures how strongly R1 text alone leaks organ labels)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_r1_cv = cross_val_predict(clf, x_r1, y_r1, cv=skf)
    r1_cv_acc = accuracy_score(y_r1, y_r1_cv) * 100
    r1_cv_f1 = f1_score(y_r1, y_r1_cv, average="macro") * 100

    # 2. Cross-radiologist R1 -> R2 on text-only images
    clf.fit(x_r1, y_r1)
    y_r2_pred = clf.predict(x_r2)
    r1_to_r2_acc = accuracy_score(y_r2, y_r2_pred) * 100
    r1_to_r2_f1 = f1_score(y_r2, y_r2_pred, average="macro") * 100

    # 3. Majority-class baseline for reference
    maj_r1 = (pd.Series(y_r1).value_counts().iloc[0] / len(y_r1)) * 100
    maj_r2 = (pd.Series(y_r2).value_counts().iloc[0] / len(y_r2)) * 100

    results = pd.DataFrame([
        {
            "experiment": "EXP-02_text_only",
            "protocol": "R1_5fold_CV",
            "accuracy_pct": round(r1_cv_acc, 2),
            "macro_f1_pct": round(r1_cv_f1, 2),
            "majority_baseline_pct": round(maj_r1, 2),
            "random_chance_pct": 10.00,
        },
        {
            "experiment": "EXP-02_text_only",
            "protocol": "R1_to_R2_cross_rad",
            "accuracy_pct": round(r1_to_r2_acc, 2),
            "macro_f1_pct": round(r1_to_r2_f1, 2),
            "majority_baseline_pct": round(maj_r2, 2),
            "random_chance_pct": 10.00,
        },
    ])
    results.to_csv(OUT_CSV, index=False)

    print("\n=== EXP-02 TEXT-ONLY SHORTCUT AUDIT RESULTS ===")
    print(results.to_string(index=False))
    print(f"\nSaved to {OUT_CSV}")


if __name__ == "__main__":
    main()