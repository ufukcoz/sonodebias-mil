import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torchvision import transforms

from models.abmil import GatedAttentionMIL


def patient_label(df: pd.DataFrame, patient_id) -> int:
    bag = df[df["patient_id"] == patient_id]
    matched = bag["matched_r2_anomaly_label"].replace("unmatched", pd.NA).dropna()
    if len(matched) > 0:
        name = matched.mode().iloc[0]
    else:
        name = bag["remark_tag"].mode().iloc[0]
    return int(name in {"abnormal", "abnormal_candidate"})


@torch.no_grad()
def predict_patient_bag(
    model: GatedAttentionMIL,
    bag: torch.Tensor,
    device: torch.device,
    chunk_size: int = 64,
):
    feats = []
    for start in range(0, len(bag), chunk_size):
        chunk = bag[start : start + chunk_size].to(device)
        feats.append(model.backbone(chunk))
    backbone_out = torch.cat(feats, dim=0)
    h = model.embedding(backbone_out)
    gate = model.attention_v(h) * model.attention_u(h)
    attention_logits = model.attention_w(gate).squeeze(-1)
    attention = torch.softmax(attention_logits, dim=0)
    pooled = torch.sum(attention.unsqueeze(-1) * h, dim=0)
    logit = model.classifier(pooled).squeeze(-1)
    return float(torch.sigmoid(logit).item()), attention.cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument("--weights", default="reports/model_outputs/ABMIL_weights.pt")
    parser.add_argument("--chunk-size", type=int, default=64)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    patient_csv = Path(cfg["paths"]["patient_csv"])
    image_root = Path(cfg["paths"]["inpainted"])
    output_dir = Path(cfg["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(patient_csv)
    path_col = next(
        (c for c in ["rel_path", "inpainted_rel_path", "image_path", "path"] if c in df.columns),
        None,
    )
    if path_col is None:
        raise KeyError(f"Goruntu yolu sutunu bulunamadi. Mevcut sutunlar: {list(df.columns)}")

    eval_transform = transforms.Compose([
        transforms.Resize((cfg["image_size"], cfg["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    checkpoint = torch.load(args.weights, map_location=device, weights_only=False)
    model = GatedAttentionMIL(
        embedding_dim=cfg["mil"]["embedding_dim"],
        attention_dim=cfg["mil"]["attention_dim"],
        dropout=cfg["mil"]["dropout"],
        pretrained=False,
        freeze_early_layers=True,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    frame_rows = []
    patient_rows = []
    patient_ids = sorted(df["patient_id"].unique().tolist())

    for pid in patient_ids:
        sub = df[df["patient_id"] == pid].reset_index(drop=True)
        tensors = []
        valid_paths = []

        for rel_path in sub[path_col].tolist():
            img_path = image_root / str(rel_path)
            if img_path.exists():
                image = Image.open(img_path).convert("RGB")
                tensors.append(eval_transform(image))
                valid_paths.append(str(rel_path))

        if not tensors:
            continue

        bag = torch.stack(tensors, dim=0)
        pred_prob, attention = predict_patient_bag(model, bag, device, chunk_size=args.chunk_size)
        true_label = patient_label(df, pid)
        pred_label = int(pred_prob >= 0.5)
        bag_size = len(valid_paths)

        order = np.argsort(-attention)
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, bag_size + 1)

        for rel_path, attn_w, rank in zip(valid_paths, attention, ranks):
            frame_rows.append({
                "patient_id": pid,
                "rel_path": rel_path,
                "attention_weight": float(attn_w),
                "attention_rank": int(rank),
                "bag_size": bag_size,
                "pred_prob": pred_prob,
                "pred_label": pred_label,
                "true_label": true_label,
            })

        top_idx = int(order[0])
        patient_rows.append({
            "patient_id": pid,
            "true_label": true_label,
            "pred_label": pred_label,
            "pred_prob": pred_prob,
            "bag_size": bag_size,
            "top_frame_path": valid_paths[top_idx],
            "top_frame_attention": float(attention[top_idx]),
        })

    frame_df = pd.DataFrame(frame_rows).sort_values(
        ["patient_id", "attention_rank"], ascending=[True, True]
    )
    patient_df = pd.DataFrame(patient_rows).sort_values("patient_id")

    frame_out = output_dir / "abmil_attention_weights.csv"
    patient_out = output_dir / "abmil_patient_predictions.csv"
    frame_df.to_csv(frame_out, index=False)
    patient_df.to_csv(patient_out, index=False)

    print(f"Toplam hasta: {len(patient_df)} | Toplam kare: {len(frame_df)}")
    print(f"Kaydedildi: {frame_out}")
    print(f"Kaydedildi: {patient_out}")
    print("\nOrnek ilk 5 satir:")
    print(frame_df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
