"""Grad-CAM Visual & Quantitative Text-Shortcut Audit (REQ-02, Part 3B).

Owner: Hossein

Produces:
  1. Side-by-side comparison panels:
       [Raw Image + CRAFT Boxes] | [Raw Model Grad-CAM] | [Inpainted Image] | [Inpainted Model Grad-CAM]
  2. Quantitative shortcut shift metric (reports/gradcam_shortcut_audit.csv):
       - text_energy_ratio: fraction of Grad-CAM activation inside dilated CRAFT text boxes
       - text_vs_tissue_enrichment: mean CAM in text region / mean CAM in organ tissue region
  3. Supports both single-image CNNs (ImageBaseline) and patient-level MIL (GatedAttentionMIL,
     computing Grad-CAM on the highest-attention frame(s) in a patient bag).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torchvision import transforms
import yaml

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluation.cross_rad_eval import load_checkpoint_model, read_csv_rows
from models.abmil import GatedAttentionMIL
from models.baseline import ImageBaseline


def resolve_module_by_path(model: nn.Module, layer_path: str) -> nn.Module:
    """Resolve dotted attribute path such as 'backbone.layer4'."""
    curr: nn.Module = model
    for part in layer_path.split("."):
        if part.isdigit():
            curr = curr[int(part)]  # type: ignore[index]
        else:
            curr = getattr(curr, part)
    return curr


class GradCAM:
    """Standard Grad-CAM extractor compatible with CNN and GatedAttentionMIL."""

    def __init__(self, model: nn.Module, target_layer: Union[str, nn.Module] = "backbone.layer4") -> None:
        self.model = model
        self.layer = (
            resolve_module_by_path(model, target_layer)
            if isinstance(target_layer, str)
            else target_layer
        )
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._handles = [
            self.layer.register_forward_hook(self._save_activations),
            self.layer.register_full_backward_hook(self._save_gradients),
        ]

    def _save_activations(self, _module, _inp, output) -> None:
        self._activations = output.detach()

    def _save_gradients(self, _module, _grad_inp, grad_out) -> None:
        self._gradients = grad_out[0].detach()

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        is_mil: bool = False,
        frame_index: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float]:
        """Compute normalized [0, 1] Grad-CAM heatmap.

        Args:
            input_tensor: [1, 3, H, W] for single-image CNN, or [N_frames, 3, H, W] for MIL bag.
            target_class: Class index to explain; defaults to predicted argmax (or positive class for 1-logit MIL).
            is_mil: Set True when explaining GatedAttentionMIL.
            frame_index: For MIL, which frame in the bag to explain (defaults to highest-attention frame).

        Returns:
            (cam_2d [H, W] float32 in [0, 1], explained_class_id, confidence_prob)
        """
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        # Ensure gradients flow through frozen early layers if needed
        x = input_tensor.clone().detach().requires_grad_(True)
        out = self.model(x)

        if is_mil:
            logit, attention = out
            prob = float(torch.sigmoid(logit).item())
            pred_cls = int(prob >= 0.5)
            score = logit if (target_class is None or target_class == 1) else -logit
            score.backward()

            assert self._activations is not None and self._gradients is not None
            chosen_idx = int(torch.argmax(attention).item()) if frame_index is None else int(frame_index)
            acts = self._activations[chosen_idx : chosen_idx + 1]
            grads = self._gradients[chosen_idx : chosen_idx + 1]
            explained_cls = 1 if target_class is None else int(target_class)
        else:
            logits = out
            probs = F.softmax(logits, dim=-1)
            pred_cls = int(torch.argmax(probs, dim=-1)[0].item())
            explained_cls = pred_cls if target_class is None else int(target_class)
            prob = float(probs[0, explained_cls].item())
            score = logits[0, explained_cls]
            score.backward()

            assert self._activations is not None and self._gradients is not None
            acts = self._activations
            grads = self._gradients

        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy().astype(np.float32)

        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        return cam_np, explained_cls, prob


def build_craft_mask(height: int, width: int, boxes: Sequence, dilate_px: int = 4) -> np.ndarray:
    """Create binary [H, W] mask (uint8 0/1) from 4-point CRAFT polygons."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for box in boxes:
        pts = np.round(np.array(box, dtype=np.float32)).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    if dilate_px > 0 and mask.any():
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        mask = cv2.dilate(mask, kernel, iterations=1)
    return mask


def compute_text_focus_metrics(cam: np.ndarray, text_mask: np.ndarray) -> Dict[str, float]:
    """Quantify how much Grad-CAM activation falls inside burned-in CRAFT text regions."""
    if text_mask.shape != cam.shape:
        text_mask = cv2.resize(text_mask.astype(np.uint8), (cam.shape[1], cam.shape[0]), interpolation=cv2.INTER_NEAREST)

    mask_bool = text_mask > 0
    tissue_bool = ~mask_bool
    total_energy = float(cam.sum()) + 1e-8
    text_area_pct = float(mask_bool.mean()) * 100.0

    if not mask_bool.any():
        return {
            "text_area_pct": 0.0,
            "text_energy_pct": 0.0,
            "mean_cam_text": 0.0,
            "mean_cam_tissue": float(cam.mean()),
            "text_enrichment_ratio": 0.0,
        }

    text_energy_pct = float(cam[mask_bool].sum() / total_energy) * 100.0
    mean_text = float(cam[mask_bool].mean())
    mean_tissue = float(cam[tissue_bool].mean()) if tissue_bool.any() else 1e-8
    enrichment = mean_text / (mean_tissue + 1e-8)

    return {
        "text_area_pct": round(text_area_pct, 2),
        "text_energy_pct": round(text_energy_pct, 2),
        "mean_cam_text": round(mean_text, 4),
        "mean_cam_tissue": round(mean_tissue, 4),
        "text_enrichment_ratio": round(enrichment, 4),
    }


def overlay_cam_on_rgb(rgb_img: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend jet Grad-CAM heatmap onto an RGB uint8 image."""
    h, w = rgb_img.shape[:2]
    cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
    heatmap_bgr = cv2.applyColorMap(np.uint8(np.clip(cam_resized * 255.0, 0, 255)), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * rgb_img.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def draw_craft_boxes_on_rgb(rgb_img: np.ndarray, boxes: Sequence) -> np.ndarray:
    """Draw CRAFT text polygons in bright lime green on a copy of the RGB image."""
    vis = rgb_img.copy()
    for box in boxes:
        pts = np.round(np.array(box, dtype=np.float32)).astype(np.int32)
        cv2.polylines(vis, [pts], isClosed=True, color=(50, 255, 80), thickness=2)
    return vis


def save_side_by_side_panel(
    raw_rgb: np.ndarray,
    inpainted_rgb: np.ndarray,
    raw_cam: np.ndarray,
    inpainted_cam: np.ndarray,
    boxes: Sequence,
    raw_meta: Dict[str, object],
    inpainted_meta: Dict[str, object],
    title: str,
    save_path: Union[str, Path],
    alpha: float = 0.45,
) -> Path:
    """Save 4-panel Grad-CAM comparison proving focus shift from text to organ tissue."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    raw_boxed = draw_craft_boxes_on_rgb(raw_rgb, boxes)
    raw_overlay = overlay_cam_on_rgb(raw_rgb, raw_cam, alpha=alpha)
    inp_overlay = overlay_cam_on_rgb(inpainted_rgb, inpainted_cam, alpha=alpha)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), dpi=170)
    panels = [
        (raw_boxed, f"1. Raw + CRAFT Boxes\n(text area={raw_meta['text_area_pct']:.1f}%)"),
        (
            raw_overlay,
            f"2. Raw Model Grad-CAM\npred={raw_meta['pred_name']} ({raw_meta['prob']:.2f}) | "
            f"text CAM={raw_meta['text_energy_pct']:.1f}%",
        ),
        (inpainted_rgb, "3. Telea Inpainted\n(burned-in text removed)"),
        (
            inp_overlay,
            f"4. Inpainted Model Grad-CAM\npred={inpainted_meta['pred_name']} ({inpainted_meta['prob']:.2f}) | "
            f"text CAM={inpainted_meta['text_energy_pct']:.1f}%",
        ),
    ]

    for ax, (img, subtitle) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(subtitle, fontsize=9.5, fontweight="bold")
        ax.axis("off")

    fig.suptitle(title, fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def run_raw_vs_inpainted_audit(
    config_path: Union[str, Path],
    raw_ckpt: Union[str, Path],
    inpainted_ckpt: Union[str, Path],
    task: str = "organ_10class",
    radiologist: str = "R2",
    max_samples: int = 20,
) -> Path:
    """Compare Raw vs Inpainted CNN models via Grad-CAM on real cross-radiologist samples."""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    splits_cfg = yaml.safe_load(Path(cfg["splits_config"]).read_text(encoding="utf-8"))
    device = torch.device("cuda" if (cfg["device"] == "auto" and torch.cuda.is_available()) else "cpu")

    task_cfg = splits_cfg["tasks"][task]
    raw_root = Path(splits_cfg["paths"]["image_versions"]["raw"])
    inp_root = Path(splits_cfg["paths"]["image_versions"]["inpainted_telea"])
    craft_map = json.loads(Path(splits_cfg["paths"]["craft_by_md5"]).read_text(encoding="utf-8"))

    rows = [r for r in read_csv_rows(task_cfg["split_csv"]) if r[task_cfg["radiologist_col"]] == radiologist]
    num_classes = int(task_cfg["num_classes"])
    class_names = [task_cfg["class_names"][i] for i in range(num_classes)]

    # Stratified sample selection (only images that actually contain CRAFT text boxes)
    per_cls = max(1, int(cfg["gradcam"].get("num_samples_per_class", 2)))
    selected: List[Dict[str, str]] = []
    counts_by_cls: Dict[int, int] = {}
    for r in rows:
        if not craft_map.get(r["md5"]):
            continue
        cid = int(r[task_cfg["label_col"]])
        if counts_by_cls.get(cid, 0) < per_cls:
            selected.append(r)
            counts_by_cls[cid] = counts_by_cls.get(cid, 0) + 1
        if len(selected) >= max_samples:
            break

    eval_tf = transforms.Compose([
        transforms.Resize((cfg["image_size"], cfg["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(cfg["normalization"]["mean"], cfg["normalization"]["std"]),
    ])

    raw_model = load_checkpoint_model(raw_ckpt, "cnn", num_classes=num_classes, device=device)
    inp_model = load_checkpoint_model(inpainted_ckpt, "cnn", num_classes=num_classes, device=device)

    out_dir = Path(cfg["gradcam"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    target_layer = cfg["gradcam"].get("target_layer", "backbone.layer4")
    dilate_px = int(cfg["gradcam"].get("dilate_px", 4))
    alpha = float(cfg["gradcam"].get("alpha", 0.45))

    audit_rows = []
    with GradCAM(raw_model, target_layer) as raw_gc, GradCAM(inp_model, target_layer) as inp_gc:
        for idx, r in enumerate(selected, start=1):
            rel = r[task_cfg["path_col"]]
            raw_path = raw_root / rel
            inp_path = inp_root / rel
            if not raw_path.exists() or not inp_path.exists():
                raise FileNotFoundError(f"Missing raw or inpainted image: {raw_path} / {inp_path}")

            raw_pil = Image.open(raw_path).convert("RGB")
            inp_pil = Image.open(inp_path).convert("RGB")
            raw_rgb = np.asarray(raw_pil)
            inp_rgb = np.asarray(inp_pil)
            boxes = craft_map.get(r["md5"], [])
            text_mask = build_craft_mask(raw_rgb.shape[0], raw_rgb.shape[1], boxes, dilate_px=dilate_px)

            raw_t = eval_tf(raw_pil).unsqueeze(0).to(device)
            inp_t = eval_tf(inp_pil).unsqueeze(0).to(device)

            true_id = int(r[task_cfg["label_col"]])
            raw_cam, raw_pred, raw_prob = raw_gc.generate(raw_t, target_class=None, is_mil=False)
            inp_cam, inp_pred, inp_prob = inp_gc.generate(inp_t, target_class=None, is_mil=False)

            raw_focus = compute_text_focus_metrics(raw_cam, text_mask)
            inp_focus = compute_text_focus_metrics(inp_cam, text_mask)

            panel_path = out_dir / f"gradcam_{idx:02d}_{class_names[true_id].replace('+', '_')}.png"
            save_side_by_side_panel(
                raw_rgb,
                inp_rgb,
                raw_cam,
                inp_cam,
                boxes,
                raw_meta={**raw_focus, "pred_name": class_names[raw_pred], "prob": raw_prob},
                inpainted_meta={**inp_focus, "pred_name": class_names[inp_pred], "prob": inp_prob},
                title=f"Grad-CAM Shortcut Audit #{idx} | True={class_names[true_id]} | {radiologist} | {rel}",
                save_path=panel_path,
                alpha=alpha,
            )

            audit_rows.append({
                "sample_idx": idx,
                "rel_path": rel,
                "md5": r["md5"],
                "true_class": class_names[true_id],
                "raw_pred": class_names[raw_pred],
                "raw_prob": round(raw_prob, 4),
                "inpainted_pred": class_names[inp_pred],
                "inpainted_prob": round(inp_prob, 4),
                "text_area_pct": raw_focus["text_area_pct"],
                "raw_text_energy_pct": raw_focus["text_energy_pct"],
                "inpainted_text_energy_pct": inp_focus["text_energy_pct"],
                "delta_text_energy_pct": round(inp_focus["text_energy_pct"] - raw_focus["text_energy_pct"], 2),
                "raw_text_enrichment": raw_focus["text_enrichment_ratio"],
                "inpainted_text_enrichment": inp_focus["text_enrichment_ratio"],
            })

    audit_csv = Path("reports/gradcam_shortcut_audit.csv")
    audit_csv.parent.mkdir(parents=True, exist_ok=True)
    if audit_rows:
        with open(audit_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
            writer.writeheader()
            writer.writerows(audit_rows)

        mean_raw = float(np.mean([r["raw_text_energy_pct"] for r in audit_rows]))
        mean_inp = float(np.mean([r["inpainted_text_energy_pct"] for r in audit_rows]))
        print(
            f"[Grad-CAM Audit] {len(audit_rows)} panels saved -> {out_dir}\n"
            f"  Mean CAM energy on CRAFT text: Raw={mean_raw:.2f}% -> Inpainted={mean_inp:.2f}% "
            f"(shift={mean_inp - mean_raw:+.2f} pp)"
        )
    return audit_csv


def _run_self_test() -> None:
    """Verify Grad-CAM extraction on CNN and GatedAttentionMIL plus text-focus metrics & panel rendering."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    # 1. CNN Grad-CAM test
    cnn = ImageBaseline(num_classes=10).to(device).eval()
    x_img = torch.randn(1, 3, 224, 224, device=device)
    with GradCAM(cnn, "backbone.layer4") as gc:
        cam_cnn, cls_id, prob = gc.generate(x_img, is_mil=False)
    assert cam_cnn.shape == (224, 224) and 0.0 <= cam_cnn.min() and cam_cnn.max() <= 1.0 + 1e-6

    # 2. MIL Grad-CAM test (explaining top-attention frame in patient bag)
    mil = GatedAttentionMIL(pretrained=False, freeze_early_layers=True).to(device).eval()
    bag = torch.randn(5, 3, 224, 224, device=device)
    with GradCAM(mil, "backbone.layer4") as gc:
        cam_mil, mil_cls, mil_prob = gc.generate(bag, is_mil=True)
    assert cam_mil.shape == (224, 224) and 0.0 <= cam_mil.min() and cam_mil.max() <= 1.0 + 1e-6

    # 3. Quantitative text-focus metric test
    fake_boxes = [[[10, 10], [90, 10], [90, 40], [10, 40]]]
    mask = build_craft_mask(224, 224, fake_boxes, dilate_px=3)
    focus = compute_text_focus_metrics(cam_cnn, mask)
    assert "text_energy_pct" in focus and "text_enrichment_ratio" in focus

    print(
        f"[Grad-CAM Self-Test] CNN cam={cam_cnn.shape} (cls={cls_id}, prob={prob:.3f}) | "
        f"MIL cam={cam_mil.shape} (cls={mil_cls}, prob={mil_prob:.3f}) | "
        f"text_focus={focus}"
    )
    print("[Grad-CAM Self-Test] All checks passed!")


def main() -> None:
    parser = argparse.ArgumentParser(description="SonoDebias-MIL Grad-CAM Shortcut Audit")
    parser.add_argument("--config", default="configs/train_abmil_tta.yaml")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--raw-ckpt", type=str, default=None)
    parser.add_argument("--inpainted-ckpt", type=str, default=None)
    parser.add_argument("--task", choices=["organ_10class", "anomaly_binary"], default="organ_10class")
    parser.add_argument("--radiologist", choices=["R1", "R2"], default="R2")
    parser.add_argument("--max-samples", type=int, default=20)
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
    elif args.raw_ckpt and args.inpainted_ckpt:
        run_raw_vs_inpainted_audit(
            config_path=args.config,
            raw_ckpt=args.raw_ckpt,
            inpainted_ckpt=args.inpainted_ckpt,
            task=args.task,
            radiologist=args.radiologist,
            max_samples=args.max_samples,
        )
    else:
        print("Provide --self-test or both --raw-ckpt and --inpainted-ckpt.")


if __name__ == "__main__":
    main()
