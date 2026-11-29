"""Remove burned-in ultrasound text overlays using CRAFT polygon coordinates."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def build_text_mask(height: int, width: int, boxes: list, dilate_px: int = 4) -> np.ndarray:
    """Create a binary mask from CRAFT quadrilateral polygons and dilate it."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for box in boxes:
        pts = np.round(np.array(box, dtype=np.float32)).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)

    if dilate_px > 0 and np.any(mask):
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1)
        )
        mask = cv2.dilate(mask, kernel, iterations=1)
    return mask


def process_dataset(
    source_dir: Path,
    json_path: Path,
    out_root: Path,
    dilate_px: int = 4,
    inpaint_radius: int = 3,
    limit: int | None = None,
    save_previews: int = 10,
) -> None:
    """Apply inpainting, black masking, and text-only extraction."""
    with json_path.open("r", encoding="utf-8") as f:
        coords_map = json.load(f)

    inpaint_dir = out_root / "inpainted_telea" / source_dir.name
    masked_dir = out_root / "masked_black" / source_dir.name
    text_only_dir = out_root / "text_only_control" / source_dir.name
    preview_dir = out_root / "preview_grid" / source_dir.name

    for d in (inpaint_dir, masked_dir, text_only_dir, preview_dir):
        d.mkdir(parents=True, exist_ok=True)

    items = list(coords_map.items())
    if limit is not None:
        items = items[:limit]

    processed = 0
    missing = 0

    for rel_key, meta in items:
        img_path = source_dir / rel_key
        if not img_path.exists():
            missing += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            missing += 1
            continue

        h, w = img.shape[:2]
        boxes = meta.get("boxes", [])
        mask = build_text_mask(h, w, boxes, dilate_px=dilate_px)

        # 1. OpenCV Telea inpainting
        inpainted = cv2.inpaint(img, mask, inpaintRadius=inpaint_radius, flags=cv2.INPAINT_TELEA)

        # 2. Black-box masked version (ablation)
        masked_black = img.copy()
        masked_black[mask > 0] = 0

        # 3. Text-only control version (shortcut audit)
        text_only = np.zeros_like(img)
        text_only[mask > 0] = img[mask > 0]

        for base_dir, out_img in (
            (inpaint_dir, inpainted),
            (masked_dir, masked_black),
            (text_only_dir, text_only),
        ):
            out_path = base_dir / rel_key
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), out_img)

        if processed < save_previews:
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            grid = np.hstack([img, mask_bgr, inpainted])
            preview_name = rel_key.replace("/", "_").replace("\\", "_")
            cv2.imwrite(str(preview_dir / preview_name), grid)

        processed += 1

    print(f"Done. Processed: {processed} | Missing/unreadable: {missing}")
    print(f"Check side-by-side previews in: {preview_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Remove text overlays using CRAFT JSON.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("data/raw/dataset publish/organ_classification_2"),
    )
    parser.add_argument(
        "--json-path",
        type=Path,
        default=Path(
            "data/raw/dataset publish/organ_classification_2/craft_coordinates.json_organ2_complete.json"
        ),
    )
    parser.add_argument("--out-root", type=Path, default=Path("data/processed"))
    parser.add_argument("--dilate-px", type=int, default=4)
    parser.add_argument("--inpaint-radius", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None, help="Process only N images for quick testing.")
    args = parser.parse_args()

    process_dataset(
        source_dir=args.source_dir,
        json_path=args.json_path,
        out_root=args.out_root,
        dilate_px=args.dilate_px,
        inpaint_radius=args.inpaint_radius,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()