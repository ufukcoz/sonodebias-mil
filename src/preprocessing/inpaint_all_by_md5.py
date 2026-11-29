"""Generate inpainted, black-masked, and text-only datasets for all images using craft_by_md5.json."""

import argparse
import json
import shutil
from pathlib import Path
import cv2
import numpy as np
import pandas as pd


def build_text_mask(height: int, width: int, boxes: list, dilate_px: int = 4) -> np.ndarray:
    """Build a dilated binary mask from 4-point CRAFT polygons."""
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch inpaint all dataset folders using MD5 CRAFT map.")
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/dataset publish"))
    parser.add_argument("--meta-csv", type=Path, default=Path("data/processed/metadata_master.csv"))
    parser.add_argument("--craft-json", type=Path, default=Path("data/processed/craft_by_md5.json"))
    parser.add_argument("--out-root", type=Path, default=Path("data/processed"))
    parser.add_argument("--dilate-px", type=int, default=4)
    parser.add_argument("--inpaint-radius", type=int, default=3)
    args = parser.parse_args()

    df = pd.read_csv(args.meta_csv)
    md5_boxes = json.loads(args.craft_json.read_text(encoding="utf-8"))

    inpaint_root = args.out_root / "inpainted_telea"
    masked_root = args.out_root / "masked_black"
    text_root = args.out_root / "text_only_control"

    # Cache first output paths per MD5 to avoid recomputing inpainting for duplicates
    md5_cache: dict[str, tuple[Path, Path, Path]] = {}
    computed = 0
    copied = 0
    missing = 0

    for idx, row in enumerate(df.itertuples(index=False), start=1):
        rel_path = Path(row.rel_path)
        out_inpaint = inpaint_root / rel_path
        out_masked = masked_root / rel_path
        out_text = text_root / rel_path

        for p in (out_inpaint, out_masked, out_text):
            p.parent.mkdir(parents=True, exist_ok=True)

        if row.md5 in md5_cache:
            src_inp, src_msk, src_txt = md5_cache[row.md5]
            shutil.copy2(src_inp, out_inpaint)
            shutil.copy2(src_msk, out_masked)
            shutil.copy2(src_txt, out_text)
            copied += 1
        else:
            src_img_path = args.raw_root / rel_path
            img = cv2.imread(str(src_img_path))
            if img is None:
                missing += 1
                continue

            h, w = img.shape[:2]
            boxes = md5_boxes.get(row.md5, [])
            mask = build_text_mask(h, w, boxes, dilate_px=args.dilate_px)

            inpainted = cv2.inpaint(img, mask, inpaintRadius=args.inpaint_radius, flags=cv2.INPAINT_TELEA)
            masked_black = img.copy()
            masked_black[mask > 0] = 0
            text_only = np.zeros_like(img)
            text_only[mask > 0] = img[mask > 0]

            cv2.imwrite(str(out_inpaint), inpainted)
            cv2.imwrite(str(out_masked), masked_black)
            cv2.imwrite(str(out_text), text_only)

            md5_cache[row.md5] = (out_inpaint, out_masked, out_text)
            computed += 1

        if idx % 1000 == 0 or idx == len(df):
            print(f"Progress: {idx}/{len(df)} | Computed unique: {computed} | Copied dups: {copied} | Missing: {missing}")

    print(f"All done! Unique inpainted: {computed} | Duplicates mirrored: {copied} | Missing: {missing}")


if __name__ == "__main__":
    main()