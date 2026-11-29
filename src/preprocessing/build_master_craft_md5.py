"""Run CRAFT text detection once per unique MD5 hash across the entire dataset."""

import argparse
import json
import time
from pathlib import Path
import easyocr
import pandas as pd
import torch


def detect_boxes(reader: easyocr.Reader, img_path: Path) -> list:
    """Run CRAFT text detection only and return 4-point polygon boxes."""
    horizontal_list, free_list = reader.detect(str(img_path))
    boxes = []

    if horizontal_list and horizontal_list[0]:
        for x_min, x_max, y_min, y_max in horizontal_list[0]:
            boxes.append([
                [float(x_min), float(y_min)],
                [float(x_max), float(y_min)],
                [float(x_max), float(y_max)],
                [float(x_min), float(y_max)],
            ])

    if free_list and free_list[0]:
        for poly in free_list[0]:
            boxes.append([[float(pt[0]), float(pt[1])] for pt in poly])

    return boxes


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MD5-keyed master CRAFT box map.")
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/dataset publish"))
    parser.add_argument("--meta-csv", type=Path, default=Path("data/processed/metadata_master.csv"))
    parser.add_argument(
        "--existing-json",
        type=Path,
        default=Path("data/raw/dataset publish/organ_classification_2/craft_coordinates.json_organ2_complete.json"),
    )
    parser.add_argument("--out-json", type=Path, default=Path("data/processed/craft_by_md5.json"))
    parser.add_argument("--save-every", type=int, default=25)
    args = parser.parse_args()

    df = pd.read_csv(args.meta_csv)
    unique_df = df.drop_duplicates(subset=["md5"], keep="first").reset_index(drop=True)

    # Load previous progress if resuming
    md5_boxes: dict[str, list] = {}
    if args.out_json.exists():
        md5_boxes = json.loads(args.out_json.read_text(encoding="utf-8"))
        print(f"Resumed {len(md5_boxes)} MD5 entries from {args.out_json}")

    # Seed from the authors' precomputed organ_classification_2 JSON (zero compute cost)
    if args.existing_json.exists():
        orig_map = json.loads(args.existing_json.read_text(encoding="utf-8"))
        organ2_df = df[df["top_folder"] == "organ_classification_2"]
        seeded = 0
        for row in organ2_df.itertuples(index=False):
            # rel_path looks like "organ_classification_2/AA/1.jpg"
            sub_key = row.rel_path.split("/", 1)[1] if "/" in row.rel_path else row.rel_path
            if sub_key in orig_map and row.md5 not in md5_boxes:
                md5_boxes[row.md5] = orig_map[sub_key].get("boxes", [])
                seeded += 1
        print(f"Seeded {seeded} unique MD5 entries from existing organ_classification_2 JSON.")

    todo_df = unique_df[~unique_df["md5"].isin(md5_boxes)].reset_index(drop=True)
    print(f"Total unique MD5s: {len(unique_df)} | Already done: {len(md5_boxes)} | Remaining: {len(todo_df)}")

    if len(todo_df) == 0:
        args.out_json.write_text(json.dumps(md5_boxes), encoding="utf-8")
        print("All unique images already have CRAFT boxes!")
        return

    use_gpu = torch.cuda.is_available()
    print(f"Starting EasyOCR CRAFT (GPU={use_gpu}) on {len(todo_df)} remaining unique images...")
    reader = easyocr.Reader(["en"], gpu=use_gpu, recognizer=False)

    t0 = time.time()
    for idx, row in enumerate(todo_df.itertuples(index=False), start=1):
        img_path = args.raw_root / row.rel_path
        try:
            md5_boxes[row.md5] = detect_boxes(reader, img_path)
        except Exception as exc:
            print(f"[WARN] Failed on {row.rel_path}: {exc}")
            md5_boxes[row.md5] = []

        if idx % args.save_every == 0 or idx == len(todo_df):
            args.out_json.write_text(json.dumps(md5_boxes), encoding="utf-8")
            elapsed = time.time() - t0
            rate = idx / max(elapsed, 1e-6)
            eta_min = (len(todo_df) - idx) / max(rate, 1e-6) / 60.0
            print(f"Progress: {idx}/{len(todo_df)} | {rate:.2f} img/s | ETA: {eta_min:.1f} min")

    args.out_json.write_text(json.dumps(md5_boxes), encoding="utf-8")
    print(f"Finished! Master MD5 CRAFT JSON saved to {args.out_json} ({len(md5_boxes)} entries).")


if __name__ == "__main__":
    main()