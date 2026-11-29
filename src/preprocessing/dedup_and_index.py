"""Scan data/raw, compute MD5 hashes to flag duplicates, and inspect metadata files."""

import hashlib
import json
from pathlib import Path
import pandas as pd
from PIL import Image

RAW_DIR = Path("data/raw/dataset publish")
OUT_CSV = Path("data/processed/metadata_master.csv")
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def compute_md5(path: Path) -> str:
    """Return the hexadecimal MD5 digest of a file."""
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def infer_radiologist_group(top_folder: str) -> str:
    """Infer radiologist source from the top-level folder name."""
    name = top_folder.lower()
    if name.endswith("_1") or "organ_classification+anomaly_detection" in name:
        return "R1"
    if name.endswith("_2") or "patient_wise" in name:
        return "R2_or_PatientWise"
    return "unknown"


def main() -> None:
    rows = []
    for img_path in sorted(RAW_DIR.rglob("*")):
        if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
            rel = img_path.relative_to(RAW_DIR)
            parts = rel.parts
            top_folder = parts[0] if len(parts) > 1 else "root"
            parent_folder = parts[-2] if len(parts) > 1 else ""

            try:
                with Image.open(img_path) as im:
                    width, height = im.size
            except Exception:
                width, height = None, None

            rows.append({
                "rel_path": rel.as_posix(),
                "top_folder": top_folder,
                "radiologist_group": infer_radiologist_group(top_folder),
                "parent_folder": parent_folder,
                "filename": img_path.name,
                "width": width,
                "height": height,
                "md5": compute_md5(img_path),
            })

    if not rows:
        print("WARNING: No images found under data/raw/. Please extract the dataset first.")
        raise SystemExit(1)

    df = pd.DataFrame(rows)
    df["is_duplicate_md5"] = df.duplicated(subset=["md5"], keep="first")
    df.to_csv(OUT_CSV, index=False)

    print("=== DATASET SUMMARY ===")
    print(f"Total image files : {len(df)}")
    print(f"Unique MD5 hashes : {df['md5'].nunique()}")
    print(f"Duplicate files   : {df['is_duplicate_md5'].sum()}")
    print("\n=== FOLDER DISTRIBUTION ===")
    print(df["top_folder"].value_counts())

    json_files = sorted(RAW_DIR.rglob("*.json"))
    xlsx_files = sorted(RAW_DIR.rglob("*.xlsx"))
    txt_files = sorted(RAW_DIR.rglob("*.txt"))

    print("\n=== AUXILIARY FILES ===")
    print(f"JSON ({len(json_files)}):", [j.relative_to(RAW_DIR).as_posix() for j in json_files])
    print(f"XLSX ({len(xlsx_files)}):", [x.relative_to(RAW_DIR).as_posix() for x in xlsx_files])
    print(f"TXT  ({len(txt_files)}):", [t.relative_to(RAW_DIR).as_posix() for t in txt_files])

    if json_files:
        sample = json.loads(json_files[0].read_text(encoding="utf-8"))
        print("\n=== SAMPLE CRAFT JSON (FIRST 500 CHARS) ===")
        print(str(sample)[:500])

    if xlsx_files:
        try:
            xdf = pd.read_excel(xlsx_files[0])
            print("\n=== EXCEL COLUMNS & FIRST 3 ROWS ===")
            print("Columns:", list(xdf.columns))
            print(xdf.head(3))
        except Exception as exc:
            print(f"Failed to read Excel file: {exc}")


if __name__ == "__main__":
    main()