"""Build leakage-verified cross-radiologist and patient-wise MIL split tables."""

from pathlib import Path
import pandas as pd

RAW_ROOT = Path("data/raw/dataset publish")
META_CSV = Path("data/processed/metadata_master.csv")
OUT_DIR = Path("data/processed")

ORGAN_CLASS_TO_ID = {
    "AA": 0,
    "GB": 1,
    "Hepatic": 2,
    "Kidney": 3,
    "Liver": 4,
    "Ovaries": 5,
    "Pancreas": 6,
    "Portal": 7,
    "Spleen": 8,
    "UB+prostrate+uterous+cervix": 9,
}

NORMAL_KEYWORDS = (
    "normal",
    "unremarkable",
    "no abnormality",
    "no focal lesion",
    "within normal",
    "nad",
)


def deduplicate_cross_rad(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Deduplicate within each radiologist and drop any R1∩R2 MD5 overlap from R2."""
    before = len(df)
    r1 = df[df["radiologist"] == "R1"].drop_duplicates(subset=["md5"], keep="first")
    r2 = df[df["radiologist"] == "R2"].drop_duplicates(subset=["md5"], keep="first")

    r1_md5 = set(r1["md5"])
    overlap_mask = r2["md5"].isin(r1_md5)
    overlap_count = int(overlap_mask.sum())
    r2_clean = r2[~overlap_mask]

    clean_df = pd.concat([r1, r2_clean], ignore_index=True)
    final_overlap = len(set(r1["md5"]).intersection(set(r2_clean["md5"])))
    print(
        f"[{name}] Raw={before} -> Clean={len(clean_df)} "
        f"(R1={len(r1)}, R2={len(r2_clean)}, dropped_cross_overlap={overlap_count}, final_overlap={final_overlap})"
    )
    return clean_df


def infer_remark_label(remark: str) -> str:
    """Heuristically tag free-text clinical remarks as normal vs abnormal for audit."""
    if not isinstance(remark, str) or not remark.strip():
        return "unknown"
    text = remark.strip().lower()
    if any(kw in text for kw in NORMAL_KEYWORDS) and "abnormal" not in text:
        return "normal_candidate"
    return "abnormal_candidate"


def main() -> None:
    df = pd.read_csv(META_CSV)

    # 1. Cross-radiologist Organ Classification (10 classes, 0% MD5 leakage)
    org_df = df[df["top_folder"].isin(["organ_classification_1", "organ_classification_2"])].copy()
    org_df["radiologist"] = org_df["top_folder"].map(
        {"organ_classification_1": "R1", "organ_classification_2": "R2"}
    )
    org_df["class_name"] = org_df["parent_folder"]
    org_df["class_id"] = org_df["class_name"].map(ORGAN_CLASS_TO_ID)
    org_df = org_df.dropna(subset=["class_id"]).copy()
    org_df["class_id"] = org_df["class_id"].astype(int)
    org_df = deduplicate_cross_rad(org_df, "ORGAN_10_CLASS")
    org_df[
        ["rel_path", "radiologist", "class_id", "class_name", "width", "height", "md5"]
    ].to_csv(OUT_DIR / "organ_cross_rad.csv", index=False)

    # 2. Cross-radiologist Binary Anomaly Detection (0% MD5 leakage)
    anom_df = df[df["top_folder"].isin(["Anomaly_detection_1", "Anomaly_detection_2"])].copy()
    anom_df["radiologist"] = anom_df["top_folder"].map(
        {"Anomaly_detection_1": "R1", "Anomaly_detection_2": "R2"}
    )
    anom_df["label_name"] = anom_df["parent_folder"].str.lower()
    anom_df["label"] = anom_df["label_name"].map({"normal": 0, "abnormal": 1})
    anom_df = deduplicate_cross_rad(anom_df, "ANOMALY_BINARY")
    anom_df[
        ["rel_path", "radiologist", "label", "label_name", "width", "height", "md5"]
    ].to_csv(OUT_DIR / "anomaly_cross_rad.csv", index=False)

    # 3. Patient-Wise MIL Table (170 patients from Radiologist 2)
    pw_df = df[df["top_folder"] == "Patient_Wise"].copy()
    pw_df["patient_id"] = pw_df["parent_folder"].astype(str).str.extract(r"(\d+)").astype(int)

    # Map known R2 anomaly labels by MD5
    r2_anom_map = (
        anom_df[anom_df["radiologist"] == "R2"]
        .drop_duplicates("md5")
        .set_index("md5")["label_name"]
        .to_dict()
    )
    pw_df["matched_r2_anomaly_label"] = pw_df["md5"].map(r2_anom_map).fillna("unmatched")

    # Join Metadata.xlsx remarks (regex-clean Patient_Number like '124 *')
    meta_xlsx = pd.read_excel(RAW_ROOT / "Patient_Wise/Metadata.xlsx")
    meta_xlsx = meta_xlsx[["Patient_Number", "Remarks"]].dropna(subset=["Patient_Number"]).copy()
    meta_xlsx["patient_id"] = (
        meta_xlsx["Patient_Number"].astype(str).str.extract(r"(\d+)")
    )
    meta_xlsx = meta_xlsx.dropna(subset=["patient_id"]).copy()
    meta_xlsx["patient_id"] = meta_xlsx["patient_id"].astype(int)
    meta_xlsx["remark_tag"] = meta_xlsx["Remarks"].apply(infer_remark_label)

    # Deterministic 5-fold patient-level split (0% patient leakage)
    unique_pids = sorted(pw_df["patient_id"].unique())
    pid_to_fold = {pid: idx % 5 for idx, pid in enumerate(unique_pids)}
    pw_df["fold"] = pw_df["patient_id"].map(pid_to_fold)

    pw_df = pw_df.merge(meta_xlsx[["patient_id", "Remarks", "remark_tag"]], on="patient_id", how="left")
    pw_df[
        [
            "patient_id",
            "fold",
            "rel_path",
            "width",
            "height",
            "md5",
            "matched_r2_anomaly_label",
            "remark_tag",
            "Remarks",
        ]
    ].to_csv(OUT_DIR / "patient_wise_mil.csv", index=False)

    print(f"[PATIENT_WISE_MIL] Patients={pw_df['patient_id'].nunique()} | Images={len(pw_df)}")
    print("Matched R2 anomaly labels inside Patient_Wise:")
    print(pw_df["matched_r2_anomaly_label"].value_counts().to_string())
    print("\nRemark tag distribution (patient level):")
    print(meta_xlsx["remark_tag"].value_counts().to_string())


if __name__ == "__main__":
    main()
    