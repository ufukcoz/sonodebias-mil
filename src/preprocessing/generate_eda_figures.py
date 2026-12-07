"""Generate publication-ready EDA and before/after inpainting figures for the report."""

import json
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAW_ROOT = Path("data/raw/dataset publish")
PROC_ROOT = Path("data/processed")
FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def plot_organ_distribution(organ_df: pd.DataFrame) -> None:
    """Plot R1 vs R2 image counts across all 10 organ classes."""
    counts = organ_df.groupby(["class_name", "radiologist"]).size().unstack(fill_value=0)
    counts = counts.sort_values(by="R1", ascending=True)

    y = np.arange(len(counts))
    bar_h = 0.38

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(y + bar_h / 2, counts["R1"], height=bar_h, label="Radiologist 1 (Train)", color="#1D4ED8")
    ax.barh(y - bar_h / 2, counts["R2"], height=bar_h, label="Radiologist 2 (Test)", color="#0F766E")

    for i, (r1_val, r2_val) in enumerate(zip(counts["R1"], counts["R2"])):
        ax.text(r1_val + 8, i + bar_h / 2, str(r1_val), va="center", fontsize=9, color="#1E3A8A")
        ax.text(r2_val + 8, i - bar_h / 2, str(r2_val), va="center", fontsize=9, color="#115E59")

    ax.set_yticks(y)
    ax.set_yticklabels(counts.index, fontsize=10)
    ax.set_xlabel("Unique Images (0% MD5 Overlap)")
    ax.set_title("Organ Class Imbalance Across Radiologist 1 and Radiologist 2", fontweight="bold", pad=12)
    ax.legend(frameon=False, loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_organ_distribution_r1_vs_r2.png", dpi=300)
    plt.close()


def plot_anomaly_and_patient_bags(anom_df: pd.DataFrame, pw_df: pd.DataFrame) -> None:
    """Plot R1/R2 binary anomaly balance and Patient_Wise bag size histogram."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: Binary anomaly counts
    anom_counts = anom_df.groupby(["radiologist", "label_name"]).size().unstack(fill_value=0)
    x = np.arange(len(anom_counts))
    w = 0.35
    axes[0].bar(x - w / 2, anom_counts["normal"], width=w, label="Normal", color="#1D4ED8")
    axes[0].bar(x + w / 2, anom_counts["abnormal"], width=w, label="Abnormal", color="#DC2626")
    for i, (n_val, a_val) in enumerate(zip(anom_counts["normal"], anom_counts["abnormal"])):
        axes[0].text(i - w / 2, n_val + 35, str(n_val), ha="center", fontsize=9)
        axes[0].text(i + w / 2, a_val + 35, str(a_val), ha="center", fontsize=9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(anom_counts.index)
    axes[0].set_ylabel("Unique Images")
    axes[0].set_title("Binary Anomaly Distribution (R1 vs R2)", fontweight="bold")
    axes[0].legend(frameon=False)

    # Right: Images per patient histogram
    bag_sizes = pw_df.groupby("patient_id").size()
    axes[1].hist(bag_sizes, bins=18, color="#0F766E", edgecolor="white")
    axes[1].axvline(bag_sizes.median(), color="#0F172A", linestyle="--", linewidth=1.3,
                    label=f"Median = {bag_sizes.median():.0f} imgs/patient")
    axes[1].set_xlabel("Images per Patient Bag")
    axes[1].set_ylabel("Number of Patients (Total = 170)")
    axes[1].set_title("Patient_Wise MIL Bag Size Distribution", fontweight="bold")
    axes[1].legend(frameon=False)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_anomaly_and_patient_bags.png", dpi=300)
    plt.close()


def plot_text_box_stats(organ_df: pd.DataFrame, craft_map: dict) -> None:
    """Quantify burned-in text box counts per image across R1 and R2."""
    df = organ_df.copy()
    df["num_boxes"] = df["md5"].map(lambda m: len(craft_map.get(m, [])))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    r1_boxes = df.loc[df["radiologist"] == "R1", "num_boxes"]
    r2_boxes = df.loc[df["radiologist"] == "R2", "num_boxes"]

    bins = np.arange(0, max(df["num_boxes"].max(), 15) + 2) - 0.5
    ax.hist(r1_boxes, bins=bins, alpha=0.65, label=f"R1 (mean={r1_boxes.mean():.1f} boxes)", color="#1D4ED8", density=True)
    ax.hist(r2_boxes, bins=bins, alpha=0.65, label=f"R2 (mean={r2_boxes.mean():.1f} boxes)", color="#0F766E", density=True)
    ax.set_xlabel("Detected CRAFT Text Boxes per Image")
    ax.set_ylabel("Density")
    ax.set_title("Burned-In Text Overlay Density Differs Between Radiologists", fontweight="bold")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_craft_text_box_density.png", dpi=300)
    plt.close()


def plot_inpainting_collage(organ_df: pd.DataFrame, craft_map: dict, seed: int = 42) -> None:
    """Create a 4x3 collage (Raw | Text-Only Shortcut | Telea Inpainted) for presentation."""
    df = organ_df.copy()
    df["num_boxes"] = df["md5"].map(lambda m: len(craft_map.get(m, [])))
    # Pick 2 R1 and 2 R2 images that visibly have text boxes (>= 3 boxes)
    r1_samples = df[(df["radiologist"] == "R1") & (df["num_boxes"] >= 3)].sample(2, random_state=seed)
    r2_samples = df[(df["radiologist"] == "R2") & (df["num_boxes"] >= 3)].sample(2, random_state=seed)
    samples = pd.concat([r1_samples, r2_samples], ignore_index=True)

    fig, axes = plt.subplots(4, 3, figsize=(10.5, 11))
    col_titles = ["Original (Burned-In Text)", "Text-Only Control (Shortcut)", "Telea Inpainted (Debiased)"]

    for row_idx, row in enumerate(samples.itertuples(index=False)):
        raw_p = RAW_ROOT / row.rel_path
        txt_p = PROC_ROOT / "text_only_control" / row.rel_path
        inp_p = PROC_ROOT / "inpainted_telea" / row.rel_path

        for col_idx, p in enumerate((raw_p, txt_p, inp_p)):
            img = cv2.imread(str(p))
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[row_idx, col_idx].imshow(img_rgb)
            axes[row_idx, col_idx].axis("off")
            if row_idx == 0:
                axes[row_idx, col_idx].set_title(col_titles[col_idx], fontsize=11, fontweight="bold", pad=8)

        axes[row_idx, 0].set_ylabel(f"{row.radiologist} | {row.class_name}", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_inpainting_before_after_collage.png", dpi=300)
    plt.close()


def main() -> None:
    organ_df = pd.read_csv(PROC_ROOT / "organ_cross_rad.csv")
    anom_df = pd.read_csv(PROC_ROOT / "anomaly_cross_rad.csv")
    pw_df = pd.read_csv(PROC_ROOT / "patient_wise_mil.csv")
    craft_map = json.loads((PROC_ROOT / "craft_by_md5.json").read_text(encoding="utf-8"))

    plot_organ_distribution(organ_df)
    plot_anomaly_and_patient_bags(anom_df, pw_df)
    plot_text_box_stats(organ_df, craft_map)
    plot_inpainting_collage(organ_df, craft_map)

    print(f"Saved 4 presentation figures to: {FIG_DIR.resolve()}")


if __name__ == "__main__":
    main()