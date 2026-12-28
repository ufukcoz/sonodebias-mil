# SonoDebias-MIL: Debiasing Cross-Radiologist Abdominal Ultrasound Classification

SonoDebias-MIL is an open, leakage-free pipeline for auditing and reducing burned-in text shortcuts in cross-radiologist abdominal ultrasound classification. The project combines MD5 duplicate removal, CRAFT text detection, OpenCV Telea inpainting, a text-only shortcut control test, single-image and patient-level Gated Attention Multiple Instance Learning (ABMIL), label-free Test-Time Adaptation (TTA), and Grad-CAM visual audits.

## Motivation

In reference studies associated with the Scholars Junction Abdominal Ultrasound Dataset, organ classification accuracy drops from **87.81%** under a random 80/20 split on an earlier version of the dataset (Karim et al., 2025) to **62.31%** under cross-radiologist testing (Karim and Ball, 2026), a gap of **25.50 percentage points**. Two issues inflate standard evaluations: exact duplicate scans shared across folders and burned-in clinical text (organ labels, caliper measurements, and device parameters) that CNNs can memorize instead of reading anatomy.

## Dataset & Preprocessing

We use the **Scholars Junction Abdominal Ultrasound Dataset** (Karim, 2025; DOI: `10.54718/LZXF6315`, License: CC BY 4.0), containing 2D abdominal ultrasound scans from two radiologists (**R1** and **R2**).

- **Deduplication:** From **13,088** raw files in the downloaded archive, byte-level MD5 hashing removed **6,937** exact duplicates, leaving **6,151** distinct files (the official repository page lists **5,468** unique images across curated folders; minor re-encoding or metadata differences across subfolder exports produce 683 additional distinct MD5 hashes). We also dropped **11** overlapping scans shared between R1 and R2 to ensure **0** cross-radiologist leaks.
- **10-Class Organ Classification (`data/processed/organ_cross_rad.csv`):** **2,390** R1 train scans and **990** unseen R2 test scans.
- **Single-Image Anomaly Detection (`data/processed/anomaly_cross_rad.csv`):** **2,499** R1 train scans (1,774 normal / 725 abnormal) and **901** unseen R2 test scans (635 normal / 266 abnormal).
- **Patient-Level Anomaly Screening (`data/processed/patient_wise_mil.csv`):** **170** grouped patients (**2,326** scans; median 12 images/patient), with **41** normal (24.1%) and **129** abnormal (75.9%) patients.
- **Four Parallel Views:** `raw` (original scans), `text_only_control` (only CRAFT-detected text boxes visible), `masked_black` (text boxes covered with black rectangles), and `inpainted_telea` (text boxes filled from surrounding tissue using OpenCV Telea inpainting).
- **Input & Augmentation:** All images are resized to **224 x 224** and normalized with ImageNet statistics (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`).

## Main Results

All runs are logged in `reports/ablation_results.csv`.

### 1. Text-Only Shortcut Proof (EXP-02)

A frozen ImageNet-pretrained ResNet-18 feature extractor with linear Logistic Regression (`C = 1.0`, `class_weight = "balanced"`) trained exclusively on `text_only_control` images (zero ultrasound anatomy visible):

| Protocol | Accuracy (%) | Macro-F1 (%) | Notes |
| :--- | ---: | ---: | :--- |
| R1 5-Fold CV (`n = 2,390`) | 68.49 | 67.44 | Well above 10.00% random / 24.85% majority baseline |
| R1 to R2 Cross-Radiologist (`n = 990`) | 33.94 | 26.15 | **-34.55 pts drop** across radiologists |

### 2. Cross-Radiologist 10-Class Organ Classification (R1 to R2, `n = 990`)

| Experiment & View | Model / TTA | Accuracy (%) | Macro-F1 (%) | AUROC |
| :--- | :--- | ---: | ---: | ---: |
| EXP-01 (`raw`) | ResNet-18 / None | 68.08 | 55.39 | 0.9461 |
| EXP-03 (`masked_black`) | ResNet-18 / None | 64.65 | 48.87 | 0.9287 |
| EXP-04 (`inpainted_telea`) | ResNet-18 / None | 65.76 | 50.82 | 0.9073 |
| EXP-06 (`inpainted_telea` + AdaBN) | ResNet-18 / AdaBN | 67.68 | 51.91 | 0.9016 |
| EXP-06 (`inpainted_telea` + AdaBN+TTAug) | ResNet-18 / AdaBN+TTAug | 68.28 | 52.08 | 0.9068 |

- From the EXP-04 R2 confusion matrix (`reports/figures/confusion_matrices/cm_exp-04_organ_10class_R1_to_R2_none.png`), the debiased model achieves **53.16% Macro Precision** and **55.48% Macro Recall** (**71.08% Weighted Precision**, **65.76% Weighted Recall**).
- `AdaBN+TTAug` raises clean R2 accuracy from **65.76%** to **68.28%** (+2.52 pts), exceeding the raw model in overall accuracy (68.08%) and beating the **62.31%** cross-radiologist reference benchmark (Karim and Ball, 2026) by **5.97 points**, while remaining below the raw model on Macro-F1 (52.08% vs. 55.39%) and AUROC (0.9068 vs. 0.9461).

### 3. Anomaly Screening: Single-Image vs. Patient-Level ABMIL (`inpainted_telea`)

| Experiment & Task | Evaluation Protocol | Accuracy (%) | Macro-F1 (%) | AUROC |
| :--- | :--- | ---: | ---: | ---: |
| EXP-04 (Single-Image Anomaly) | R1 to R2 holdout (`n = 901`) | 60.49 | 56.81 | 0.5994 |
| EXP-06 (Single-Image + TTAug) | R1 to R2 holdout (`n = 901`) | 61.82 | 57.96 | - |
| EXP-05 (Patient-Level ABMIL) | 5-Fold Patient-Disjoint CV (170 pts, 41 normal / 129 abnormal) | 71.18 ± 5.66 | 67.92 | 0.7012 |

> **Notes on Anomaly Evaluation:**
> - EXP-04 (R1-to-R2 holdout, `n = 901`) and EXP-05 (5-fold patient-disjoint CV across 170 patients) use different evaluation protocols and are not a strict one-to-one split comparison.
> - Due to class imbalance, a majority-class predictor reaches **70.5%** accuracy on R2 single-image anomaly (`635/901`) and **75.9%** at the patient level (`129/170`); our class-weighted models prioritize balanced recall and AUROC over majority-class accuracy.
> - The `EXP-06` patient-level TTA rows in `reports/ablation_results.csv` (`77.65%` / `0.7902` AUROC) evaluated a single checkpoint (`ABMIL_weights.pt`) over all 170 patients without out-of-fold separation and used a different label mapping (`60` normal / `110` abnormal). They are excluded from final report comparisons and kept in the CSV only as an exploratory in-sample ablation.

### 4. Grad-CAM Visual Audit

Across 20 audited R2 scans, Telea inpainting reduced Grad-CAM energy inside detected text boxes in **17 of 20 scans**. On representative sample `Ovaries #11` (`organ_classification_2/Ovaries/645.jpg`, text area 15.5%), text-box Grad-CAM energy dropped from **41.0%** to **26.5%** while predicted confidence for `Ovaries` rose from **0.76** to **0.79**.

## Repository Structure

```text
sonodebias-mil/
├── configs/
│   ├── training.yaml               # Anomaly baseline & ABMIL hyperparameters
│   └── train_abmil_tta.yaml        # TTA (AdaBN, TENT, TTAug) configuration
├── src/
│   ├── datasets/patient_mil_dataset.py
│   ├── models/baseline.py          # Single-image ResNet-18 (weights=None)
│   ├── models/abmil.py             # GatedAttentionMIL (pretrained ResNet-18)
│   ├── train_organ.py              # 10-class organ CNN (EXP-01, EXP-03, EXP-04)
│   ├── train_model.py              # Anomaly baseline & 5-fold ABMIL (EXP-05)
│   ├── adaptation/tta_runner.py    # AdaBN, TENT, and TTAug runner (EXP-06)
│   └── evaluation/exp02_text_shortcut_audit.py
└── reports/
    ├── ablation_results.csv        # All 25 logged experimental runs
    ├── figures/                    # EDA, confusion matrices, Grad-CAM audits
    ├── model_outputs/              # Saved checkpoints and metrics
    └── tta_outputs/                # Per-class JSON evaluation reports
```

## Team

- **Ufuk Çöz (`@ufukcoz`)** — MD5 deduplication, leakage-free splits, CRAFT + Telea inpainting, EDA figures, EXP-02 text-only shortcut audit
- **Mevlüt Yiğit Uğur (`@YigitUgur15`)** — Organ and anomaly baselines (`train_organ.py`, `train_model.py`), `PatientBagDataset`, Gated Attention MIL (EXP-01, EXP-03, EXP-04, EXP-05)
- **Hossein Firoozabadibaharloo (`@JosephBaharloo`)** — Test-Time Adaptation (AdaBN, TENT, TTAug), cross-radiologist evaluation, confusion matrices, Grad-CAM audit (EXP-06)

## References

- **Dataset:** Karim, S. Z. (2025). *Abdominal Ultrasound Image Dataset for Organ Classification and Disease Detection*. Scholars Junction, Mississippi State University. DOI: `10.54718/LZXF6315` (CC BY 4.0)
- **SPIE (2025) — Random-Split Reference (`87.81%`):** Karim, S. Z., Biswas, S., & Ball, J. E. (2025). *Learnable 2D Gaussian filters for computationally efficient abdominal organ classification*. Proceedings of SPIE. DOI: `10.1117/12.3053222`
- **Scientific Data (2026) — Cross-Radiologist Reference (`62.31%`):** Karim, S. Z., & Ball, J. E. (2026). *Abdominal Ultrasound Image Dataset for Organ Classification and Disease Detection*. Scientific Data. DOI: `10.1038/s41597-026-08897-3`
- **Core Methods:** He et al. (2016) ResNet-18; Baek et al. (2019) CRAFT; Telea (2004) Fast Marching Inpainting; Ilse et al. (2018) ABMIL; Li et al. (2017) AdaBN; Wang et al. (2021) TENT; Selvaraju et al. (2017) Grad-CAM.
