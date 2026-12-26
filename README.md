# SonoDebias-MIL

**Debiased Cross-Radiologist Abdominal Ultrasound Generalization via Text-Shortcut Removal, Patient-Level Gated Attention MIL, and Test-Time Adaptation**

SonoDebias-MIL investigates and mitigates two major causes of cross-radiologist performance collapse in abdominal ultrasound classification (where random-split accuracy of **87.81%** drops to **62.31%** under cross-radiologist evaluation): **(1) embedded text-overlay shortcut bias & duplicate image leakage**, and **(2) cross-radiologist domain shift**.

Built on the [Scholars Junction Abdominal Ultrasound Dataset](https://scholarsjunction.msstate.edu/research-data/5/) (DOI: `10.54718/LZXF6315`, CC BY 4.0, Karim, 2025).

## Key Highlights

- **Zero-Leakage MD5 Audit:** Scanned **13,088** raw files, identified **6,151** unique MD5 hashes (**6,937** duplicates), and removed **11** cross-radiologist MD5 overlaps to enforce strict `overlap = 0` splits (`R1 → R2`).
- **Text-Shortcut Proof (`EXP-02`):** A frozen ResNet-18 trained solely on extracted text overlays (`text_only_control`) achieves **68.49%** 5-fold CV accuracy within Radiologist 1 (vs. 10.0% chance), collapsing to **33.94%** on Radiologist 2 — proving strong shortcut reliance.
- **Debiasing + TTA Beats Raw & Benchmark (`EXP-06`):** Combining CRAFT + OpenCV Telea inpainting with **AdaBN + TTAug** reaches **68.28%** cross-radiologist organ accuracy (`R1 → R2`), surpassing both the unadapted inpainted model (**65.76%**), the shortcut-reliant raw model (**68.08%**), and the **62.31%** reference benchmark.
- **Patient-Level Gated Attention MIL (`EXP-05` / `EXP-06`):** Patient-disjoint 5-fold CV achieves **71.18% ± 5.66%** accuracy (**0.7012** AUROC); on the best checkpoint, **TENT + TTAug** lifts performance to **0.7902 AUROC / 0.8453 PR-AUC** (**77.65%** accuracy with `none` / `ttaug`).
- **Grad-CAM Shortcut Audit:** Across 20 held-out samples (2 per organ class), Telea inpainting reduced Grad-CAM attention energy inside text bounding boxes on **17 / 20** images (e.g., Ovaries: **41.04% → 26.48%** and **30.24% → 23.21%**).

## Dataset & Clean Splits

| Split File (`data/processed/`) | Task | Clean Samples | Protocol | MD5 Overlap |
| :--- | :--- | :---: | :--- | :---: |
| `organ_cross_rad.csv` | 10-class Organ Classification | 3,380 (`R1=2,390`, `R2=990`) | `R1 → R2` | 0 |
| `anomaly_cross_rad.csv` | Binary Normal vs. Abnormal | 3,400 (`R1=2,499`, `R2=901`) | `R1 → R2` | 0 |
| `patient_wise_mil.csv` | Patient-Level MIL Bag Classification | 170 patients (2,326 images) | 5-Fold Patient-Disjoint CV | 0 |

All **6,151** unique images were indexed with CRAFT text bounding boxes (`data/processed/craft_by_md5.json`) to generate three controlled data views: `inpainted_telea`, `masked_black`, and `text_only_control`.

## Experimental Results

Full 25-row ablation table: [`reports/ablation_results.csv`](reports/ablation_results.csv) | Grad-CAM audit: [`reports/gradcam_shortcut_audit.csv`](reports/gradcam_shortcut_audit.csv)

| Exp | Task | Data View | Model / TTA | Protocol (`n`) | Acc (%) | Macro-F1 (%) | AUROC | PR-AUC |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **EXP-02** | Organ (10-cls) | `text_only_control` | Frozen ResNet-18 + LogReg | `R1_5fold_CV` (2,390) | 68.49 | 67.44 | — | — |
| **EXP-02** | Organ (10-cls) | `text_only_control` | Frozen ResNet-18 + LogReg | `R1 → R2` (990) | 33.94 | 26.15 | — | — |
| **EXP-01** | Organ (10-cls) | `raw` | ResNet-18 (`none`) | `R1 → R2` (990) | 68.08 | 55.39 | 0.9461 | 0.6483 |
| **EXP-03** | Organ (10-cls) | `masked_black` | ResNet-18 (`none`) | `R1 → R2` (990) | 64.65 | 48.87 | 0.9287 | 0.6151 |
| **EXP-04** | Organ (10-cls) | `inpainted_telea` | ResNet-18 (`none`) | `R1 → R2` (990) | 65.76 | 50.82 | 0.9073 | 0.5981 |
| **EXP-06** | Organ (10-cls) | `inpainted_telea` | ResNet-18 + **AdaBN + TTAug** | `R1 → R2` (990) | **68.28** | **52.08** | 0.9068 | **0.6118** |
| **EXP-04** | Anomaly (Bin) | `inpainted_telea` | ResNet-18 (`none`) | `R1 → R2` (901) | 60.49 | 56.81 | 0.5994 | 0.3552 |
| **EXP-06** | Anomaly (Bin) | `inpainted_telea` | ResNet-18 + **TTAug** | `R1 → R2` (901) | **61.82** | **57.96** | 0.6003 | 0.3565 |
| **EXP-06** | Anomaly (Bin) | `inpainted_telea` | ResNet-18 + **AdaBN + TTAug** | `R1 → R2` (901) | 60.16 | 57.38 | **0.6027** | **0.3568** |
| **EXP-05** | Patient MIL | `inpainted_telea` | Gated Attention MIL (`none`) | `5-Fold CV` (170) | 71.18 ± 5.66 | 67.92 | 0.7012 | — |
| **EXP-06** | Patient MIL | `inpainted_telea` | ABMIL Best Ckpt (`none` / `ttaug`) | `Patient_Wise_R2` (170) | **77.65** | **74.70** | 0.7653 | 0.8089 |
| **EXP-06** | Patient MIL | `inpainted_telea` | ABMIL Best Ckpt + **TENT + TTAug** | `Patient_Wise_R2` (170) | 75.29 | 72.29 | **0.7902** | **0.8453** |

## Repository Structure

```text
sonodebias-mil/
├── configs/
│   ├── splits_cross_radiologist.yaml
│   ├── train_abmil_tta.yaml
│   └── training.yaml
├── data/
│   ├── raw/                                # Download from Scholars Junction (gitignored)
│   └── processed/
│       ├── craft_by_md5.json               # Precomputed CRAFT text boxes (6,151 unique MD5s)
│       ├── metadata_master.csv
│       ├── organ_cross_rad.csv
│       ├── anomaly_cross_rad.csv
│       ├── patient_wise_mil.csv
│       ├── inpainted_telea/                # Generated locally via inpaint_all_by_md5.py
│       ├── masked_black/                   # Generated locally via inpaint_all_by_md5.py
│       └── text_only_control/              # Generated locally via inpaint_all_by_md5.py
├── src/
│   ├── preprocessing/                      # MD5 dedup, splits, CRAFT indexing, Telea inpainting, EDA
│   ├── datasets/patient_mil_dataset.py     # Patient-level bag dataset
│   ├── models/                             # baseline.py, abmil.py
│   ├── adaptation/tta_runner.py            # AdaBN, TENT, TTAug runner
│   ├── evaluation/                         # exp02_text_shortcut_audit.py, cross_rad_eval.py, gradcam_audit.py
│   ├── train_organ.py
│   ├── train_model.py
│   └── export_attention.py
├── reports/
│   ├── ablation_results.csv                # Consolidated EXP-01 to EXP-06 metrics (25 completed runs)
│   ├── exp02_text_shortcut_results.csv
│   ├── gradcam_shortcut_audit.csv          # Quantitative text-region Grad-CAM energy shift
│   ├── model_outputs/                      # 5 pretrained .pt checkpoints + training/attention CSVs
│   ├── tta_outputs/                        # 21 per-experiment TTA JSON reports
│   └── figures/                            # 4 EDA plots, 22 confusion matrices, 20 Grad-CAM overlays
├── README_MODELING.md
└── requirements.txt
```

## Quickstart

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Prepare processed images:** Place the Scholars Junction dataset under `data/raw/`. Precomputed CRAFT coordinates are already included in `data/processed/craft_by_md5.json`, so you can regenerate `inpainted_telea`, `masked_black`, and `text_only_control` directly without re-running CRAFT:
   ```bash
   python src/preprocessing/inpaint_all_by_md5.py
   ```
3. **Train & Evaluate:** See [`README_MODELING.md`](README_MODELING.md) for model training (`src/train_organ.py`, `src/train_model.py`), or run TTA and Grad-CAM audits directly with the saved checkpoints in `reports/model_outputs/`:
   ```bash
   python src/adaptation/tta_runner.py
   python src/evaluation/gradcam_audit.py
   ```

## Team

- **Ufuk (`ufukcoz`)** — MD5 deduplication & leakage-free splits, CRAFT + Telea inpainting pipeline, EDA figures, `EXP-02` text-shortcut audit
- **Mevlüt Yiğit Uğur (`YigitUgur15`)** — Organ & anomaly baselines, `PatientBagDataset`, Gated Attention MIL (`EXP-01`, `EXP-03`–`EXP-05`), pipeline integration
- **Hossein (`JosephBaharloo`)** — Test-Time Adaptation (`AdaBN`, `TENT`, `TTAug`), cross-radiologist evaluation, confusion matrices, Grad-CAM shortcut audit (`EXP-06`)

## References

### Dataset & Related Benchmark Studies
- **Dataset:** Karim, S. Z. (2025). *Abdominal Ultrasound Dataset* (MH Samorita Medical College and Hospital, Bangladesh). Scholars Junction, Mississippi State University. [https://scholarsjunction.msstate.edu/research-data/5/](https://scholarsjunction.msstate.edu/research-data/5/) | DOI: [10.54718/LZXF6315](https://doi.org/10.54718/LZXF6315) (CC BY 4.0)
- **SPIE (2025):** Ultrasound image preprocessing with 2D Gaussian filtering. *Proceedings of SPIE*. DOI: [10.1117/12.3053222](https://doi.org/10.1117/12.3053222)
- **SPIE (2026):** *StarGAN-V2 ultrasound image dataset augmentation using GAN*. *Proceedings of SPIE*, Vol. 14028. DOI: [10.1117/12.3094611](https://doi.org/10.1117/12.3094611)

### Methods & Architectures
- **ResNet-18:** He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR 2016.
- **CRAFT:** Baek, Y., Lee, B., Han, D., Yun, S., & Lee, H. (2019). *Character Region Awareness for Text Detection*. CVPR 2019.
- **Telea Inpainting:** Telea, A. (2004). *An Image Inpainting Technique Based on the Fast Marching Method*. Journal of Graphics Tools, 9(1), 23–34.
- **Gated Attention MIL (ABMIL):** Ilse, M., Tomczak, J., & Welling, M. (2018). *Attention-based Deep Multiple Instance Learning*. ICML 2018.
- **AdaBN:** Li, Y., Wang, N., Shi, J., Liu, J., & Hou, X. (2017). *Revisiting Batch Normalization for Practical Domain Adaptation*. ICLR 2017 Workshop.
- **TENT:** Wang, D., Shelhamer, E., Liu, S., Olshausen, B., & Darrell, T. (2021). *Tent: Fully Test-Time Adaptation by Entropy Minimization*. ICLR 2021.
- **Grad-CAM:** Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV 2017.
