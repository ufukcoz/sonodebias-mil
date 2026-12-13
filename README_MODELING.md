# Modeling and Training Pipeline

## Outputs

- `reports/model_outputs/baseline_resnet18.pt`
- `reports/model_outputs/ABMIL_weights.pt`
- `reports/model_outputs/baseline_metrics.csv`
- `reports/model_outputs/abmil_cross_validation_metrics.csv`

## Run

From the project root:

```powershell
& .\.venv\Scripts\python.exe src\train_model.py --config configs\training.yaml
```

Run only baseline or MIL if needed:

```powershell
& .\.venv\Scripts\python.exe src\train_model.py --skip-mil
& .\.venv\Scripts\python.exe src\train_model.py --skip-baseline
```

## Protocol

- Baseline: R1 anomaly images are used for training and R2 anomaly images for testing. It reports Accuracy, Macro-F1, and AUROC.
- MIL: 170 patients are split into five patient-disjoint stratified folds. Every patient is represented by an image bag from `data/processed/inpainted_telea`.
- Patient label priority: `matched_r2_anomaly_label`; for unmatched patients, `remark_tag` is used as weak supervision.
- Training uses positive-class weighting, speckle noise, gamma/contrast changes, rotation, and horizontal flipping.

The 62.31% value must be measured rather than hard-coded. It is a target/checkpoint, not a label or guaranteed result.
