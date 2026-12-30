# Interpreting Breast Histopathology Image Classification with Grad-CAM

A reproducible, leakage-safe Explainable AI (XAI) pipeline for binary breast histopathology image classification (**Benign vs. Malignant**) on the **BreakHis 40x** dataset using **ResNet18** transfer learning and **Gradient-weighted Class Activation Mapping (Grad-CAM)**.

> **Clinical Disclaimer:** All visual interpretations in this project are exploratory visual observations of H&E staining appearance and Grad-CAM activation geometry. They are **not** medical diagnoses and require validation by a qualified pathologist.

---

## 1. Repository / Submission Structure

```text
.
├── gradcam_histopathology.ipynb          # Complete executed notebook (Tasks 1–7)
├── GradCAM_Histopathology_Report.pdf     # 4–5 page report (methods, results, critical XAI analysis)
├── GradCAM_Histopathology_Report.md      # Markdown source of the report
├── best_model_resnet18.pth               # Saved best ResNet18 checkpoint (selected at Epoch 4)
├── README.md                             # Dependencies, setup, dataset structure, reproducibility
└── explanations/                         # Required 6 Grad-CAM cases + supporting diagnostic plots
    ├── case_01_correct_benign_14-29315_SOB_B_PT-14-29315EF-40-010.png
    ├── case_02_correct_benign_14-21998_SOB_B_F-14-21998EF-40-023.png
    ├── case_03_correct_malignant_14-16875_SOB_M_DC-14-16875-40-005.png
    ├── case_04_correct_malignant_14-9461_SOB_M_DC-14-9461-40-005.png
    ├── case_05_incorrect_FN_14-3909_SOB_M_DC-14-3909-40-006.png
    ├── case_06_incorrect_FP_14-21998_SOB_B_PT-14-21998AB-40-040.png
    ├── fig01_dataset_split_distribution.png
    ├── fig02_training_samples.png
    ├── fig03_learning_curves.png
    ├── fig04_test_confusion_and_roc.png
    ├── reliability_expA_masking_faithfulness.png
    ├── reliability_expB_consistency_and_layers.png
    ├── six_cases_diagnostics.csv
    └── metrics_summary.json
```

---

## 2. Dataset Structure (BreakHis 40x)

The notebook uses the **40x magnification** subset of **BreakHis** (**1,995 images**: `625 Benign`, `1,370 Malignant` across 8 histological subtypes, 81 slide IDs, and **70 unique root patient cases**).

### Filename Convention & Strict Patient-Level Splitting
BreakHis filenames follow the UFPR specification:
```text
SOB_<CLASS>_<SUBTYPE>-<YEAR>-<SLIDE_ID>-<MAG>-<SEQ>.(png|jpg)
Example: SOB_B_A-14-22549AB-40-001.jpg
```
- **Leakage-Safety Audit:** Nine root numeric patient case IDs span multiple letter-suffixed slides (e.g., `14-22549` → `14-22549AB`, `14-22549CD`, `14-22549G`; `14-13412` spans both `DC` and `LC`). Rather than splitting naively by image or slide suffix, all splits group by the **root numeric patient ID (`<YEAR>-<NUMERIC_ID>`)**, ensuring **zero overlap** at the patient, slide, and image levels:
  - **Train:** 48 patients (11 Benign / 37 Malignant) — 1,294 images (64.9%)
  - **Validation:** 11 patients (2 Benign / 9 Malignant) — 304 images (15.2%)
  - **Test (Untouched):** 11 patients (3 Benign / 8 Malignant) — 397 images (19.9%)

### Expected Directory Layout
When run fresh, Cell 3 automatically downloads the official-structure BreakHis archive (`~214 MB` from `https://huggingface.co/datasets/hirundo-io/BreaKHis-original/resolve/main/breakhis.zip`) and extracts only `*/40X/*` into `./data/extracted_40x/`:
```text
data/extracted_40x/breakhis/histology_slides/breast/
├── benign/SOB/<subtype>/<slide_folder>/40X/*.jpg
└── malignant/SOB/<subtype>/<slide_folder>/40X/*.jpg
```
If you already have the official UFPR `BreaKHis_v1` folder (`.png` images), point the environment variable `BREAKHIS_DATA_DIR=/path/to/BreaKHis_v1` before running the notebook; both `.png` and `.jpg` formats are supported automatically.

---

## 3. Dependencies

Tested with **Python 3.12**:
- `torch >= 2.0`
- `torchvision >= 0.15`
- `scikit-learn >= 1.3`
- `numpy >= 1.24`
- `pandas >= 2.0`
- `matplotlib >= 3.7`
- `seaborn >= 0.12`
- `pillow >= 10.0`
- `jupyter` / `nbformat` / `nbconvert`

Install all dependencies locally:
```bash
pip install torch torchvision scikit-learn seaborn matplotlib pandas numpy pillow jupyter
```

---

## 4. Execution Steps

### Option A — Google Colab (Recommended, ~1 minute on T4 GPU)
1. Upload `gradcam_histopathology.ipynb` to Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (CPU also works cleanly in ~11 minutes).
3. Click **Runtime → Run all**. The notebook automatically checks dependencies, downloads BreakHis 40x, verifies zero patient leakage, trains ResNet18 with validation early stopping, saves `best_model_resnet18.pth`, evaluates once on the untouched test set, generates all 6 Grad-CAM triptychs into `explanations/`, and runs both reliability experiments.

### Option B — Local Jupyter / CLI Execution
```bash
# Interactive
jupyter notebook gradcam_histopathology.ipynb

# Non-interactive end-to-end execution
jupyter nbconvert --to notebook --execute --inplace gradcam_histopathology.ipynb
```

---

## 5. Reproducibility & Key Verified Results

- **Random Seed:** `SEED = 42` fixed across `random`, `numpy`, `torch`, `torch.cuda`, `DataLoader` workers (`worker_init_fn` + `torch.Generator`), and deterministic cuDNN flags.
- **Model:** Pretrained `ResNet18` (`ResNet18_Weights.IMAGENET1K_V1`), `conv1/bn1/layer1/layer2` frozen, `layer3/layer4/fc` fine-tuned (`Dropout(0.3) -> Linear(512, 2)`), `AdamW` (`lr=2e-4`, `weight_decay=1e-4`), `CosineAnnealingLR`, training-only inverse-frequency weighted `CrossEntropyLoss`, early stopping (`patience=5`) on Validation Macro-F1.
- **Selected Checkpoint:** **Epoch 4** (Val Macro-F1 = `0.9356`, Val Loss = `0.1479`, Val Accuracy = `95.07%`).
- **Untouched Test-Set Performance (`n = 397`, 11 unseen patients):**
  - Accuracy: `71.79%` | ROC-AUC: `0.8464` | Macro-F1: `0.7115`
  - Malignant Precision: `0.6324` | Malignant Recall (Sensitivity): `0.9348` | Malignant F1: `0.7544`
  - Benign Precision: `0.9040` | Benign Recall (Specificity): `0.5305` | Benign F1: `0.6686`
  - Confusion Matrix: `TN = 113, FP = 100, FN = 12, TP = 172`
- **Grad-CAM Reliability Checks (`n = 397`):**
  - **Experiment A (Top-20% Occlusion):** Mean $\Delta P = +0.1200$ (15.37% flip rate) vs. Random-20% $\Delta P = +0.0362$ (7.56% flips) and Bottom-20% $\Delta P = -0.0372$ (0.76% flips).
  - **Experiment B (Equivariance & Layer Sensitivity):** H-Flip Pearson $r = 0.5912$ (89.92% pred agreement), 90° Rotation $r = 0.4409$ (92.44% pred agreement), `layer3[-1]` vs. `layer4[-1]` $r = 0.2620$.
