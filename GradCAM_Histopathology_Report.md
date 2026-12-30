# Interpreting Breast Histopathology Image Classification with Grad-CAM

**Course:** Explainable AI — Grad-CAM Histopathology Assignment (10 Marks)  
**Dataset:** BreakHis (40x Magnification, Binary Classification: Benign vs. Malignant)  
**Model:** Transfer-Learned ResNet18 (`layer3`, `layer4`, `fc` fine-tuned; `SEED = 42`)  
**Scope Notice:** *All image analyses below are visual observations of H&E tissue appearance and Grad-CAM activation geometry, not medical diagnoses. Clinical interpretation requires validation by a qualified pathologist.*

---

## 1. Objective & Leakage-Safe Methodology

Deep convolutional neural networks (CNNs) can achieve high apparent accuracy on histopathology benchmarks while silently memorizing slide-level stain profiles, scanner borders, or patient-specific tissue textures. This project implements a strictly leakage-safe breast histopathology classification pipeline on the **BreakHis 40x** dataset (`1,995` H&E-stained images: `625 Benign` [31.33%], `1,370 Malignant` [68.67%]) and critically evaluates its visual reasoning using **Gradient-weighted Class Activation Mapping (Grad-CAM)** alongside two quantitative reliability experiments.

### 1.1 Strict Patient-Level Splitting & Leakage Audit
BreakHis filenames encode biopsy procedure, binary class, histological subtype, collection year, slide token, magnification, and sequence number (`SOB_<CLASS>_<SUBTYPE>-<YEAR>-<SLIDE_ID>-<MAG>-<SEQ>`). Inspecting all `1,995` 40x images revealed **81 unique slide IDs** across 82 subtype-slide folders, but **9 numeric biopsy case IDs span multiple letter-suffixed slides from the same patient** (for example, `14-22549` spans `14-22549AB`, `14-22549CD`, and `14-22549G`; `14-21998` spans both Fibroadenoma and Phyllodes Tumor slides; `14-13412` spans Ductal and Lobular Carcinoma).

To eliminate even subtle cross-slide patient leakage, we grouped images by the **root numeric patient identifier (`<YEAR>-<NUMERIC_ID>`, 70 unique patients: 16 Benign, 54 Malignant)** and performed a stratified **70% / 15% / 15% patient-level split** prior to computing any class weights, augmentations, or model parameters:

| Split | Patients (Ben / Mal) | Slides | Images (Ben / Mal) | Image Share | Malignant Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 48 (11 / 37) | 55 | 1,294 (331 / 963) | 64.9% | 74.4% |
| **Validation** | 11 (2 / 9) | 12 | 304 (81 / 223) | 15.2% | 73.4% |
| **Test (Untouched)** | 11 (3 / 8) | 14 | 397 (213 / 184) | 19.9% | 46.3% |
| **Total** | **70 (16 / 54)** | **81** | **1,995 (625 / 1,370)** | **100.0%** | **68.7%** |

A formal 6-point leakage audit verified **0 overlap** across Train, Validation, and Test at the root patient-ID, slide-ID, and filename levels, with augmentation restricted exclusively to the training `DataLoader`.

### 1.2 Preprocessing & Why Aggressive Augmentation Distorts Morphology
All images are resized to $224 \times 224$ RGB and standardized with ImageNet channel statistics. Validation and test sets undergo deterministic resizing and normalization only. Because pathology glass slides have no canonical orientation, the training set applies **gentle, morphology-preserving augmentations**: horizontal/vertical flips ($p=0.5$), small rotations ($\pm 15^\circ$), mild random resized crops (`scale=(0.85, 1.0)`, `ratio=(0.95, 1.05)`), and slight color jitter (`brightness=0.10`, `contrast=0.10`, `saturation=0.10`, `hue=0.02`).

Aggressive augmentation was deliberately avoided because it can corrupt diagnostic morphology: (1) strong hue/saturation shifts destroy H&E stain semantics separating dark-purple hematoxylin-stained nuclei from pink eosin-stained stroma; (2) severe elastic warping or shearing alters nuclear pleomorphism, circularity, and tubular regularity, potentially making benign glands look distorted; and (3) aggressive cropping risks isolating unstained lumen or homogeneous stroma without diagnostic cellular nests, effectively introducing label noise.

---

## 2. Model Development & Validation Selection

We used transfer learning with **ResNet18** (`ResNet18_Weights.IMAGENET1K_V1`), replacing the final fully connected head with `Dropout(0.3) -> Linear(512, 2)`. Early stages (`conv1`, `bn1`, `layer1`, `layer2`) were frozen (keeping their BatchNorm layers in `eval()` mode) to preserve generic edge/blob filters and curb overfitting across 48 training patients, while `layer3`, `layer4`, and `fc` (`10,494,466` of `11,177,538` total parameters) were fine-tuned so deep representations—including the Grad-CAM target layer `layer4[-1]`—adapt to breast histopathology.

To address the `74.4% / 25.6%` training-set class imbalance without touching validation or test data, we applied inverse-frequency class weights (`Benign = 1.9547`, `Malignant = 0.6719`) inside `CrossEntropyLoss`, optimized with `AdamW` (`lr = 2e-4`, `weight_decay = 1e-4`), `CosineAnnealingLR` (`T_max = 15`, `eta_min = 1e-6`), batch size `32`, and early stopping (`patience = 5`) monitoring **Validation Macro-F1**.

- **Selected Checkpoint:** **Epoch 4** achieved the peak **Validation Macro-F1 = 0.9356**, lowest **Validation Loss = 0.1479**, **Validation Accuracy = 95.07%**, and **Validation ROC-AUC = 0.9837**. After Epoch 4, training loss continued falling toward `0.018` while validation loss rose and fluctuated (`0.165–0.497`), triggering early stopping cleanly at Epoch 9. The Epoch 4 weights were saved to `best_model_resnet18.pth`.

---

## 3. One-Time Final Evaluation on the Untouched Test Set

Reloading `best_model_resnet18.pth` from disk and evaluating **once** on the `n = 397` untouched test images (11 unseen patients) yielded:

| Metric | Value | Confusion Matrix Breakdown | Count |
| :--- | :---: | :--- | :---: |
| **Accuracy** | **71.79%** | True Negatives (Benign → Benign) | **113** (53.1% of Benign) |
| **Test Majority Baseline (Benign)** | 53.65% | False Positives (Benign → Malignant) | **100** (46.9% of Benign) |
| **Malignant Precision / Recall (Sensitivity)** | **0.6324 / 0.9348** | False Negatives (Malignant → Benign) | **12** (6.5% of Malignant) |
| **Malignant F1-Score** | **0.7544** | True Positives (Malignant → Malignant) | **172** (93.5% of Malignant) |
| **Benign Precision / Recall (Specificity)** | **0.9040 / 0.5305** | **Macro-F1 / ROC-AUC** | **0.7115 / 0.8464** |

### Why Accuracy Alone Is Misleading & Key Error Pattern
Across BreakHis 40x, 68.7% of images are malignant; in the patient-disjoint test split, multi-slide benign cases (`14-21998` with 126 images and `14-16184` with 74 images) shifted test image composition to 53.7% benign. A single accuracy figure conceals both class imbalance and asymmetric clinical error costs (missed malignancies vs. unnecessary follow-up biopsies). Here, the model achieves high **sensitivity (`93.48%`, 172/184 malignant images detected)** and strong ranking (**ROC-AUC = `0.8464`**), but moderate **specificity (`53.05%`)**.

Patient-level error analysis explains the gap between validation (`95.1%`) and test (`71.8%`):
- **6 of 11 unseen test patients achieved 100.0% accuracy** (`14-10926`, `14-16196`, `14-16875`, `14-29315`, `14-9461`, `15-190`), and two more exceeded `93%` (`14-15704` at 93.3%, `14-20629` at 94.4%).
- **92 of the 100 False Positives** clustered in just two high-cellularity benign test cases: **`14-16184` (Tubular Adenoma: 58/74 errors, 21.6% accuracy)** and **`14-21998` (Phyllodes Tumor slide `14-21998AB`: 34/58 errors, 41.4% accuracy)**—notably, the *same* patient's Fibroadenoma slides (`14-21998CD/EF`) achieved `88.2%` accuracy (`60/68`).
- **8 of the 12 False Negatives** originated from one malignant patient (**`14-3909`, Ductal Carcinoma: 8/26 errors**), whose slides contain prominent pale/blank adipose margins.
- **Overconfidence under patient shift:** Mean confidence $P(\hat{y})$ was **`0.8860` on incorrect predictions** vs. `0.9445` on correct predictions. Had we split naively at the image level, slides from `14-16184` and `14-21998` would have leaked into training, hiding this genuine inter-patient generalization challenge.

---

## 4. Grad-CAM Methodology & Case-Based Explanation Analysis

### 4.1 Implementation & Theoretical Caveat
Grad-CAM hooks the final convolutional block **`model.layer4[-1]`** ($512$ channels at $7 \times 7$ spatial resolution). Earlier blocks capture low-level edges/stain textures, while the fully connected layer loses spatial structure; `layer4[-1]` provides the best balance between semantic tissue concepts and spatial localization. Channel weights are computed by global-average-pooling gradients of the predicted class logit $y^c$ with respect to activations $A^k$, $\alpha_k^c = \frac{1}{Z}\sum_{i,j}\frac{\partial y^c}{\partial A_{ij}^k}$, followed by $L_{\text{Grad-CAM}}^c = \text{ReLU}(\sum_k \alpha_k^c A^k)$, min-max normalization to $[0,1]$, and bilinear upsampling to $224 \times 224$. High-activation (red/yellow) zones reflect the strongest positive local sensitivity for the predicted class; low-activation (blue) zones indicate negligible or opposing contribution. **Crucially, Grad-CAM reflects local gradient-weighted spatial correlation and does NOT prove that a highlighted region caused the prediction.**

### 4.2 Visual Analysis of the Six Required Test Cases

Each saved figure in `explanations/` displays Original, Grad-CAM Heatmap, and Overlay alongside objective spatial diagnostics measuring what percentage of the top-20% Grad-CAM region overlaps stained tissue, bright unstained blank pixels, and the outer 10% border ring:

| Case & Filename (Patient, Subtype) | True → Pred (`P(Pred)`) | Top-20% Tissue / Blank / Border | Visual Observation, Shortcut Audit & Confidence Effect |
| :--- | :--- | :---: | :--- |
| **Case 1 — Correct Benign** `SOB_B_PT-14-29315EF-40-010.jpg` (`14-29315`, Phyllodes Tumor) | Benign → Benign (`1.000`) | 89.9% / 10.1% / 27.6% | **Focus:** Well-circumscribed oval glandular ducts at lower-right and regular ducts at upper-center; ignores the large white cleft. **Plausible:** Yes; no artifact shortcut. **Confidence:** **Increases** (also highly flip-consistent, $r=0.878$). |
| **Case 2 — Correct Benign** `SOB_B_F-14-21998EF-40-023.jpg` (`14-21998`, Fibroadenoma) | Benign → Benign (`1.000`) | 98.7% / 1.3% / 29.9% | **Focus:** Sharp vertical band directly along the smooth epithelial-lined tissue cleft on the left; ignores the large pale central lumen. **Plausible:** Yes; no blank/stain shortcut (border share reflects tissue reaching left frame). **Confidence:** **Increases.** |
| **Case 3 — Correct Malignant** `SOB_M_DC-14-16875-40-005.jpg` (`14-16875`, Ductal Carcinoma) | Mal → Mal (`1.000`) | 92.7% / 7.3% / 11.9% | **Focus:** Interior vertical band on dense, disorganized pink-purple cellular nests at right-center. **Plausible:** Partially—visually similar malignant sheets cover the left half too (blue), showing selective sufficient-patch focus rather than full segmentation. No shortcuts. **Confidence:** **Moderately increases.** |
| **Case 4 — Correct Malignant** `SOB_M_DC-14-9461-40-005.jpg` (`14-9461`, Ductal Carcinoma) | Mal → Mal (`1.000`) | 99.9% / 0.1% / 4.0% | **Focus:** Two interior peaks in the lower half directly over packed, irregular cellular sheets; upper cellular sheet receives low activation. **Plausible:** High for highlighted patches; zero blank/border shortcut. **Confidence:** **Increases.** |
| **Case 5 — Incorrect (FN)** `SOB_M_DC-14-3909-40-006.jpg` (`14-3909`, Ductal Carcinoma) | **Mal → Benign** (`0.911`) | **56.2% / 43.8% / 39.1%** | **Focus:** Peak activation pinned to **bright white adipose/blank glass along the lower-right border** while ignoring dense purple tumor nests at upper-left! **Plausible:** **No — clear blank-space/border shortcut.** Masking top-20% drops wrong Benign confidence by $\Delta P = +0.3273$. **Confidence:** **Sharply reduces.** |
| **Case 6 — Incorrect (FP)** `SOB_B_PT-14-21998AB-40-040.jpg` (`14-21998`, Phyllodes Tumor) | **Benign → Mal** (`1.000`) | 99.5% / 0.5% / 12.1% | **Focus:** Two interior hotspots squarely on densely cellular swirling stroma (lower-left & upper-right), ignoring the smooth benign epithelial cleft at lower-right. **Plausible:** **Morphological mimicry** (hypercellular benign stroma resembles carcinoma at 40x), **no artifact shortcut**, but severely overconfident (`1.000`). **Confidence:** **Reduces.** |

---

## 5. Grad-CAM Reliability Experiments

We conducted **two complementary reliability checks** across all `n = 397` untouched test images:

### 5.1 Experiment A — Top-20% Occlusion / Masking Faithfulness
Replacing equal-area 20% regions with per-image channel means produced a clean monotonic faithfulness ordering:
- **Top-20% Most Activated (Grad-CAM):** Mean probability drop **$\Delta P = +0.1200$**, Prediction Flip Rate = **15.37%** (61/397 flipped).
- **Random-20% Pixels (Control):** Mean $\Delta P = +0.0362$ (**3.3× smaller**), Flip Rate = **7.56%**.
- **Bottom-20% Least Activated:** Mean $\Delta P = -0.0372$ (slight confidence *increase* after removing weak opposing-class evidence), Flip Rate = **0.76%**.
- **Correct vs. Incorrect Sensitivity:** Incorrect predictions (`n = 112`) suffered a **3.4× larger probability drop** ($\Delta P = +0.2437$) under top-20% masking than correct predictions (`n = 285`, $\Delta P = +0.0714$). On **Case 5 (FN)** specifically, masking the top-20% blank-border hotspot dropped erroneous Benign probability by **`+0.3273`** (`0.911 → 0.583`), whereas masking the bottom-20% region (hiding actual upper-left tumor nests) *increased* wrong Benign confidence by `+0.0676`—experimentally corroborating the blank-border shortcut.

### 5.2 Experiment B — Geometric Equivariance & Layer Sensitivity
- **Horizontal Flip Equivariance (`layer4[-1]`):** Prediction agreement = **89.92%**, Mean Pearson **$r = 0.5912$**, Top-20% IoU = **0.3753**. On anatomically heterogeneous tissue (Case 1), unflipped Grad-CAM locks onto the exact same ducts ($r = 0.878$); on homogeneous carcinoma sheets (Case 3), the model stays `P = 1.000` Malignant while shifting its peak to another equally malignant sub-region ($r = 0.323$), reflecting non-uniqueness of spatial explanations in uniform textures.
- **90° Rotation Equivariance (`layer4[-1]`):** Prediction agreement = **92.44%**, but Mean Pearson dropped to **$r = 0.4409$** (IoU = **0.2905**) because training used only $\pm 15^\circ$ rotations and standard 2D CNNs lack strict 90° equivariance.
- **Target-Layer Sensitivity (`layer3[-1]` vs. `layer4[-1]`):** Spatial agreement between `layer3[-1]` ($14 \times 14$) and `layer4[-1]` ($7 \times 7$) was only **$r = 0.2620$** (IoU = **0.2012**), confirming strong dependence on target-layer depth (`layer3` yields fragmented fine-texture spots; `layer4` yields coarse semantic blobs).

---

## 6. Critical Discussion & Limitations

1. **Explanation $\neq$ Causality:** Occlusion faithfulness confirms *local predictive reliance* on highlighted pixels, not biological causality. Two different high-activation patches can independently yield `P = 1.000` (as seen in Cases 3–4 and Experiment B).
2. **Coarse Resolution & ReLU Asymmetry:** Upsampling $7 \times 7$ maps $32\times$ to $224 \times 224$ prevents single-nucleus localization, and ReLU suppresses negative spatial gradients that argued *against* the predicted class.
3. **Shortcut Learning & Domain Constraints:** BreakHis comprises only 70 unique patient cases from a single Brazilian laboratory (P&D Lab). As Case 5 demonstrates, models can still latch onto blank-space/adipose border cues when tissue fills only part of the frame; meanwhile Case 6 shows that visually "clean" tissue heatmaps cannot guarantee correctness when benign subtypes (Phyllodes Tumor, Tubular Adenoma) exhibit high cellularity at 40x.
4. **Actionable Next Steps:** Future clinical-grade iterations should incorporate multi-magnification fusion (40x + 200x/400x nuclear detail), stain normalization (e.g., Macenko), 90°-rotation augmentation, temperature-scaling calibration to curb overconfidence, external multi-center validation, and mandatory pathologist review.
