# -*- coding: utf-8 -*-
# Exported from tested gradcam_histopathology.ipynb (SEED = 42)

# %% [markdown]
# # Interpreting Breast Histopathology Image Classification with Grad-CAM
#
# **Course:** Explainable AI — Grad-CAM Histopathology Assignment (10 Marks)  
# **Dataset:** BreakHis (40x Magnification — 1,995 H&E-stained breast histopathology images across 70 unique patient cases / 81 slide IDs)  
# **Task:** Leakage-Safe Binary Classification (`0` = Benign vs. `1` = Malignant) with Transfer Learning (`ResNet18`) and Grad-CAM Visual Explanation Analysis  
# **Reproducibility Seed:** `SEED = 42`
#
# > **Clinical Scope Note:** All visual interpretations in this notebook are presented strictly as *visual observations of tissue appearance and heatmap localization*, not as medical diagnoses. Any clinical interpretation requires validation by a qualified pathologist.
#
# ---
#
# ### Mandatory Leakage-Safety Protocol
# 1. **Strict Patient-Level Split First:** Images are grouped by root numeric patient ID (`year-numeric_id`, covering multi-slide cases such as `14-22549AB/CD/G` and `14-13412` DC+LC) and partitioned **70% Train / 15% Validation / 15% Test** before any preprocessing statistics, class weights, or model updates.
# 2. **Training-Only Augmentation:** Gentle histopathology-safe augmentations are applied *exclusively* to the training split. Validation and test sets use deterministic resizing and normalization only.
# 3. **Validation-Only Model Selection:** Early stopping and checkpoint selection use the validation set only.
# 4. **One-Time Final Evaluation & Post-Selection Grad-CAM:** The untouched test set is evaluated **once** after model selection, and all six Grad-CAM case analyses and reliability checks are generated on test images using the frozen selected checkpoint.

# %% [markdown]
# ## Task 1 — Setup, Dataset Preparation & Leakage Prevention
#
# In this section we:
# 1. Configure deterministic random seeds and environment paths (works seamlessly on Google Colab or locally).
# 2. Load the BreakHis **40x magnification** subset (auto-downloading the official-structure Hugging Face mirror if not already present locally).
# 3. Parse every filename (`SOB_<CLASS>_<SUBTYPE>-<YEAR>-<SLIDE_ID>-<MAG>-<SEQ>`) to extract binary class, histological subtype, slide ID, and root numeric patient ID.
# 4. Report patient and image counts per class and subtype, perform a stratified **70% / 15% / 15% patient-level split**, and execute a **formal 6-point leakage audit**.
# 5. Define gentle training-only augmentations and explain why aggressive augmentations risk distorting histopathology morphology.

# %%
# Install dependencies automatically if running on Google Colab or a fresh environment
import importlib, subprocess, sys

for pkg in ["torch", "torchvision", "sklearn", "seaborn", "matplotlib", "pandas", "numpy", "PIL"]:
    try:
        importlib.import_module(pkg)
    except ImportError:
        pip_name = "scikit-learn" if pkg == "sklearn" else ("pillow" if pkg == "PIL" else pkg)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])

import os
import re
import json
import copy
import time
import random
import zipfile
import urllib.request
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image

import matplotlib
matplotlib.use("Agg") if "ipykernel" not in sys.modules else None
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import ResNet18_Weights

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)

# ---------------------------------------------------------------------------
# Reproducibility Configuration
# ---------------------------------------------------------------------------
SEED = 42

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    torch.set_num_threads(min(8, os.cpu_count() or 4))

# Directories (uses environment override if provided, otherwise relative to notebook)
DATA_ROOT = Path(os.environ.get("BREAKHIS_DATA_DIR", "./data/extracted_40x"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "."))
EXPLANATIONS_DIR = OUTPUT_DIR / "explanations"
EXPLANATIONS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = OUTPUT_DIR / "best_model_resnet18.pth"

CLASS_NAMES = ["Benign", "Malignant"]
SUBTYPE_MAP = {
    "A": "Adenosis",
    "F": "Fibroadenoma",
    "PT": "Phyllodes Tumor",
    "TA": "Tubular Adenoma",
    "DC": "Ductal Carcinoma",
    "LC": "Lobular Carcinoma",
    "MC": "Mucinous Carcinoma",
    "PC": "Papillary Carcinoma",
}

sns.set_theme(style="whitegrid", context="notebook")
print(f"PyTorch: {torch.__version__} | Device: {DEVICE} | Seed: {SEED}")
print(f"Data dir: {DATA_ROOT.resolve()}")
print(f"Explanations dir: {EXPLANATIONS_DIR.resolve()}")

# %%
# ---------------------------------------------------------------------------
# Load / Auto-Download BreakHis 40X Dataset
# ---------------------------------------------------------------------------
HF_BREAKHIS_URL = (
    "https://huggingface.co/datasets/hirundo-io/BreaKHis-original/resolve/main/breakhis.zip"
)

def ensure_breakhis_40x(data_root: Path):
    existing = list(data_root.rglob("*40X*/*.[pj][np]g")) + list(data_root.rglob("*40X*/*.jpeg"))
    if len(existing) >= 1900:
        print(f"Found {len(existing)} existing 40X images in {data_root}.")
        return
    data_root.mkdir(parents=True, exist_ok=True)
    zip_path = data_root.parent / "breakhis.zip"
    if not zip_path.exists():
        print(f"Downloading BreakHis archive from {HF_BREAKHIS_URL} (~214 MB)...")
        urllib.request.urlretrieve(HF_BREAKHIS_URL, zip_path)
    print("Extracting 40X magnification images...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [
            m for m in zf.namelist()
            if "/40X/" in m and m.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        for m in members:
            zf.extract(m, data_root)
    print(f"Extracted {len(members)} 40X images to {data_root}.")

ensure_breakhis_40x(DATA_ROOT)

# Parse every 40X image path and BreakHis metadata
FILENAME_RE = re.compile(
    r"^SOB_([BM])_([A-Z]+)-(\d+)-([A-Za-z0-9]+)-(\d+)-(\d+)\.(?:png|jpg|jpeg)$",
    re.IGNORECASE,
)

records = []
for img_path in sorted(DATA_ROOT.rglob("*")):
    if not img_path.is_file():
        continue
    if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        continue
    if "40X" not in img_path.parts:
        continue
    m = FILENAME_RE.match(img_path.name)
    if not m:
        raise ValueError(f"Unexpected BreakHis filename format: {img_path.name}")
    cls_code, subtype_code, year, slide_token, mag, seq = m.groups()
    base_num = re.match(r"^(\d+)", slide_token).group(1)
    records.append({
        "filepath": str(img_path),
        "filename": img_path.name,
        "label": 0 if cls_code.upper() == "B" else 1,
        "class_name": "Benign" if cls_code.upper() == "B" else "Malignant",
        "subtype_code": subtype_code.upper(),
        "subtype_name": SUBTYPE_MAP.get(subtype_code.upper(), subtype_code.upper()),
        "slide_id": f"{year}-{slide_token}",
        "patient_id": f"{year}-{base_num}",  # Strictest root patient identifier
        "magnification": f"{mag}X",
        "seq": int(seq),
    })

df = pd.DataFrame(records).sort_values("filename").reset_index(drop=True)

# Verify image dimensions on a sample
sample_sizes = Counter(Image.open(p).size for p in df["filepath"].iloc[::20])
print(f"Total 40X images loaded: {len(df)}")
print(f"Sample image resolutions (W, H): {dict(sample_sizes)}")
print()

# Class & Patient Summary
summary = (
    df.groupby("class_name")
    .agg(
        images=("filename", "count"),
        unique_slide_ids=("slide_id", "nunique"),
        unique_patient_cases=("patient_id", "nunique"),
    )
    .assign(image_share_pct=lambda x: (x["images"] / len(df) * 100).round(2))
)
print("=== BreakHis 40X Overview by Class ===")
print(summary)

# Subtype breakdown
subtype_summary = (
    df.groupby(["class_name", "subtype_name"])
    .agg(
        images=("filename", "count"),
        unique_slides=("slide_id", "nunique"),
        unique_patients=("patient_id", "nunique"),
    )
)
print("\n=== Breakdown by Histological Subtype ===")
print(subtype_summary)

# Demonstrate why root numeric patient_id is stricter than slide_id
multi_slide = (
    df.groupby("patient_id")["slide_id"]
    .nunique()
    .loc[lambda s: s > 1]
)
print(
    f"\nLeakage-safety note: {len(multi_slide)} root patient cases span multiple slide IDs "
    f"(e.g., 14-22549 -> 14-22549AB/CD/G; 14-13412 -> DC & LC). "
    f"Splitting by root patient_id ({df['patient_id'].nunique()} cases) guarantees zero cross-slide patient leakage."
)

# %%
# ---------------------------------------------------------------------------
# Strict Patient-Level Split (70% Train / 15% Validation / 15% Test)
# ---------------------------------------------------------------------------
patient_df = (
    df.groupby("patient_id", as_index=False)
    .agg(
        label=("label", "first"),
        class_name=("class_name", "first"),
        n_images=("filename", "count"),
        n_slides=("slide_id", "nunique"),
    )
)

# Verify each patient maps to exactly one binary label
assert (df.groupby("patient_id")["label"].nunique() == 1).all(), "Patient has conflicting labels!"

# Step 1: Separate untouched 15% Test patients (stratified by binary class)
dev_patients, test_patients = train_test_split(
    patient_df,
    test_size=0.15,
    stratify=patient_df["label"],
    random_state=SEED,
)

# Step 2: Split remaining 85% Dev patients into ~70% Train and ~15% Val (15/85 = 0.1765)
train_patients, val_patients = train_test_split(
    dev_patients,
    test_size=15 / 85,
    stratify=dev_patients["label"],
    random_state=SEED,
)

train_pids = set(train_patients["patient_id"])
val_pids = set(val_patients["patient_id"])
test_pids = set(test_patients["patient_id"])

def assign_split(pid):
    if pid in train_pids:
        return "train"
    if pid in val_pids:
        return "val"
    return "test"

df["split"] = df["patient_id"].map(assign_split)

train_df = df[df["split"] == "train"].reset_index(drop=True)
val_df = df[df["split"] == "val"].reset_index(drop=True)
test_df = df[df["split"] == "test"].reset_index(drop=True)

# ---------------------------------------------------------------------------
# Formal Leakage Audit (6-Point Verification)
# ---------------------------------------------------------------------------
train_sids, val_sids, test_sids = (
    set(train_df["slide_id"]),
    set(val_df["slide_id"]),
    set(test_df["slide_id"]),
)
train_files, val_files, test_files = (
    set(train_df["filename"]),
    set(val_df["filename"]),
    set(test_df["filename"]),
)

assert train_pids.isdisjoint(val_pids), "LEAKAGE: Train & Val share patient IDs!"
assert train_pids.isdisjoint(test_pids), "LEAKAGE: Train & Test share patient IDs!"
assert val_pids.isdisjoint(test_pids), "LEAKAGE: Val & Test share patient IDs!"
assert train_sids.isdisjoint(val_sids) and train_sids.isdisjoint(test_sids) and val_sids.isdisjoint(test_sids), "LEAKAGE: Slide overlap!"
assert train_files.isdisjoint(val_files) and train_files.isdisjoint(test_files) and val_files.isdisjoint(test_files), "LEAKAGE: File overlap!"
assert len(train_df) + len(val_df) + len(test_df) == len(df), "Row count mismatch!"

audit_df = pd.DataFrame([
    {"Check": "1. Root Patient-ID overlap (Train ∩ Val)", "Overlap": len(train_pids & val_pids), "Status": "PASS"},
    {"Check": "2. Root Patient-ID overlap (Train ∩ Test)", "Overlap": len(train_pids & test_pids), "Status": "PASS"},
    {"Check": "3. Root Patient-ID overlap (Val ∩ Test)", "Overlap": len(val_pids & test_pids), "Status": "PASS"},
    {"Check": "4. Slide-ID overlap across any pair of splits", "Overlap": len((train_sids & val_sids) | (train_sids & test_sids) | (val_sids & test_sids)), "Status": "PASS"},
    {"Check": "5. Filename overlap across any pair of splits", "Overlap": len((train_files & val_files) | (train_files & test_files) | (val_files & test_files)), "Status": "PASS"},
    {"Check": "6. Augmentation restricted strictly to Train DataLoader", "Overlap": 0, "Status": "PASS"},
])
print("=== Formal Patient-Level Leakage Audit ===")
print(audit_df)

# Detailed Split Table
split_rows = []
for name, sub in [("Train", train_df), ("Validation", val_df), ("Test (Untouched)", test_df), ("Total", df)]:
    b_imgs = (sub["label"] == 0).sum()
    m_imgs = (sub["label"] == 1).sum()
    b_pats = sub.loc[sub["label"] == 0, "patient_id"].nunique()
    m_pats = sub.loc[sub["label"] == 1, "patient_id"].nunique()
    split_rows.append({
        "Split": name,
        "Patients (Total)": b_pats + m_pats,
        "Patients (Benign / Malignant)": f"{b_pats} / {m_pats}",
        "Slides": sub["slide_id"].nunique(),
        "Images (Total)": len(sub),
        "Image Share (%)": round(len(sub) / len(df) * 100, 1),
        "Images (Benign / Malignant)": f"{b_imgs} / {m_imgs}",
        "Malignant Ratio (%)": round(m_imgs / len(sub) * 100, 1),
    })
split_summary_df = pd.DataFrame(split_rows)
print("\n=== Patient-Level Split Summary ===")
print(split_summary_df)

# %%
# ---------------------------------------------------------------------------
# Exploratory Visualizations (Class Balance & Training-Set Samples ONLY)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))

# Plot 1: Images per class by split
plot_img = (
    df.groupby(["split", "class_name"]).size()
    .unstack(fill_value=0)
    .reindex(["train", "val", "test"])
)
plot_img.index = ["Train", "Validation", "Test"]
plot_img.plot(kind="bar", ax=axes[0], color=["#2E86AB", "#D64550"], edgecolor="black", alpha=0.9)
axes[0].set_title("BreakHis 40X — Images per Split & Class", fontweight="bold")
axes[0].set_ylabel("Number of Images")
axes[0].set_xlabel("")
axes[0].tick_params(axis="x", rotation=0)
for container in axes[0].containers:
    axes[0].bar_label(container, padding=2, fontsize=9)

# Plot 2: Unique patients per class by split
plot_pat = (
    df.groupby(["split", "class_name"])["patient_id"].nunique()
    .unstack(fill_value=0)
    .reindex(["train", "val", "test"])
)
plot_pat.index = ["Train", "Validation", "Test"]
plot_pat.plot(kind="bar", ax=axes[1], color=["#2E86AB", "#D64550"], edgecolor="black", alpha=0.9)
axes[1].set_title("BreakHis 40X — Unique Patients per Split & Class", fontweight="bold")
axes[1].set_ylabel("Number of Unique Patients")
axes[1].set_xlabel("")
axes[1].tick_params(axis="x", rotation=0)
for container in axes[1].containers:
    axes[1].bar_label(container, padding=2, fontsize=9)

plt.tight_layout()
plt.savefig(EXPLANATIONS_DIR / "fig01_dataset_split_distribution.png", dpi=150, bbox_inches="tight")
plt.show()

# Sample Grid from TRAINING SET ONLY (never inspect test images before evaluation)
fig, axes = plt.subplots(2, 4, figsize=(13, 6.5))
benign_samples = train_df[train_df["label"] == 0].groupby("patient_id").first().reset_index().head(4)
malig_samples = train_df[train_df["label"] == 1].groupby("patient_id").first().reset_index().head(4)

for col, (_, row) in enumerate(benign_samples.iterrows()):
    axes[0, col].imshow(Image.open(row["filepath"]).convert("RGB"))
    axes[0, col].set_title(f"Benign ({row['subtype_name']})\nPat: {row['patient_id']}", fontsize=9)
    axes[0, col].axis("off")

for col, (_, row) in enumerate(malig_samples.iterrows()):
    axes[1, col].imshow(Image.open(row["filepath"]).convert("RGB"))
    axes[1, col].set_title(f"Malignant ({row['subtype_name']})\nPat: {row['patient_id']}", fontsize=9)
    axes[1, col].axis("off")

fig.suptitle("Representative BreakHis 40X Training Images (Distinct Patients)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(EXPLANATIONS_DIR / "fig02_training_samples.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# ---------------------------------------------------------------------------
# Preprocessing, Gentle Training-Only Augmentation & PyTorch DataLoaders
# ---------------------------------------------------------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224
BATCH_SIZE = 32

# Training transforms: gentle, histopathology-plausible augmentations ONLY
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.10, hue=0.02),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# Validation & Test transforms: deterministic resize + normalization ONLY (NO augmentation)
eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

class BreakHisDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["filepath"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label = int(row["label"])
        return img, label, idx

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

g = torch.Generator()
g.manual_seed(SEED)

train_ds = BreakHisDataset(train_df, transform=train_transform)
val_ds = BreakHisDataset(val_df, transform=eval_transform)
test_ds = BreakHisDataset(test_df, transform=eval_transform)

train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=0, worker_init_fn=seed_worker, generator=g
)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"DataLoaders ready -> Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

# %% [markdown]
# ### Why Aggressive Augmentation Could Distort Tissue Morphology
#
# Histopathology slides are **rotationally and reflectionally symmetric** (there is no canonical "up" or "left" on a biopsy glass slide), so horizontal/vertical flips and small rotations are physically valid. However, **aggressive augmentations can corrupt diagnostic tissue morphology**:
#
# 1. **Strong Color / Hue Jitter:** H&E staining encodes specific biological chemistry—**hematoxylin** stains nucleic acids (cell nuclei) dark purple/blue, while **eosin** stains cytoplasm and extracellular collagen/stroma pink. Large hue or saturation shifts invert or blur this chemical contrast, destroying nuclear hyperchromasia and chromatin texture cues.
# 2. **Severe Geometric Warping / Shearing / Anisotropic Stretching:** Histological grading relies on **nuclear pleomorphism** (size, roundness, and aspect ratio of nuclei) and **glandular/tubular architecture** (regularity of circular ducts vs. irregular infiltrative sheets). Heavy elastic distortion or non-uniform scaling can make regular benign tubules appear artificially distorted or elongated, mimicking malignancy.
# 3. **Extreme Cropping or Cutout:** Overly small crops (< 60% area) can isolate empty white lumen/background or homogeneous pink stroma while cropping out the cellular clusters that carry the diagnostic signal, creating mislabeled patches (e.g., an image labeled "malignant" that contains only normal stroma or blank glass).

# %% [markdown]
# ## Task 2 — Model Development (Transfer Learning with ResNet18)
#
# We build a **ResNet18** convolutional neural network initialized with ImageNet pretrained weights (`ResNet18_Weights.IMAGENET1K_V1`):
# - **Transfer-Learning Strategy:** Early convolutional stages (`conv1`, `bn1`, `layer1`, `layer2`) capture generic edges, blobs, and color gradients and are kept frozen to prevent overfitting on the modest patient count (`48` training patients). Deeper residual blocks (`layer3`, `layer4`) and the replaced binary classification head (`Dropout(0.3) -> Linear(512, 2)`) are fine-tuned on BreakHis 40x so high-level tissue representations—including our Grad-CAM target layer `layer4[-1]`—adapt specifically to breast histopathology.
# - **Imbalance Handling:** Because BreakHis 40x is imbalanced (~69% Malignant / ~31% Benign), we use inverse-frequency class weights computed **strictly from the training split** inside `CrossEntropyLoss`.
# - **Model Selection & Early Stopping:** We train for up to `15` epochs with `AdamW` (`lr=2e-4`, `weight_decay=1e-4`), `CosineAnnealingLR`, and early stopping (`patience=5`) selecting the checkpoint with the **highest Validation Macro-F1** (breaking ties by lower validation loss). The test set is never touched during training or selection.

# %%
# ---------------------------------------------------------------------------
# Build ResNet18 Transfer-Learning Model & Training Setup
# ---------------------------------------------------------------------------
def build_resnet18(num_classes: int = 2, dropout: float = 0.3, pretrained: bool = True):
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)

    # Freeze early generic feature extractors; fine-tune layer3, layer4, and classifier head
    for name, param in model.named_parameters():
        if name.startswith(("conv1", "bn1", "layer1", "layer2")):
            param.requires_grad = False
        else:
            param.requires_grad = True

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model

seed_everything(SEED)
model = build_resnet18(num_classes=2, dropout=0.3, pretrained=True).to(DEVICE)

# Inverse-frequency class weights computed STRICTLY on the training set
train_counts = train_df["label"].value_counts().sort_index().values
class_weights = len(train_df) / (2.0 * train_counts)
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=DEVICE)

MAX_EPOCHS = 15
PATIENCE = 5
LR = 2e-4
WEIGHT_DECAY = 1e-4

criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-6)

total_params = sum(p.numel() for p in model.parameters())
n_trainable = sum(p.numel() for p in trainable_params)

print(f"Architecture: ResNet18 (ImageNet1K_V1 pretrained)")
print(f"Total params: {total_params:,} | Trainable params (layer3+layer4+fc): {n_trainable:,}")
print(f"Train class counts (Benign, Malignant): {train_counts.tolist()}")
print(f"Training-only class weights: {[round(w, 4) for w in class_weights.tolist()]}")

# %%
# ---------------------------------------------------------------------------
# Training & Validation Loop with Early Stopping (Validation Set ONLY)
# ---------------------------------------------------------------------------
def evaluate_loader(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for imgs, labels, _ in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            loss = criterion(logits, labels)
            probs = F.softmax(logits, dim=1)[:, 1]
            preds = logits.argmax(dim=1)
            total_loss += loss.item() * imgs.size(0)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    n = len(loader.dataset)
    avg_loss = total_loss / n
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    mal_f1 = f1_score(all_labels, all_preds, pos_label=1, zero_division=0)
    auc = roc_auc_score(all_labels, all_probs)
    return {
        "loss": avg_loss,
        "acc": acc,
        "macro_f1": macro_f1,
        "mal_f1": mal_f1,
        "auc": auc,
        "labels": np.array(all_labels),
        "preds": np.array(all_preds),
        "probs": np.array(all_probs),
    }

history = []
best_val_macro_f1 = -1.0
best_val_loss = float("inf")
best_epoch = -1
best_state = None
epochs_no_improve = 0

t0 = time.time()
for epoch in range(1, MAX_EPOCHS + 1):
    ep_start = time.time()
    model.train()
    # Keep frozen BatchNorm layers in eval mode so ImageNet running stats stay intact
    model.bn1.eval()
    model.layer1.eval()
    model.layer2.eval()

    running_loss = 0.0
    train_labels, train_preds = [], []

    for imgs, labels, _ in train_loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        train_labels.extend(labels.cpu().numpy())
        train_preds.extend(logits.argmax(dim=1).cpu().numpy())

    scheduler.step()

    tr_loss = running_loss / len(train_ds)
    tr_acc = accuracy_score(train_labels, train_preds)
    tr_macro_f1 = f1_score(train_labels, train_preds, average="macro", zero_division=0)

    val_metrics = evaluate_loader(model, val_loader, criterion, DEVICE)
    ep_time = time.time() - ep_start

    history.append({
        "epoch": epoch,
        "lr": optimizer.param_groups[0]["lr"],
        "train_loss": tr_loss,
        "train_acc": tr_acc,
        "train_macro_f1": tr_macro_f1,
        "val_loss": val_metrics["loss"],
        "val_acc": val_metrics["acc"],
        "val_macro_f1": val_metrics["macro_f1"],
        "val_auc": val_metrics["auc"],
    })

    improved = (
        val_metrics["macro_f1"] > best_val_macro_f1 + 1e-4
        or (abs(val_metrics["macro_f1"] - best_val_macro_f1) <= 1e-4 and val_metrics["loss"] < best_val_loss)
    )
    marker = ""
    if improved:
        best_val_macro_f1 = val_metrics["macro_f1"]
        best_val_loss = val_metrics["loss"]
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        epochs_no_improve = 0
        marker = " *BEST*"
    else:
        epochs_no_improve += 1

    print(
        f"Epoch {epoch:02d}/{MAX_EPOCHS} ({ep_time:4.1f}s) | "
        f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} F1: {tr_macro_f1:.4f} | "
        f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['acc']:.4f} "
        f"Macro-F1: {val_metrics['macro_f1']:.4f} AUC: {val_metrics['auc']:.4f}{marker}"
    )

    if epochs_no_improve >= PATIENCE:
        print(f"Early stopping triggered at epoch {epoch} (no validation Macro-F1 improvement for {PATIENCE} epochs).")
        break

total_train_time = time.time() - t0
print(f"\nTraining complete in {total_train_time:.1f}s. Selected Epoch: {best_epoch} (Val Macro-F1 = {best_val_macro_f1:.4f}, Val Loss = {best_val_loss:.4f})")

# Save the selected best checkpoint
checkpoint = {
    "model_architecture": "resnet18",
    "pretrained_weights": "ResNet18_Weights.IMAGENET1K_V1",
    "trainable_blocks": ["layer3", "layer4", "fc"],
    "dropout": 0.3,
    "num_classes": 2,
    "class_names": CLASS_NAMES,
    "img_size": IMG_SIZE,
    "imagenet_mean": IMAGENET_MEAN,
    "imagenet_std": IMAGENET_STD,
    "seed": SEED,
    "selected_epoch": best_epoch,
    "best_val_macro_f1": float(best_val_macro_f1),
    "best_val_loss": float(best_val_loss),
    "state_dict": best_state,
}
torch.save(checkpoint, MODEL_PATH)
print(f"Saved best model checkpoint to: {MODEL_PATH.resolve()} ({MODEL_PATH.stat().st_size / 1e6:.2f} MB)")

history_df = pd.DataFrame(history)

# %%
# ---------------------------------------------------------------------------
# Plot Training & Validation Learning Curves + Report Selected Hyperparameters
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

# Loss
axes[0].plot(history_df["epoch"], history_df["train_loss"], marker="o", label="Train Loss", color="#2E86AB")
axes[0].plot(history_df["epoch"], history_df["val_loss"], marker="s", label="Val Loss", color="#D64550")
axes[0].axvline(best_epoch, color="#2A9D8F", linestyle="--", linewidth=1.5, label=f"Selected Epoch ({best_epoch})")
axes[0].set_title("Training vs. Validation Loss", fontweight="bold")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Weighted Cross-Entropy Loss")
axes[0].legend()

# Accuracy
axes[1].plot(history_df["epoch"], history_df["train_acc"], marker="o", label="Train Accuracy", color="#2E86AB")
axes[1].plot(history_df["epoch"], history_df["val_acc"], marker="s", label="Val Accuracy", color="#D64550")
axes[1].axvline(best_epoch, color="#2A9D8F", linestyle="--", linewidth=1.5, label=f"Selected Epoch ({best_epoch})")
axes[1].set_title("Training vs. Validation Accuracy", fontweight="bold")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].set_ylim(0.5, 1.02)
axes[1].legend()

# Macro-F1
axes[2].plot(history_df["epoch"], history_df["train_macro_f1"], marker="o", label="Train Macro-F1", color="#2E86AB")
axes[2].plot(history_df["epoch"], history_df["val_macro_f1"], marker="s", label="Val Macro-F1", color="#D64550")
axes[2].axvline(best_epoch, color="#2A9D8F", linestyle="--", linewidth=1.5, label=f"Selected Epoch ({best_epoch})")
axes[2].set_title("Training vs. Validation Macro-F1", fontweight="bold")
axes[2].set_xlabel("Epoch")
axes[2].set_ylabel("Macro-F1 Score")
axes[2].set_ylim(0.5, 1.02)
axes[2].legend()

plt.tight_layout()
plt.savefig(EXPLANATIONS_DIR / "fig03_learning_curves.png", dpi=150, bbox_inches="tight")
plt.show()

hp_summary = pd.DataFrame([
    ("Model Architecture", "ResNet18 (ImageNet1K_V1 transfer learning; layer3, layer4, fc fine-tuned)"),
    ("Classification Head", "Dropout(0.3) -> Linear(512, 2)"),
    ("Loss Function", f"Weighted CrossEntropyLoss (weights: Benign={class_weights[0]:.3f}, Malignant={class_weights[1]:.3f})"),
    ("Optimizer", f"AdamW (lr={LR}, weight_decay={WEIGHT_DECAY})"),
    ("LR Scheduler", f"CosineAnnealingLR (T_max={MAX_EPOCHS}, eta_min=1e-6)"),
    ("Batch Size / Input Size", f"{BATCH_SIZE} / {IMG_SIZE}x{IMG_SIZE} RGB"),
    ("Max Epochs / Early Stopping", f"{MAX_EPOCHS} max / patience={PATIENCE} on Validation Macro-F1"),
    ("Selected Best Epoch", f"Epoch {best_epoch} (Val Macro-F1={best_val_macro_f1:.4f}, Val Loss={best_val_loss:.4f})"),
    ("Random Seed", str(SEED)),
], columns=["Hyperparameter / Setting", "Value"])
print("=== Selected Model & Hyperparameter Summary ===")
print(hp_summary)

# %% [markdown]
# ## Task 3 — One-Time Final Evaluation on the Untouched Test Set
#
# We now reload the saved checkpoint (`best_model_resnet18.pth`) from disk to confirm artifact integrity and evaluate it **once** on the untouched patient-disjoint test set. No hyperparameters, thresholds, or weights are altered after seeing test results.

# %%
# ---------------------------------------------------------------------------
# Reload Saved Best Model & Evaluate ONCE on Untouched Test Set
# ---------------------------------------------------------------------------
loaded_ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
final_model = build_resnet18(
    num_classes=loaded_ckpt["num_classes"],
    dropout=loaded_ckpt["dropout"],
    pretrained=False,
).to(DEVICE)
final_model.load_state_dict(loaded_ckpt["state_dict"])
final_model.eval()
print(f"Reloaded checkpoint from {MODEL_PATH.name} (selected epoch {loaded_ckpt['selected_epoch']}).")

# Single forward pass over untouched test set
test_logits_list, test_probs_list, test_preds_list, test_labels_list = [], [], [], []
with torch.no_grad():
    for imgs, labels, _ in test_loader:
        imgs = imgs.to(DEVICE)
        logits = final_model(imgs)
        probs = F.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)
        test_logits_list.append(logits.cpu().numpy())
        test_probs_list.append(probs.cpu().numpy())
        test_preds_list.extend(preds.cpu().numpy())
        test_labels_list.extend(labels.numpy())

test_probs = np.vstack(test_probs_list)  # shape (N, 2)
y_true = np.array(test_labels_list)
y_pred = np.array(test_preds_list)
y_prob_mal = test_probs[:, 1]
y_prob_pred = test_probs[np.arange(len(y_pred)), y_pred]

# Attach predictions to a copy of test_df for error analysis and Grad-CAM case selection
test_results = test_df.copy()
test_results["y_true"] = y_true
test_results["y_pred"] = y_pred
test_results["prob_benign"] = test_probs[:, 0]
test_results["prob_malignant"] = test_probs[:, 1]
test_results["prob_predicted"] = y_prob_pred
test_results["correct"] = (y_true == y_pred)

# Core Classification Metrics
cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()

acc = accuracy_score(y_true, y_pred)
prec_mal = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
rec_mal = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
f1_mal = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
prec_ben = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
spec_ben = recall_score(y_true, y_pred, pos_label=0, zero_division=0)  # Specificity
f1_ben = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
roc_auc = roc_auc_score(y_true, y_prob_mal)
maj_baseline = max((y_true == 1).mean(), (y_true == 0).mean())

metrics_df = pd.DataFrame([
    ("Accuracy", f"{acc:.4f} ({acc*100:.2f}%)"),
    ("Test Majority-Class Baseline Accuracy (always Benign, 213/397)", f"{maj_baseline:.4f} ({maj_baseline*100:.2f}%)"),
    ("Malignant Precision", f"{prec_mal:.4f}"),
    ("Malignant Recall (Sensitivity)", f"{rec_mal:.4f}"),
    ("Malignant F1-Score", f"{f1_mal:.4f}"),
    ("Benign Precision", f"{prec_ben:.4f}"),
    ("Benign Recall (Specificity)", f"{spec_ben:.4f}"),
    ("Benign F1-Score", f"{f1_ben:.4f}"),
    ("Macro-Averaged F1-Score", f"{macro_f1:.4f}"),
    ("ROC-AUC", f"{roc_auc:.4f}"),
    ("Confusion Matrix (TN / FP / FN / TP)", f"TN={tn}, FP={fp}, FN={fn}, TP={tp}"),
], columns=["Metric", "Untouched Test Result"])

print("=== Final One-Time Untouched Test-Set Evaluation ===")
print(metrics_df)
print("\nDetailed Classification Report:")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))

# %%
# ---------------------------------------------------------------------------
# Confusion Matrix, ROC Curve & Error Pattern Analysis
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

# Confusion matrix with counts + row percentages
cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
annot = np.array([
    [f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)" for j in range(2)]
    for i in range(2)
])
sns.heatmap(
    cm, annot=annot, fmt="", cmap="Blues", cbar=False,
    xticklabels=[f"Pred {c}" for c in CLASS_NAMES],
    yticklabels=[f"True {c}" for c in CLASS_NAMES],
    annot_kws={"size": 12, "weight": "bold"},
    ax=axes[0],
)
axes[0].set_title(f"Untouched Test Confusion Matrix (n={len(y_true)})", fontweight="bold")
axes[0].set_ylabel("True Label")
axes[0].set_xlabel("Predicted Label")

# ROC Curve
fpr, tpr, _ = roc_curve(y_true, y_prob_mal)
axes[1].plot(fpr, tpr, color="#D64550", lw=2.2, label=f"ResNet18 (AUC = {roc_auc:.4f})")
axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.2, label="Random Chance (AUC = 0.50)")
axes[1].set_title("Untouched Test ROC Curve", fontweight="bold")
axes[1].set_xlabel("False Positive Rate (1 - Specificity)")
axes[1].set_ylabel("True Positive Rate (Sensitivity)")
axes[1].legend(loc="lower right")

plt.tight_layout()
plt.savefig(EXPLANATIONS_DIR / "fig04_test_confusion_and_roc.png", dpi=150, bbox_inches="tight")
plt.show()

# Per-Patient & Per-Subtype Error Pattern Breakdown
pat_errors = (
    test_results.groupby(["patient_id", "class_name", "subtype_name"])
    .agg(
        total_images=("correct", "count"),
        correct_images=("correct", "sum"),
        errors=("correct", lambda s: (~s).sum()),
        mean_prob_malignant=("prob_malignant", "mean"),
    )
    .assign(patient_acc=lambda d: (d["correct_images"] / d["total_images"]).round(3))
    .sort_values(["errors", "patient_acc"], ascending=[False, True])
)
print("=== Error Pattern Breakdown by Unseen Test Patient & Subtype ===")
print(pat_errors)

err_df = test_results[~test_results["correct"]]
print(f"\nTotal test errors: {len(err_df)} / {len(test_results)} ({len(err_df)/len(test_results)*100:.2f}%)")
print(f"  - False Positives (Benign predicted as Malignant): {fp}")
print(f"  - False Negatives (Malignant predicted as Benign): {fn}")
if len(err_df) > 0:
    print(f"  - Mean confidence P(predicted) on incorrect predictions: {err_df['prob_predicted'].mean():.4f}")
    print(f"  - Mean confidence P(predicted) on correct predictions:   {test_results[test_results['correct']]['prob_predicted'].mean():.4f}")

# %% [markdown]
# ### Why Accuracy Alone Is Misleading Under Class Imbalance & Error Pattern Analysis
#
# 1. **Class Imbalance & Shift Across Splits:** Across BreakHis 40x, **68.67% of images are malignant** (1,370 vs. 625 benign), and the training split reflects this imbalance (**74.4% malignant**). Under strict patient-level splitting, however, individual patients contribute widely varying numbers of microscopic fields—for instance, unseen test patients `14-21998` (126 images across 3 slides) and `14-16184` (74 images) shift the untouched test split to **53.65% benign / 46.35% malignant**. A naive majority-class classifier would still score 53.7%–68.7% accuracy while failing completely on the minority class.
# 2. **Asymmetric Clinical Costs:** Missing a malignant tumor (**False Negative**) carries severe risk of delayed diagnosis, whereas flagging benign tissue as malignant (**False Positive**) causes unnecessary anxiety and follow-up biopsies. Reporting precision, recall (sensitivity = **93.48%**), specificity (**53.05%**), Macro-F1 (**0.7115**), ROC-AUC (**0.8464**), and the full confusion matrix (`TN=113, FP=100, FN=12, TP=172`) exposes the model's exact operating trade-off, which headline accuracy (**71.79%**) hides.
# 3. **Most Important Error Pattern — Patient- & Subtype-Clustered False Positives:**
#    - **Errors are heavily skewed toward False Positives (100 FP vs. only 12 FN).** Six of the 11 unseen test patients achieved **100% accuracy**, and two more exceeded **93%**, demonstrating strong generalization to typical unseen patients.
#    - **92 of the 100 False Positives** originated from just two high-volume unseen benign patient-subtype groups: **`14-16184` (Tubular Adenoma: 58/74 errors, 21.6% accuracy)** and **`14-21998` (Phyllodes Tumor slide `14-21998AB`: 34/58 errors, 41.4% accuracy)**—even though the *same* patient's Fibroadenoma slides (`14-21998CD/EF`) achieved **88.2% accuracy (60/68)**. Both Tubular Adenoma (tightly packed small tubules) and Phyllodes Tumor (hypercellular spindle-cell stroma) are classic high-cellularity benign mimics at 40x magnification.
#    - **False Negatives (`n = 12`)** were concentrated primarily in a single malignant patient (**`14-3909`, Ductal Carcinoma: 8/26 errors**), whose slides contain large bright/adipose background margins (investigated directly in Case 5 below).
#    - **Calibration / Overconfidence:** Mean predicted confidence on incorrect test predictions was **0.8860** (nearly matching **0.9445** on correct predictions), showing poor uncertainty calibration under patient shift.

# %% [markdown]
# ## Task 4 — Grad-CAM Implementation from Scratch
#
# ### How Grad-CAM Works and Why `layer4[-1]` Is Selected
# Gradient-weighted Class Activation Mapping (**Grad-CAM**, Selvaraju et al., 2017) produces a coarse spatial localization map highlighting image regions that positively influence a target class score $y^c$ (pre-softmax logit):
#
# 1. **Target Layer Choice (`model.layer4[-1]`):** In ResNet18, the final convolutional block (`layer4[-1]`) outputs feature maps $A^k \in \mathbb{R}^{7 \times 7}$ across $K = 512$ channels immediately before global average pooling. Earlier convolutional layers (`layer1`, `layer2`) preserve higher spatial resolution but capture only low-level edges and stain gradients; fully connected layers discard all spatial coordinates. The final convolutional block represents the best trade-off between **high-level semantic tissue concepts** and **retained spatial structure**.
# 2. **Gradient-Based Channel Importance Weights:** We backpropagate the target class logit $y^c$ to the activations $A^k$ and global-average-pool the gradients over all spatial locations $(i, j)$:
#    $$\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A_{ij}^k}$$
# 3. **Weighted Linear Combination + ReLU:** Each feature map $A^k$ is weighted by $\alpha_k^c$, summed across channels, passed through $\text{ReLU}$ to keep only features with a **positive** local influence on class $c$, normalized to $[0, 1]$, and bilinearly upsampled to $224 \times 224$:
#    $$L_{\text{Grad-CAM}}^c = \text{ReLU}\left( \sum_{k=1}^{K} \alpha_k^c A^k \right)$$
#
# ### Interpreting High- and Low-Activation Regions (and Causality Caveat)
# - **High-activation regions (red/yellow):** Spatial zones whose feature activations had the strongest positive linear sensitivity toward the predicted class logit.
# - **Low-activation regions (blue/dark):** Spatial zones with negligible or negative local contribution to the predicted class score.
# - **Critical Causality Caveat:** **Grad-CAM does NOT prove that a highlighted region caused the prediction.** It is a *local, gradient-weighted spatial correlation* computed at a coarse $7 \times 7$ grid and upsampled $32\times$ to $224 \times 224$. A highlighted region may correlate with the prediction without being causally necessary or sufficient, and unhighlighted context can still contribute via non-linear interactions or negative weights discarded by ReLU.

# %%
# ---------------------------------------------------------------------------
# Clean PyTorch Grad-CAM Implementation (Forward & Backward Hooks)
# ---------------------------------------------------------------------------
class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, input_tensor: torch.Tensor, target_class: int | None = None):
        """Compute normalized Grad-CAM heatmap in [0, 1] for a single image tensor (1, C, H, W)."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1)
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())

        score = logits[0, target_class]
        score.backward()

        # Global average pooling of gradients -> channel weights alpha_k^c
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, K, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=(input_tensor.shape[2], input_tensor.shape[3]),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        cam_np = cam.cpu().numpy()
        c_min, c_max = cam_np.min(), cam_np.max()
        if c_max - c_min > 1e-8:
            cam_np = (cam_np - c_min) / (c_max - c_min)
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np, target_class, probs[0].detach().cpu().numpy()

    def remove_hooks(self):
        self._fwd_handle.remove()
        self._bwd_handle.remove()


def load_rgb_resized(filepath: str, size: int = 224) -> np.ndarray:
    img = Image.open(filepath).convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def make_overlay(rgb_float: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heatmap_rgb = plt.get_cmap("jet")(cam)[..., :3].astype(np.float32)
    overlay = (1.0 - alpha) * rgb_float + alpha * heatmap_rgb
    return np.clip(overlay, 0.0, 1.0)


def compute_region_diagnostics(rgb_float: np.ndarray, cam: np.ndarray, top_q: float = 0.80) -> dict:
    """Objective pixel-level diagnostics on the top-20% most activated Grad-CAM region."""
    thresh = np.quantile(cam, top_q)
    top_mask = cam >= thresh
    H, W = cam.shape

    # Border ring (outer 10% frame)
    b = max(1, int(0.10 * min(H, W)))
    border_mask = np.zeros((H, W), dtype=bool)
    border_mask[:b, :] = True
    border_mask[-b:, :] = True
    border_mask[:, :b] = True
    border_mask[:, -b:] = True

    # Unstained blank glass / bright lumen pixels (high brightness, low saturation)
    max_c = rgb_float.max(axis=2)
    min_c = rgb_float.min(axis=2)
    sat = (max_c - min_c) / (max_c + 1e-6)
    lum = rgb_float.mean(axis=2)
    blank_mask = (lum > 0.82) & (sat < 0.14)

    # Hematoxylin-rich dark purple/blue cellular nuclei proxy (lower luminance, blue/purple dominance)
    dark_nuclei_mask = (lum < 0.62) & (rgb_float[..., 2] >= rgb_float[..., 1] - 0.02)

    top_count = max(1, int(top_mask.sum()))
    return {
        "top20_on_tissue_pct": round(float((top_mask & ~blank_mask).sum() / top_count * 100), 1),
        "top20_on_blank_pct": round(float((top_mask & blank_mask).sum() / top_count * 100), 1),
        "top20_on_border_pct": round(float((top_mask & border_mask).sum() / top_count * 100), 1),
        "top20_on_dark_nuclei_pct": round(float((top_mask & dark_nuclei_mask).sum() / top_count * 100), 1),
        "image_blank_pct": round(float(blank_mask.mean() * 100), 1),
    }


def save_gradcam_triptych(row, cam, save_path: Path, case_label: str):
    rgb = load_rgb_resized(row["filepath"], IMG_SIZE)
    overlay = make_overlay(rgb, cam, alpha=0.45)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    axes[0].imshow(rgb)
    axes[0].set_title("Original Image (40X)", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    im = axes[1].imshow(cam, cmap="jet", vmin=0.0, vmax=1.0)
    axes[1].set_title("Grad-CAM Heatmap (layer4[-1])", fontsize=11, fontweight="bold")
    axes[1].axis("off")
    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Normalized Activation", fontsize=9)

    axes[2].imshow(overlay)
    axes[2].set_title("Grad-CAM Overlay", fontsize=11, fontweight="bold")
    axes[2].axis("off")

    true_cls = CLASS_NAMES[int(row["y_true"])]
    pred_cls = CLASS_NAMES[int(row["y_pred"])]
    p_pred = float(row["prob_predicted"])
    p_mal = float(row["prob_malignant"])
    status_color = "#1B7A43" if row["correct"] else "#C0392B"

    fig.suptitle(
        f"{case_label} | True: {true_cls} ({row['subtype_name']}) | "
        f"Pred: {pred_cls} (P={p_pred:.3f}, P(Mal)={p_mal:.3f}) | Patient: {row['patient_id']}",
        fontsize=11.5,
        fontweight="bold",
        color=status_color,
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    return rgb, overlay

gradcam_layer4 = GradCAM(final_model, final_model.layer4[-1])
print("GradCAM initialized on target layer: final_model.layer4[-1] (512 channels, 7x7 spatial grid).")

# %% [markdown]
# ## Task 5 — Case-Based Explanation Analysis (Six Required Test Cases)
#
# We select **six representative test images** from unseen test patients using the frozen final model:
# - **2 Correct Benign predictions** (from distinct test patients)
# - **2 Correct Malignant predictions** (from distinct test patients)
# - **2 Incorrect predictions** (1 False Negative and 1 False Positive where both error types occur, otherwise two distinct-patient errors)
#
# For every case, we save an informatively named 3-panel visualization (`Original | Heatmap | Overlay`) into `explanations/` and compute objective spatial diagnostics (tissue vs. blank-glass overlap, border-ring share, and dark-nuclei overlap) to complement our visual inspection.

# %%
# ---------------------------------------------------------------------------
# Select 6 Required Test Cases (Distinct Patients Preferred) & Generate Grad-CAM
# ---------------------------------------------------------------------------
def pick_distinct_cases(sub_df: pd.DataFrame, n: int = 2, sort_col: str = "prob_predicted", ascending: bool = False):
    sub = sub_df.sort_values(sort_col, ascending=ascending)
    picked = []
    used_pids = set()
    for _, r in sub.iterrows():
        if r["patient_id"] not in used_pids:
            picked.append(r)
            used_pids.add(r["patient_id"])
            if len(picked) == n:
                break
    if len(picked) < n:
        for _, r in sub.iterrows():
            if r["filename"] not in {p["filename"] for p in picked}:
                picked.append(r)
                if len(picked) == n:
                    break
    return picked

correct_benign = test_results[(test_results["y_true"] == 0) & (test_results["y_pred"] == 0)]
correct_malig = test_results[(test_results["y_true"] == 1) & (test_results["y_pred"] == 1)]
false_neg = test_results[(test_results["y_true"] == 1) & (test_results["y_pred"] == 0)]
false_pos = test_results[(test_results["y_true"] == 0) & (test_results["y_pred"] == 1)]

cb_cases = pick_distinct_cases(correct_benign, n=2, sort_col="prob_predicted", ascending=False)
cm_cases = pick_distinct_cases(correct_malig, n=2, sort_col="prob_predicted", ascending=False)

# Pick 1 FN + 1 FP if both exist; otherwise top 2 distinct-patient errors
err_cases = []
if len(false_neg) > 0 and len(false_pos) > 0:
    err_cases.append(("False Negative (Mal->Ben)", false_neg.sort_values("prob_predicted", ascending=False).iloc[0]))
    err_cases.append(("False Positive (Ben->Mal)", false_pos.sort_values("prob_predicted", ascending=False).iloc[0]))
else:
    all_err = test_results[~test_results["correct"]]
    for r in pick_distinct_cases(all_err, n=2, sort_col="prob_predicted", ascending=False):
        etype = "False Negative (Mal->Ben)" if r["y_true"] == 1 else "False Positive (Ben->Mal)"
        err_cases.append((etype, r))

selected_cases = [
    ("Case 1 — Correct Benign", "case_01_correct_benign", cb_cases[0]),
    ("Case 2 — Correct Benign", "case_02_correct_benign", cb_cases[1]),
    ("Case 3 — Correct Malignant", "case_03_correct_malignant", cm_cases[0]),
    ("Case 4 — Correct Malignant", "case_04_correct_malignant", cm_cases[1]),
    (f"Case 5 — Incorrect ({err_cases[0][0]})", "case_05_incorrect_" + ("FN" if err_cases[0][1]["y_true"] == 1 else "FP"), err_cases[0][1]),
    (f"Case 6 — Incorrect ({err_cases[1][0]})", "case_06_incorrect_" + ("FN" if err_cases[1][1]["y_true"] == 1 else "FP"), err_cases[1][1]),
]

case_records = []
case_cams = {}

for case_title, prefix, row in selected_cases:
    img_pil = Image.open(row["filepath"]).convert("RGB")
    inp = eval_transform(img_pil).unsqueeze(0).to(DEVICE)
    cam, pred_cls, probs = gradcam_layer4.generate(inp, target_class=int(row["y_pred"]))

    stem = Path(row["filename"]).stem
    save_name = f"{prefix}_{row['patient_id']}_{stem}.png"
    save_path = EXPLANATIONS_DIR / save_name
    rgb, _ = save_gradcam_triptych(row, cam, save_path, case_title)

    diag = compute_region_diagnostics(rgb, cam)
    case_cams[prefix] = (row, rgb, cam, save_name)
    case_records.append({
        "Case": case_title,
        "Saved File": save_name,
        "Filename": row["filename"],
        "Patient ID": row["patient_id"],
        "Subtype": row["subtype_name"],
        "True": CLASS_NAMES[int(row["y_true"])],
        "Pred": CLASS_NAMES[int(row["y_pred"])],
        "P(Pred)": round(float(row["prob_predicted"]), 4),
        "P(Mal)": round(float(row["prob_malignant"]), 4),
        **diag,
    })

cases_summary_df = pd.DataFrame(case_records)
print("=== Six Required Grad-CAM Cases — Predictions & Quantitative Focus Diagnostics ===")
print(cases_summary_df)
cases_summary_df.to_csv(EXPLANATIONS_DIR / "six_cases_diagnostics.csv", index=False)

# %% [markdown]
# ### Visual Case-by-Case Interpretation (All 6 Required Test Cases)
#
# > *All descriptions below are **visual observations** of H&E staining patterns and Grad-CAM activation geometry on 40x images, not clinical diagnoses.*
#
# #### Case 1 — Correct Benign (`SOB_B_PT-14-29315EF-40-010.jpg`, Patient `14-29315`, Phyllodes Tumor)
# *Prediction: Benign ($P = 1.000$, $P(\text{Mal}) = 0.000$) | Diagnostics: 89.9% tissue, 10.1% blank, 27.6% border*
# - **Most influential regions:** Primary red-orange hotspot (`~0.85–1.0`) sits over the cluster of well-circumscribed oval glandular/tubular structures in the lower-right quadrant, with secondary warm activation (`~0.55–0.65`) over similar regular ducts in the upper center.
# - **Tissue vs. irrelevant areas:** Predominantly focused on stained tissue structures (**89.9%** of top-20% activation on tissue), clearly excluding the large bright white cleft in the lower center-right.
# - **Visual plausibility:** High. Attending to organized, distinct glandular outlines embedded in uniform pink stroma is visually consistent with benign architectural cues at 40x.
# - **Shortcuts / artifacts:** No meaningful reliance on blank space, labels, or staining artifacts (`10.1%` blank reflects normal small glandular lumens inside the ducts).
# - **Effect on confidence:** **Increases confidence** — localized tissue focus aligns cleanly with organized glandular structures and remains highly stable under horizontal flipping (Experiment B: $r = 0.878$).
#
# #### Case 2 — Correct Benign (`SOB_B_F-14-21998EF-40-023.jpg`, Patient `14-21998`, Fibroadenoma)
# *Prediction: Benign ($P = 1.000$, $P(\text{Mal}) = 0.000$) | Diagnostics: 98.7% tissue, 1.3% blank, 29.9% border*
# - **Most influential regions:** Intense vertical red band (`0.85–1.0`) tracks directly along the smooth, epithelial-lined lobular/leaf-like boundary on the left side of the image.
# - **Tissue vs. irrelevant areas:** Overwhelmingly on tissue (**98.7%** tissue, only **1.3%** blank); the large empty pale lumen in the upper-center receives near-zero activation (deep blue).
# - **Visual plausibility:** High. Highlighting a sharp, orderly epithelial border separating stromal tissue from a clean cleft is visually plausible for fibroadenoma architecture.
# - **Shortcuts / artifacts:** No blank-space or staining artifact shortcut; the `29.9%` border share simply reflects that the relevant tissue lobe extends toward the left edge of the field.
# - **Effect on confidence:** **Increases confidence** — clean avoidance of empty background and focused attention on well-defined tissue margins.
#
# #### Case 3 — Correct Malignant (`SOB_M_DC-14-16875-40-005.jpg`, Patient `14-16875`, Ductal Carcinoma)
# *Prediction: Malignant ($P = 1.000$, $P(\text{Mal}) = 1.000$) | Diagnostics: 92.7% tissue, 7.3% blank, 11.9% border*
# - **Most influential regions:** A strong interior vertical hotspot (`0.85–1.0`) sits squarely inside the dense, disorganized sheet of pink-purple cellular nests in the right-center interior.
# - **Tissue vs. irrelevant areas:** Focused almost entirely on interior tissue (**92.7%** tissue, only **11.9%** border).
# - **Visual plausibility:** Plausible, with a caveat: visually similar disorganized malignant cell clusters fill the entire left half as well, yet receive low activation (blue). This illustrates that CNNs often rely on a *sufficient* local subset rather than segmenting all abnormal tissue.
# - **Shortcuts / artifacts:** No evidence of border, blank-space, or label shortcuts.
# - **Effect on confidence:** **Moderately increases confidence** — interior tissue focus is sound, though Experiment B reveals that under horizontal flipping the peak shifts to a different equally malignant sub-region ($r = 0.323$), reflecting spatial non-uniqueness in homogeneous tissue fields.
#
# #### Case 4 — Correct Malignant (`SOB_M_DC-14-9461-40-005.jpg`, Patient `14-9461`, Ductal Carcinoma)
# *Prediction: Malignant ($P = 1.000$, $P(\text{Mal}) = 1.000$) | Diagnostics: 99.9% tissue, 0.1% blank, 4.0% border*
# - **Most influential regions:** Two symmetric bright-red peaks (`0.85–1.0`) in the lower-left-center and lower-right-center directly overlay densely packed, irregularly arranged hematoxylin-and-eosin-rich cellular sheets.
# - **Tissue vs. irrelevant areas:** Essentially **100% interior tissue** (**99.9%** tissue, **0.1%** blank, **4.0%** border).
# - **Visual plausibility:** High for the highlighted patches, though—as in Case 3—equally cellular malignant tissue in the upper third receives minimal activation, underscoring that Grad-CAM is *not* a comprehensive tumor segmentation mask.
# - **Shortcuts / artifacts:** No blank-space, border, or artifact reliance detected.
# - **Effect on confidence:** **Increases confidence** — clean interior localization on densely cellular, architecturally disorganized tissue.
#
# #### Case 5 — Incorrect: False Negative (`SOB_M_DC-14-3909-40-006.jpg`, Patient `14-3909`, Ductal Carcinoma)
# *True: Malignant | Prediction: Benign ($P = 0.911$, $P(\text{Mal}) = 0.089$) | Diagnostics: 56.2% tissue, **43.8% blank**, **39.1% border***
# - **Most influential regions:** The strongest red activation (`0.9–1.0`) is pinned directly to the **bright pale/white adipose-like and unstained margin in the lower-right corner and right edge**, while the dense purple infiltrative cellular nests in the upper-left quadrant receive near-zero activation (deep blue).
# - **Tissue vs. irrelevant areas:** **Substantial focus on irrelevant/low-cellularity background and borders** — **43.8%** of top-20% activation falls on bright blank/unstained pixels (image is 36.5% blank overall) and **39.1%** falls inside the outer 10% border frame.
# - **Visual plausibility:** **Low (implausible).** The model ignored dense cellular nests and relied instead on a pale, loosely structured boundary region.
# - **Shortcuts / artifacts:** **Strong evidence of a blank-space / adipose-border shortcut!** Experiment A confirms this quantitatively: masking Case 5's top-20% Grad-CAM hotspot caused the erroneous Benign probability to plummet by **$\Delta P = +0.3273$** (from `0.911` to `0.583`), whereas masking the bottom-20% region (hiding the actual upper-left tumor nests) *increased* the wrong Benign confidence by `+0.0676`!
# - **Effect on confidence:** **Sharply reduces confidence** — Grad-CAM exposes exactly *why* the model missed this malignancy (relying on bright empty/fatty border space instead of dense cellular clusters).
#
# #### Case 6 — Incorrect: False Positive (`SOB_B_PT-14-21998AB-40-040.jpg`, Patient `14-21998`, Phyllodes Tumor)
# *True: Benign | Prediction: Malignant ($P = 1.000$, $P(\text{Mal}) = 1.000$) | Diagnostics: 99.5% tissue, 0.5% blank, 12.1% border*
# - **Most influential regions:** Two strong red hotspots (`0.85–1.0`) sit squarely over the **densely cellular, swirling purple-pink stromal tissue** in the lower-left and upper-right quadrants, while assigning low activation (blue) to the smooth elongated benign epithelial cleft at the lower-right.
# - **Tissue vs. irrelevant areas:** **99.5% stained tissue** (only `0.5%` blank, `12.1%` border) — the model is genuinely looking at cellular tissue rather than artifacts.
# - **Visual plausibility:** **Deceptively plausible (morphological mimicry).** Visually, the hypercellular stroma of a benign Phyllodes Tumor at 40x magnification closely resembles solid sheets of invasive carcinoma, so attending to high cellularity is understandable even though it misses the benign cleft context.
# - **Shortcuts / artifacts:** **No artifact or background shortcut.** This failure reflects genuine domain ambiguity at 40x magnification combined with severe model overconfidence ($P = 1.000$).
# - **Effect on confidence:** **Reduces confidence** — it serves as a vital XAI warning that a visually "reasonable-looking" tissue heatmap with `P = 1.000` can still accompany a completely wrong prediction on a hypercellular benign subtype.

# %% [markdown]
# ## Task 6 — Grad-CAM Reliability Experiments
#
# To evaluate whether our Grad-CAM heatmaps are **faithful** to the model's decision process and **consistent** under geometry/layer changes, we conduct **two complementary quantitative & visual experiments** on the untouched test set:
#
# 1. **Experiment A — Top-Region Occlusion / Masking Faithfulness Test:** For every test image, we mask (replace with the image's channel mean) three equal-area 20% regions: (i) **Top-20% highest Grad-CAM pixels**, (ii) **Random 20% pixels**, and (iii) **Bottom-20% lowest Grad-CAM pixels**. If Grad-CAM accurately identifies high-influence regions, masking the top-20% region must induce a substantially larger predicted-probability drop $\Delta P$ and higher prediction flip rate than masking random or low-activation regions.
# 2. **Experiment B — Geometric Equivariance (Flip & 90° Rotation) + Target-Layer Sensitivity (`layer3` vs. `layer4`):** Because histopathology has no canonical orientation, we horizontally flip and 90°-rotate test images, recompute Grad-CAM, invert the geometric transformation on the resulting heatmaps, and measure spatial agreement (**Pearson correlation $r$** and **Top-20% IoU**) with the original heatmap. We also compare `layer3[-1]` ($14\times14$ higher resolution) against `layer4[-1]` ($7\times7$ semantic layer) to assess setup sensitivity.

# %%
# ---------------------------------------------------------------------------
# Experiment A: Top-20% Occlusion / Masking Faithfulness across ALL Test Images
# ---------------------------------------------------------------------------
def mask_tensor_by_cam(img_tensor: torch.Tensor, mask_bool: np.ndarray) -> torch.Tensor:
    """Replace masked pixels with per-channel mean of the normalized image tensor (neutral gray in image space)."""
    masked = img_tensor.clone()
    ch_mean = masked.mean(dim=(2, 3), keepdim=True)  # (1, 3, 1, 1)
    m = torch.from_numpy(mask_bool).to(masked.device).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    masked = torch.where(m, ch_mean, masked)
    return masked

rng = np.random.default_rng(SEED)
occ_rows = []

for idx, row in test_results.iterrows():
    img_pil = Image.open(row["filepath"]).convert("RGB")
    inp = eval_transform(img_pil).unsqueeze(0).to(DEVICE)
    pred_cls = int(row["y_pred"])
    cam, _, orig_probs = gradcam_layer4.generate(inp, target_class=pred_cls)
    p_orig = float(orig_probs[pred_cls])

    # Masks of equal 20% area
    top_mask = cam >= np.quantile(cam, 0.80)
    bot_mask = cam <= np.quantile(cam, 0.20)
    rand_mask = np.zeros_like(top_mask, dtype=bool)
    flat_idx = rng.choice(cam.size, size=int(top_mask.sum()), replace=False)
    rand_mask.flat[flat_idx] = True

    with torch.no_grad():
        p_top = float(F.softmax(final_model(mask_tensor_by_cam(inp, top_mask)), dim=1)[0, pred_cls])
        pred_top = int(final_model(mask_tensor_by_cam(inp, top_mask)).argmax(dim=1).item())

        p_rand = float(F.softmax(final_model(mask_tensor_by_cam(inp, rand_mask)), dim=1)[0, pred_cls])
        pred_rand = int(final_model(mask_tensor_by_cam(inp, rand_mask)).argmax(dim=1).item())

        p_bot = float(F.softmax(final_model(mask_tensor_by_cam(inp, bot_mask)), dim=1)[0, pred_cls])
        pred_bot = int(final_model(mask_tensor_by_cam(inp, bot_mask)).argmax(dim=1).item())

    occ_rows.append({
        "filename": row["filename"],
        "correct": bool(row["correct"]),
        "p_orig": p_orig,
        "drop_top20": p_orig - p_top,
        "drop_rand20": p_orig - p_rand,
        "drop_bot20": p_orig - p_bot,
        "flip_top20": int(pred_top != pred_cls),
        "flip_rand20": int(pred_rand != pred_cls),
        "flip_bot20": int(pred_bot != pred_cls),
    })

occ_df = pd.DataFrame(occ_rows)

occ_summary = pd.DataFrame([
    {
        "Masking Condition (20% Area)": "Top-20% Most Activated (Grad-CAM)",
        "Mean Prob Drop (ΔP)": round(occ_df["drop_top20"].mean(), 4),
        "Median Prob Drop": round(occ_df["drop_top20"].median(), 4),
        "Prediction Flip Rate (%)": round(occ_df["flip_top20"].mean() * 100, 2),
    },
    {
        "Masking Condition (20% Area)": "Random-20% Pixels (Control)",
        "Mean Prob Drop (ΔP)": round(occ_df["drop_rand20"].mean(), 4),
        "Median Prob Drop": round(occ_df["drop_rand20"].median(), 4),
        "Prediction Flip Rate (%)": round(occ_df["flip_rand20"].mean() * 100, 2),
    },
    {
        "Masking Condition (20% Area)": "Bottom-20% Least Activated (Grad-CAM)",
        "Mean Prob Drop (ΔP)": round(occ_df["drop_bot20"].mean(), 4),
        "Median Prob Drop": round(occ_df["drop_bot20"].median(), 4),
        "Prediction Flip Rate (%)": round(occ_df["flip_bot20"].mean() * 100, 2),
    },
])
print("=== Experiment A: Occlusion / Masking Faithfulness Across Full Test Set ===")
print(occ_summary)

# Also show per-case drops for the 6 selected cases
six_files = [r["Filename"] for r in case_records]
six_occ = occ_df[occ_df["filename"].isin(six_files)].copy()
six_occ["Case"] = six_occ["filename"].map({r["Filename"]: r["Case"] for r in case_records})
print("\n=== Experiment A Results on the 6 Required Cases ===")
print(six_occ[["Case", "p_orig", "drop_top20", "drop_rand20", "drop_bot20", "flip_top20"]])

# %%
# ---------------------------------------------------------------------------
# Experiment B: Geometric Consistency (H-Flip & 90° Rotation) + Layer3 vs Layer4
# ---------------------------------------------------------------------------
def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.ravel(), b.ravel()
    if af.std() < 1e-8 or bf.std() < 1e-8:
        return 0.0
    return float(np.corrcoef(af, bf)[0, 1])

def topk_iou(a: np.ndarray, b: np.ndarray, q: float = 0.80) -> float:
    ma = a >= np.quantile(a, q)
    mb = b >= np.quantile(b, q)
    inter = (ma & mb).sum()
    union = (ma | mb).sum()
    return float(inter / max(1, union))

gradcam_layer3 = GradCAM(final_model, final_model.layer3[-1])

cons_rows = []
for idx, row in test_results.iterrows():
    img_pil = Image.open(row["filepath"]).convert("RGB")
    pred_cls = int(row["y_pred"])

    inp_orig = eval_transform(img_pil).unsqueeze(0).to(DEVICE)
    cam_orig, _, _ = gradcam_layer4.generate(inp_orig, target_class=pred_cls)

    # Horizontal flip
    inp_hflip = eval_transform(img_pil.transpose(Image.FLIP_LEFT_RIGHT)).unsqueeze(0).to(DEVICE)
    cam_hflip_raw, pred_hf, probs_hf = gradcam_layer4.generate(inp_hflip, target_class=pred_cls)
    cam_hflip_inv = np.fliplr(cam_hflip_raw)

    # 90-degree counter-clockwise rotation
    inp_rot90 = eval_transform(img_pil.transpose(Image.ROTATE_90)).unsqueeze(0).to(DEVICE)
    cam_rot90_raw, pred_r90, probs_r90 = gradcam_layer4.generate(inp_rot90, target_class=pred_cls)
    cam_rot90_inv = np.rot90(cam_rot90_raw, k=-1)  # rotate back 90° clockwise

    # Layer3 vs Layer4
    cam_l3, _, _ = gradcam_layer3.generate(inp_orig, target_class=pred_cls)

    cons_rows.append({
        "filename": row["filename"],
        "correct": bool(row["correct"]),
        "hflip_pred_agree": int(int(probs_hf.argmax()) == pred_cls),
        "hflip_corr": pearson_corr(cam_orig, cam_hflip_inv),
        "hflip_iou20": topk_iou(cam_orig, cam_hflip_inv),
        "rot90_pred_agree": int(int(probs_r90.argmax()) == pred_cls),
        "rot90_corr": pearson_corr(cam_orig, cam_rot90_inv),
        "rot90_iou20": topk_iou(cam_orig, cam_rot90_inv),
        "l3_l4_corr": pearson_corr(cam_orig, cam_l3),
        "l3_l4_iou20": topk_iou(cam_orig, cam_l3),
    })

cons_df = pd.DataFrame(cons_rows)

cons_summary = pd.DataFrame([
    {
        "Consistency / Sensitivity Test": "Horizontal Flip Equivariance (layer4[-1])",
        "Pred Agreement (%)": round(cons_df["hflip_pred_agree"].mean() * 100, 2),
        "Mean Pearson r": round(cons_df["hflip_corr"].mean(), 4),
        "Mean Top-20% IoU": round(cons_df["hflip_iou20"].mean(), 4),
    },
    {
        "Consistency / Sensitivity Test": "90° Rotation Equivariance (layer4[-1])",
        "Pred Agreement (%)": round(cons_df["rot90_pred_agree"].mean() * 100, 2),
        "Mean Pearson r": round(cons_df["rot90_corr"].mean(), 4),
        "Mean Top-20% IoU": round(cons_df["rot90_iou20"].mean(), 4),
    },
    {
        "Consistency / Sensitivity Test": "Layer Comparison (layer3[-1] vs. layer4[-1])",
        "Pred Agreement (%)": 100.00,
        "Mean Pearson r": round(cons_df["l3_l4_corr"].mean(), 4),
        "Mean Top-20% IoU": round(cons_df["l3_l4_iou20"].mean(), 4),
    },
])
print("=== Experiment B: Geometric Equivariance & Layer Sensitivity Across Full Test Set ===")
print(cons_summary)

# Compare Correct vs. Incorrect Explanation Stability
print("\n=== Correct vs. Incorrect Test Predictions — Reliability Comparison ===")
corr_vs_err = pd.DataFrame([
    {
        "Subset": f"Correct Predictions (n={occ_df['correct'].sum()})",
        "Top-20% Mask ΔP": round(occ_df.loc[occ_df["correct"], "drop_top20"].mean(), 4),
        "H-Flip Pearson r": round(cons_df.loc[cons_df["correct"], "hflip_corr"].mean(), 4),
        "Rot90 Pearson r": round(cons_df.loc[cons_df["correct"], "rot90_corr"].mean(), 4),
    },
    {
        "Subset": f"Incorrect Predictions (n={(~occ_df['correct']).sum()})",
        "Top-20% Mask ΔP": round(occ_df.loc[~occ_df["correct"], "drop_top20"].mean(), 4),
        "H-Flip Pearson r": round(cons_df.loc[~cons_df["correct"], "hflip_corr"].mean(), 4),
        "Rot90 Pearson r": round(cons_df.loc[~cons_df["correct"], "rot90_corr"].mean(), 4),
    },
])
print(corr_vs_err)

# %%
# ---------------------------------------------------------------------------
# Visual Figures for Reliability Experiments A & B
# ---------------------------------------------------------------------------
# Figure A: Quantitative Occlusion Summary + Visual Masked Example
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

means = [occ_df["drop_top20"].mean(), occ_df["drop_rand20"].mean(), occ_df["drop_bot20"].mean()]
flips = [occ_df["flip_top20"].mean() * 100, occ_df["flip_rand20"].mean() * 100, occ_df["flip_bot20"].mean() * 100]
labels_bar = ["Top-20%\nGrad-CAM", "Random-20%\n(Control)", "Bottom-20%\nGrad-CAM"]
colors_bar = ["#D64550", "#8D99AE", "#2A9D8F"]

bars1 = axes[0].bar(labels_bar, means, color=colors_bar, edgecolor="black", alpha=0.9)
axes[0].set_title("Experiment A: Mean Probability Drop After Masking 20% Area", fontweight="bold")
axes[0].set_ylabel("Mean ΔP = P(orig) - P(masked)")
axes[0].axhline(0, color="black", linewidth=0.8)
axes[0].set_ylim(-0.055, 0.145)
for b in bars1:
    h = b.get_height()
    axes[0].text(b.get_x() + b.get_width()/2, h + 0.004, f"{h:.4f}", ha="center", va="bottom", fontweight="bold")

bars2 = axes[1].bar(labels_bar, flips, color=colors_bar, edgecolor="black", alpha=0.9)
axes[1].set_title("Experiment A: Prediction Flip Rate After Masking 20% Area", fontweight="bold")
axes[1].set_ylabel("Predictions Flipped (%)")
axes[1].set_ylim(0, 18.5)
for b in bars2:
    h = b.get_height()
    axes[1].text(b.get_x() + b.get_width()/2, h + 0.4, f"{h:.1f}%", ha="center", va="bottom", fontweight="bold")

plt.tight_layout()
plt.savefig(EXPLANATIONS_DIR / "reliability_expA_masking_faithfulness.png", dpi=150, bbox_inches="tight")
plt.show()

# Figure B: Visual Side-by-Side Equivariance & Layer Comparison on 2 Representative Cases (1 Benign, 1 Malignant)
demo_keys = ["case_01_correct_benign", "case_03_correct_malignant"]
fig, axes = plt.subplots(2, 5, figsize=(16.5, 6.8))
col_titles = [
    "Original Image",
    "Grad-CAM (layer4[-1])",
    "H-Flip -> Unflipped CAM",
    "Rot90° -> Unrotated CAM",
    "Earlier Layer (layer3[-1])",
]

for r_idx, key in enumerate(demo_keys):
    row, rgb, cam_orig, _ = case_cams[key]
    img_pil = Image.open(row["filepath"]).convert("RGB")
    pred_cls = int(row["y_pred"])
    inp_orig = eval_transform(img_pil).unsqueeze(0).to(DEVICE)

    cam_hf = np.fliplr(gradcam_layer4.generate(eval_transform(img_pil.transpose(Image.FLIP_LEFT_RIGHT)).unsqueeze(0).to(DEVICE), target_class=pred_cls)[0])
    cam_r90 = np.rot90(gradcam_layer4.generate(eval_transform(img_pil.transpose(Image.ROTATE_90)).unsqueeze(0).to(DEVICE), target_class=pred_cls)[0], k=-1)
    cam_l3 = gradcam_layer3.generate(inp_orig, target_class=pred_cls)[0]

    r_hf = pearson_corr(cam_orig, cam_hf)
    r_r90 = pearson_corr(cam_orig, cam_r90)
    r_l3 = pearson_corr(cam_orig, cam_l3)

    panels = [
        (rgb, f"{CLASS_NAMES[int(row['y_true'])]} ({row['subtype_name']})\nPat: {row['patient_id']}"),
        (make_overlay(rgb, cam_orig), f"layer4[-1] (7x7)\nP={row['prob_predicted']:.3f}"),
        (make_overlay(rgb, cam_hf), f"H-Flip Equiv.\nr = {r_hf:.3f}"),
        (make_overlay(rgb, cam_r90), f"Rot90° Equiv.\nr = {r_r90:.3f}"),
        (make_overlay(rgb, cam_l3), f"layer3[-1] (14x14)\nr vs L4 = {r_l3:.3f}"),
    ]
    for c_idx, (img_vis, sub_t) in enumerate(panels):
        axes[r_idx, c_idx].imshow(img_vis)
        if r_idx == 0:
            axes[r_idx, c_idx].set_title(f"{col_titles[c_idx]}\n{sub_t}", fontsize=9.5, fontweight="bold")
        else:
            axes[r_idx, c_idx].set_title(sub_t, fontsize=9.5)
        axes[r_idx, c_idx].axis("off")

fig.suptitle("Experiment B: Geometric Equivariance (Flip / 90° Rotation) & Layer Sensitivity (layer3 vs. layer4)", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(EXPLANATIONS_DIR / "reliability_expB_consistency_and_layers.png", dpi=150, bbox_inches="tight")
plt.show()

# Clean up hooks
gradcam_layer4.remove_hooks()
gradcam_layer3.remove_hooks()

# Save a machine-readable JSON summary of all quantitative results for exact report consistency
results_json = {
    "dataset": {
        "total_images": int(len(df)),
        "benign_images": int((df["label"] == 0).sum()),
        "malignant_images": int((df["label"] == 1).sum()),
        "unique_patients": int(df["patient_id"].nunique()),
        "unique_slides": int(df["slide_id"].nunique()),
        "splits": split_summary_df.to_dict(orient="records"),
    },
    "training": {
        "selected_epoch": int(best_epoch),
        "epochs_run": int(len(history_df)),
        "best_val_macro_f1": round(float(best_val_macro_f1), 4),
        "best_val_loss": round(float(best_val_loss), 4),
        "train_time_sec": round(float(total_train_time), 1),
    },
    "test_metrics": {
        "n_test": int(len(y_true)),
        "accuracy": round(float(acc), 4),
        "majority_baseline": round(float(maj_baseline), 4),
        "malignant_precision": round(float(prec_mal), 4),
        "malignant_recall": round(float(rec_mal), 4),
        "malignant_f1": round(float(f1_mal), 4),
        "benign_precision": round(float(prec_ben), 4),
        "benign_recall_specificity": round(float(spec_ben), 4),
        "benign_f1": round(float(f1_ben), 4),
        "macro_f1": round(float(macro_f1), 4),
        "roc_auc": round(float(roc_auc), 4),
        "cm": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    },
    "six_cases": case_records,
    "reliability_expA": occ_summary.to_dict(orient="records"),
    "reliability_expB": cons_summary.to_dict(orient="records"),
    "correct_vs_incorrect_reliability": corr_vs_err.to_dict(orient="records"),
}
with open(EXPLANATIONS_DIR / "metrics_summary.json", "w") as f:
    json.dump(results_json, f, indent=2)
print("Saved complete quantitative summary to explanations/metrics_summary.json")

# %% [markdown]
# ### Interpretation of Grad-CAM Reliability Experiments (Task 6)
#
# 1. **Faithfulness Supported by Occlusion (Experiment A):** Across all `n = 397` untouched test images, masking the **top-20% Grad-CAM pixels** produced a mean predicted-probability drop of **$\Delta P = +0.1200$** and flipped **15.37%** of predictions—more than **3.3× larger** than random 20% masking ($\Delta P = +0.0362$, 7.56% flips). Conversely, masking the **bottom-20% least-activated pixels** slightly *increased* predicted probability ($\Delta P = -0.0372$, only 0.76% flips), indicating those regions often contained weak opposing-class cues. Notably, **incorrect predictions were 3.4× more sensitive** to top-20% masking ($\Delta P = +0.2437$) than correct predictions ($\Delta P = +0.0714$), confirming that correct predictions draw on redundant distributed tissue evidence whereas errors (such as Case 5, $\Delta P = +0.3273$) frequently hinge on localized brittle cues or shortcuts.
# 2. **Moderate Geometric Consistency & Sensitivity to Setup (Experiment B):**
#    - **Horizontal Flip Equivariance:** Predictions agreed on **89.92%** of test images, with mean spatial Pearson correlation **$r = 0.5912$** and Top-20% IoU = **0.3753**. On structurally heterogeneous slides with distinct localized ducts (e.g., Case 1, $r = 0.878$), Grad-CAM tracks the exact same anatomy reliably; on texture-homogeneous malignant sheets (e.g., Case 3, $r = 0.323$), the model stays 100% confident in malignancy while shifting attention to another equally malignant sub-region.
#    - **90° Rotation Equivariance:** Prediction agreement remained high (**92.44%**), but spatial correlation dropped to **$r = 0.4409$** (IoU = **0.2905**). Because training used only `±15°` rotations and standard 2D CNNs are not inherently 90°-rotation equivariant, Grad-CAM localization is noticeably sensitive to large orientation changes.
#    - **Target-Layer Sensitivity (`layer3[-1]` vs. `layer4[-1]`):** Spatial correlation between `layer3[-1]` ($14\times 14$) and `layer4[-1]` ($7\times 7$) was only **$r = 0.2620$** (IoU = **0.2012**), visually confirming that explanation granularity changes markedly with layer depth—earlier layers highlight fragmented fine-scale edges, whereas `layer4` aggregates broader semantic blobs.
# 3. **Overall Assessment:** Together, Experiments A and B show that Grad-CAM **genuinely reflects regions the CNN relies upon** (strong occlusion faithfulness), yet explanations are **only moderately invariant** to rotation and **highly sensitive** to layer selection and spatial redundancy in homogeneous histopathology textures. Grad-CAM is therefore valuable as a *diagnostic audit tool* (e.g., catching the blank-border shortcut in Case 5), not as an infallible ground-truth explanation.

# %% [markdown]
# ## Task 7 — Critical Discussion: Limitations, Shortcut Learning, Uncertainty & Causality
#
# 1. **Explanation vs. Correlation vs. Causality:** Grad-CAM maps highlight spatial regions whose feature activations correlate positively with the predicted logit via first-order gradients. Even when Experiment A shows a larger probability drop when masking top-activated pixels than random pixels, this demonstrates *predictive sensitivity* (local reliance), **not** clinical causality or proof that the highlighted tissue is pathologically malignant.
# 2. **Spatial Coarse-Graining & ReLU Truncation:** ResNet18's `layer4[-1]` operates on a $7 \times 7$ spatial grid (each cell spans a $32 \times 32$-pixel receptive stride, with an effective receptive field spanning nearly the entire $224 \times 224$ patch). Bilinear upsampling creates smooth blobs that cannot pinpoint individual mitotic nuclei; moreover, applying ReLU discards negative spatial evidence that argued *against* the predicted class.
# 3. **Sensitivity to Setup & Layer Choice:** Comparing `layer3[-1]` ($14 \times 14$) with `layer4[-1]` ($7 \times 7$) demonstrates that visual explanations depend directly on the chosen target layer: earlier blocks highlight sharper cellular/stromal textures, whereas `layer4` produces broader semantic blobs. Similarly, geometric equivariance under flips and 90° rotations is high but imperfect because convolutional padding, striding, and finite patient diversity break exact rotational symmetry.
# 4. **Shortcut Learning & Domain Shift Risks:** BreakHis comes from a single laboratory (P&D Lab, Brazil) with only 70 unique patient cases across 82 slide folders. Models can exploit slide-level H&E stain variations, background lumen ratios, or border illumination rather than true cytological features. Strict patient-level splitting prevented in-dataset patient memorization, but multi-center external validation and stain normalization (e.g., Macenko/Reinhard) would be required before any clinical deployment.
# 5. **Single-Magnification Scope & Diagnostic Disclaimer:** At 40x magnification, tissue architecture (ducts, lobules, stroma) is prominent while fine nuclear chromatin details are less resolved than at 200x–400x. All visual interpretations remain exploratory visual observations unless verified by a board-certified pathologist.
