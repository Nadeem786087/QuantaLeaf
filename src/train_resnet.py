"""
train_resnet.py
---------------
Fine-tunes ResNet50 final layer for potato disease classification.
Saves model to models/resnet50_potato.pth
FIX 1: Random seeds added
FIX 5: Training history saved to results/training/training_history.json
"""

# FIX 1: Reproducibility seeds
import random
SEED = 42
random.seed(SEED)

import os
import time
import json
import numpy as np
np.random.seed(SEED)
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

os.makedirs("models", exist_ok=True)
os.makedirs("results/training", exist_ok=True)

CLASS_NAMES  = ["Potato___Early_blight",
                "Potato___Late_blight",
                "Potato___healthy"]
CLASS_LABELS = ["Early Blight", "Late Blight", "Healthy"]
LABEL_MAP    = {c: i for i, c in enumerate(CLASS_NAMES)}

# ─────────────────────────────────────────────
# 1. Dataset
# ─────────────────────────────────────────────

class PotatoDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df        = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        img   = Image.open(row["image_path"]).convert("RGB")
        label = LABEL_MAP[row["label"]]
        if self.transform:
            img = self.transform(img)
        return img, label

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

train_df = pd.read_csv("data/train_balanced.csv")
val_df   = pd.read_csv("data/validation.csv")

train_ds = PotatoDataset(train_df, train_transform)
val_ds   = PotatoDataset(val_df,   val_transform)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,
                          num_workers=0, worker_init_fn=lambda wid: np.random.seed(SEED + wid))
val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=0)

print("=" * 55)
print("   RESNET50 FINE-TUNING")
print("=" * 55)
print(f"\nTrain: {len(train_ds)} | Val: {len(val_ds)}")
print("Device: CPU")

# ─────────────────────────────────────────────
# 2. Model — Freeze backbone, train only FC
# ─────────────────────────────────────────────

device = torch.device("cpu")

model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

# Freeze all layers
for param in model.parameters():
    param.requires_grad = False

# Only train the final classifier
model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(2048, 256),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(256, 3)
)

model = model.to(device)

# Count trainable params
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable parameters: {trainable:,}")

# ─────────────────────────────────────────────
# 3. Training
# ─────────────────────────────────────────────

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

EPOCHS = 8  # sufficient for frozen backbone fine-tuning

train_losses, val_losses   = [], []
train_accs,   val_accs     = [], []
best_val_acc = 0.0

print(f"\nTraining for {EPOCHS} epochs...\n")

for epoch in range(EPOCHS):
    t0 = time.time()

    # ── Train ──
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds         = outputs.argmax(dim=1)
        correct      += (preds == labels).sum().item()
        total        += images.size(0)

    train_loss = running_loss / total
    train_acc  = correct / total
    train_losses.append(train_loss)
    train_accs.append(train_acc)

    # ── Validate ──
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs  = model(images)
            loss     = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
            preds     = outputs.argmax(dim=1)
            val_correct += (preds == labels).sum().item()
            val_total   += images.size(0)

    val_loss = val_loss / val_total
    val_acc  = val_correct / val_total
    val_losses.append(val_loss)
    val_accs.append(val_acc)

    scheduler.step()
    elapsed = time.time() - t0

    print(f"  Epoch [{epoch+1:02d}/{EPOCHS}]  "
          f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.4f}  "
          f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc:.4f}  "
          f"({elapsed:.0f}s)")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "models/resnet50_potato.pth")
        print(f"    [✓] Best model saved (val acc: {best_val_acc:.4f})")

# ─────────────────────────────────────────────
# 4. Training Curves
# ─────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("ResNet50 Fine-Tuning — Training Curves",
             fontsize=13, fontweight="bold")

epochs_x = range(1, EPOCHS + 1)

axes[0].plot(epochs_x, train_losses, "b-o", label="Train Loss", linewidth=2)
axes[0].plot(epochs_x, val_losses,   "r-o", label="Val Loss",   linewidth=2)
axes[0].set_title("Loss", fontsize=11, fontweight="bold")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(alpha=0.4)

axes[1].plot(epochs_x, [a*100 for a in train_accs], "b-o", label="Train Acc", linewidth=2)
axes[1].plot(epochs_x, [a*100 for a in val_accs],   "r-o", label="Val Acc",   linewidth=2)
axes[1].set_title("Accuracy", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy (%)")
axes[1].legend()
axes[1].grid(alpha=0.4)

plt.tight_layout()
plt.savefig("results/training/training_curves.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n[✓] Saved: results/training/training_curves.png")

# FIX 5: Save training history as JSON
history = {
    "train_loss" : train_losses,
    "val_loss"   : val_losses,
    "train_acc"  : train_accs,
    "val_acc"    : val_accs,
    "epochs"     : EPOCHS,
    "best_val_acc": best_val_acc,
    "seed"       : SEED
}
with open("results/training/training_history.json", "w") as f:
    json.dump(history, f, indent=2)
print("[✓] Saved: results/training/training_history.json")

# ─────────────────────────────────────────────
# 5. Final Evaluation
# ─────────────────────────────────────────────

# Load best model
model.load_state_dict(torch.load("models/resnet50_potato.pth",
                                  map_location=device))
model.eval()

all_preds, all_labels = [], []

with torch.no_grad():
    for images, labels in val_loader:
        outputs = model(images.to(device))
        preds   = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

print("\n── Final Validation Report ──\n")
print(classification_report(all_labels, all_preds,
                             target_names=CLASS_LABELS, digits=4))

cm = confusion_matrix(all_labels, all_preds)
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_LABELS,
            yticklabels=CLASS_LABELS,
            linewidths=0.5, ax=ax)
ax.set_title("ResNet50 Fine-Tuned — Confusion Matrix",
             fontsize=12, fontweight="bold")
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
plt.tight_layout()
plt.savefig("results/training/confusion_matrix_resnet.png",
            dpi=150, bbox_inches="tight")
plt.close()
print("[✓] Saved: results/training/confusion_matrix_resnet.png")

print("\n" + "=" * 55)
print(f"   BEST VAL ACCURACY : {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
print(f"   Model saved to    : models/resnet50_potato.pth")
print("=" * 55)