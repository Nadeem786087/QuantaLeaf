# FIX 1: Reproducibility seeds
import random
SEED = 42
random.seed(SEED)

import os
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True


# ==========================
# Dataset Class
# ==========================

class PotatoDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe
        self.transform = transform

        self.label_map = {
            "Potato___Early_blight": 0,
            "Potato___Late_blight": 1,
            "Potato___healthy": 2
        }

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        img_path = self.df.iloc[idx]["image_path"]
        label = self.label_map[
            self.df.iloc[idx]["label"]
        ]

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


# ==========================
# Load CSV Files
# ==========================

train_df = pd.read_csv(
    "data/train_balanced.csv"
)

val_df = pd.read_csv(
    "data/validation.csv"
)

print("Train Samples:", len(train_df))
print("Validation Samples:", len(val_df))


# ==========================
# Image Transformations
# ==========================

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================
# Datasets
# ==========================

train_dataset = PotatoDataset(
    train_df,
    transform=train_transform
)

val_dataset = PotatoDataset(
    val_df,
    transform=val_transform
)


# ==========================
# DataLoaders
# ==========================

# FIX M6: Use val_transform (no augmentation) for deterministic feature extraction.
# Feature extraction should be deterministic — augmentations belong only in training,
# not in the feature generation pipeline for downstream ML models.
train_dataset = PotatoDataset(train_df, transform=val_transform)
val_dataset   = PotatoDataset(val_df,   transform=val_transform)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=False,
    worker_init_fn=lambda wid: np.random.seed(SEED + wid)
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,
    worker_init_fn=lambda wid: np.random.seed(SEED + wid)
)


# ==========================
# Device
# ==========================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Using Device:", device)


# ==========================
# ResNet50 Feature Extractor
# ==========================

weights = models.ResNet50_Weights.DEFAULT

feature_extractor = models.resnet50(
    weights=weights
)

feature_extractor.fc = nn.Identity()

feature_extractor = feature_extractor.to(device)
feature_extractor.eval()


# ==========================
# Feature Extraction Function
# ==========================

def extract_features(loader):

    features = []
    labels = []

    with torch.no_grad():

        for images, lbls in tqdm(loader):

            images = images.to(device)

            outputs = feature_extractor(images)

            features.append(
                outputs.cpu().numpy()
            )

            labels.append(
                lbls.numpy()
            )

    features = np.vstack(features)
    labels = np.concatenate(labels)

    return features, labels


# ==========================
# Extract Features
# ==========================

print("\nExtracting Train Features...")
X_train, y_train = extract_features(
    train_loader
)

print("\nExtracting Validation Features...")
X_val, y_val = extract_features(
    val_loader
)


# ==========================
# Shapes
# ==========================

print("\nTrain Features Shape:",
      X_train.shape)

print("Validation Features Shape:",
      X_val.shape)


# ==========================
# Save Features
# ==========================

os.makedirs(
    "features",
    exist_ok=True
)

np.save(
    "features/X_train.npy",
    X_train
)

np.save(
    "features/y_train.npy",
    y_train
)

np.save(
    "features/X_val.npy",
    X_val
)

np.save(
    "features/y_val.npy",
    y_val
)

print("\nFeatures Saved Successfully")