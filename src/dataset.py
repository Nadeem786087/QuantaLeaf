# FIX 1: Reproducibility seeds
import random
import numpy as np
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

import pandas as pd
import os

base_path = "archive (4)"

categories = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy"
]

image_paths = []
labels = []

for category in categories:
    category_path = os.path.join(base_path, category)

    for image_name in os.listdir(category_path):
        image_path = os.path.join(category_path, image_name)

        image_paths.append(image_path)
        labels.append(category)

df = pd.DataFrame({
    "image_path": image_paths,
    "label": labels
})

print(df.head())
print("\nShape:", df.shape)
print("\nDuplicates:", df.duplicated().sum())
print("\nMissing values:\n", df.isnull().sum())
print("\nClasses:\n", df["label"].value_counts())

os.makedirs("data", exist_ok=True)
df.to_csv("data/potato_dataset.csv", index=False)

print("\nDataset saved successfully.")