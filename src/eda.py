# FIX 1: Reproducibility seeds
import random
import numpy as np
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")  # FIX M5: non-interactive backend (no GUI blocking)
import matplotlib.pyplot as plt
import cv2

df = pd.read_csv("data/potato_dataset.csv")

categories = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy"
]

# ==========================
# Count Plot
# ==========================

sns.set_style("whitegrid")

fig, ax = plt.subplots(figsize=(8, 6))

sns.countplot(
    data=df,
    x="label",
    hue="label",
    palette="viridis",
    legend=False,
    ax=ax
)

ax.set_title("Distribution Types", fontsize=14, fontweight="bold")
ax.set_xlabel("Disease Type", fontsize=12)
ax.set_ylabel("Count", fontsize=12)

for p in ax.patches:
    ax.annotate(
        f"{int(p.get_height())}",
        (p.get_x() + p.get_width()/2., p.get_height()),
        ha="center",
        va="bottom",
        fontsize=11,
        color="black",
        xytext=(0,5),
        textcoords="offset points"
    )

plt.tight_layout()

plt.savefig("results/class_distribution.png")

# plt.show() removed — FIX M5: plt.show() blocks non-interactive servers

# ==========================
# Pie Chart
# ==========================

label_counts = df["label"].value_counts()

fig, ax = plt.subplots(figsize=(8, 6))

colors = sns.color_palette(
    "viridis",
    len(label_counts)
)

ax.pie(
    label_counts,
    labels=label_counts.index,
    autopct="%1.1f%%",
    startangle=140,
    colors=colors,
    textprops={
        "fontsize":12,
        "weight":"bold"
    },
    wedgeprops={
        "edgecolor":"black",
        "linewidth":1
    }
)

ax.set_title(
    "Distribution Types - Pie Chart",
    fontsize=14,
    fontweight="bold"
)

plt.savefig("results/class_distribution_pie.png")

# plt.show() removed — FIX M5

# ==========================
# Sample Images
# ==========================

num_images = 5

plt.figure(figsize=(15,12))

for i, category in enumerate(categories):

    category_images = df[
        df["label"] == category
    ]["image_path"].iloc[:num_images]

    for j, img_path in enumerate(category_images):

        img = cv2.imread(img_path)
        img = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )

        plt.subplot(
            len(categories),
            num_images,
            i * num_images + j + 1
        )

        plt.imshow(img)
        plt.axis("off")
        plt.title(category)

plt.tight_layout()

plt.savefig("results/sample_images.png")

# plt.show() removed — FIX M5

print("EDA completed successfully.")