import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("data/potato_dataset.csv")

# Label mapping
label_list = sorted(df["label"].unique())

label_to_idx = {
    lbl: idx
    for idx, lbl in enumerate(label_list)
}

print("Label Mapping:")
print(label_to_idx)

# Train-validation split
train_df, val_df = train_test_split(
    df,
    test_size=0.20,
    stratify=df["label"],
    random_state=42
)

print("\nBefore Balancing")
print(train_df["label"].value_counts())

# Find largest class size
max_samples = train_df["label"].value_counts().max()

# Oversample minority classes
balanced_train_df = pd.concat(
    [
        group.sample(
            n=max_samples,
            replace=True,
            random_state=42
        )
        for _, group in train_df.groupby("label")
    ],
    ignore_index=True
)

print("\nAfter Balancing")
print(balanced_train_df["label"].value_counts())

print("\nTraining Samples:", len(balanced_train_df))
print("Validation Samples:", len(val_df))

# Save CSV files
balanced_train_df.to_csv(
    "data/train_balanced.csv",
    index=False
)

val_df.to_csv(
    "data/validation.csv",
    index=False
)

print("\nFiles Saved:")
print("data/train_balanced.csv")
print("data/validation.csv")