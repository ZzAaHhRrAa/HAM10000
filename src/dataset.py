"""
dataset.py — HAM10000 Dataset and DataLoader construction.

Key design decisions:
1. Images live in two separate folders with no folder info in the CSV,
   so we build an image_id -> filepath lookup by scanning disk once.
2. Labels are the 7 `dx` strings, encoded alphabetically for reproducibility:
   akiec=0, bcc=1, bkl=2, df=3, mel=4, nv=5, vasc=6
3. Splitting is done at the LESION level, not the image level, because
   many lesions have multiple (near-duplicate) images. Splitting by image
   would leak the same lesion across train/val/test and inflate metrics.
4. val_size follows the config's convention: it is RELATIVE, applied to
   whatever remains after the test split is removed (matches sklearn's
   own train_test_split semantics). E.g. test_size=0.15, val_size=0.1765
   -> 0.1765 * 0.85 ≈ 0.15, giving a 70/15/15 split overall.
"""

import os
import glob
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split


CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for name, idx in CLASS_TO_IDX.items()}


def build_image_path_map(image_dirs):
    """Scan the given directories and build {image_id: full_filepath}."""
    path_map = {}
    for d in image_dirs:
        for filepath in glob.glob(os.path.join(d, "*.jpg")):
            image_id = os.path.splitext(os.path.basename(filepath))[0]
            path_map[image_id] = filepath
    return path_map


def load_metadata(csv_path, image_dirs):
    """Load metadata CSV and attach resolved filepath + integer label."""
    df = pd.read_csv(csv_path)

    path_map = build_image_path_map(image_dirs)
    df["filepath"] = df["image_id"].map(path_map)

    missing = df["filepath"].isna().sum()
    if missing > 0:
        print(f"[dataset] Warning: {missing} images listed in CSV were not "
              f"found on disk. Dropping those rows.")
        df = df.dropna(subset=["filepath"]).reset_index(drop=True)

    df["label"] = df["dx"].map(CLASS_TO_IDX)

    return df


def split_by_lesion(df, test_size, val_size, seed):
    """
    Split at the LESION level so all images of a lesion land in exactly
    one split. val_size is RELATIVE (applied after test_size is removed),
    matching config.yaml's convention.
    """
    lesion_df = df.drop_duplicates(subset="lesion_id")[["lesion_id", "dx"]]

    train_val_lesions, test_lesions = train_test_split(
        lesion_df,
        test_size=test_size,
        stratify=lesion_df["dx"],
        random_state=seed,
    )

    train_lesions, val_lesions = train_test_split(
        train_val_lesions,
        test_size=val_size,          # relative — no conversion needed
        stratify=train_val_lesions["dx"],
        random_state=seed,
    )

    train_ids = set(train_lesions["lesion_id"])
    val_ids = set(val_lesions["lesion_id"])
    test_ids = set(test_lesions["lesion_id"])

    train_df = df[df["lesion_id"].isin(train_ids)].reset_index(drop=True)
    val_df = df[df["lesion_id"].isin(val_ids)].reset_index(drop=True)
    test_df = df[df["lesion_id"].isin(test_ids)].reset_index(drop=True)

    return train_df, val_df, test_df


class HAM10000Dataset(Dataset):
    """Expects a dataframe with 'filepath' and 'label' columns."""

    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image = Image.open(row["filepath"]).convert("RGB")
        image = np.array(image)

        if self.transform:
            image = self.transform(image=image)["image"]

        image = torch.from_numpy(image).permute(2, 0, 1).float()
        label = int(row["label"])

        return image, label


def get_dataloaders(cfg, train_transform, val_transform):
    """
    Build train/val/test DataLoaders for HAM10000, driven entirely by cfg.

    Expects cfg structured like config.yaml, i.e.:
        cfg["paths"]["data_root"]
        cfg["data"]["batch_size"], cfg["data"]["test_size"], cfg["data"]["val_size"]
        cfg["system"]["seed"], cfg["system"]["num_workers"]
    """
    data_root = cfg["paths"]["data_root"]
    csv_path = os.path.join(data_root, "HAM10000_metadata.csv")
    image_dirs = [
        os.path.join(data_root, "HAM10000_images_part_1"),
        os.path.join(data_root, "HAM10000_images_part_2"),
    ]

    batch_size = cfg["data"]["batch_size"]
    test_size = cfg["data"]["test_size"]
    val_size = cfg["data"]["val_size"]
    seed = cfg["system"]["seed"]
    num_workers = cfg["system"]["num_workers"]

    df = load_metadata(csv_path, image_dirs)
    train_df, val_df, test_df = split_by_lesion(
        df, test_size=test_size, val_size=val_size, seed=seed
    )

    print(f"[dataset] Split sizes -> "
          f"train: {len(train_df)} images, "
          f"val: {len(val_df)} images, "
          f"test: {len(test_df)} images")

    train_dataset = HAM10000Dataset(train_df, transform=train_transform)
    val_dataset = HAM10000Dataset(val_df, transform=val_transform)
    test_dataset = HAM10000Dataset(test_df, transform=val_transform)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    return train_loader, val_loader, test_loader