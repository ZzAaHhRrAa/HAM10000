"""
transforms.py — Albumentations pipelines for HAM10000.

image_size is read from config (data.image_size) rather than hardcoded,
so it's a single knob to trade off speed vs. accuracy if CPU training
runs long. Resize is applied first in both pipelines since source images
are natively 600x450, not pre-sized like EuroSAT's 64x64 tiles.
"""

import albumentations as A


def get_train_transform(image_size):
    return A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.05,
            scale_limit=0.1,
            rotate_limit=20,
            p=0.5
        ),
        A.RandomBrightnessContrast(p=0.3),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])


def get_val_transform(image_size):
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])