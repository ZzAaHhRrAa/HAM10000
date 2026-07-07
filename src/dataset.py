import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision
import numpy as np
from sklearn.model_selection import train_test_split


# ── Part 1: Your Dataset class (already written) ──────────────────────

class EuroSATDataset(Dataset):
    def __init__(self, root, transform=None):
        self.base_dataset = torchvision.datasets.EuroSAT(root=root, download=False)
        self.transform = transform

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        image, label = self.base_dataset[idx]
        image = np.array(image)

        if self.transform:
            image = self.transform(image=image)["image"]

        image = torch.from_numpy(image).permute(2, 0, 1).float()
        return image, label


# ── Part 2: The function that splits and returns DataLoaders ──────────

def get_dataloaders(root, train_transform, val_transform, batch_size=32, seed=42):

    # Load full dataset just to get indices and labels for splitting
    full_dataset = torchvision.datasets.EuroSAT(root=root, download=False)
    indices = list(range(len(full_dataset)))
    labels = full_dataset.targets

    # Your split code goes here — paste it in, indented inside the function
    train_val_indices, test_indices, train_val_labels, _ = train_test_split(
        indices, labels,
        test_size=0.15,
        stratify=labels,
        random_state=seed
    )
    train_indices, val_indices = train_test_split(
        train_val_indices,
        test_size=0.1765,
        stratify=train_val_labels,
        random_state=seed
    )

    # Create one Dataset per split, each with its own transform
    train_dataset = Subset(EuroSATDataset(root=root, transform=train_transform), train_indices)
    val_dataset   = Subset(EuroSATDataset(root=root, transform=val_transform),   val_indices)
    test_dataset  = Subset(EuroSATDataset(root=root, transform=val_transform),            test_indices)

    # Wrap in DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader