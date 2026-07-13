"""
optuna_search.py — Hyperparameter search over learning rate and batch size.
...
"""

import os
import yaml
import torch
import torch.nn as nn
import numpy as np
import optuna
import mlflow

from src.dataset import get_dataloaders
from src.transforms import get_train_transform, get_val_transform
from src.model import get_model
from src.engine import train_one_epoch, validate
from src.utils import setup_logging

with open("configs/config.yaml", "r") as f:
    BASE_CONFIG = yaml.safe_load(f)

MAX_EPOCHS_PER_TRIAL = BASE_CONFIG["training"]["optuna_max_epochs"]
WARMUP_STEPS = BASE_CONFIG["training"]["optuna_warmup_steps"]

logger = setup_logging(BASE_CONFIG["paths"]["log_dir"])


def compute_class_weights(train_loader, num_classes, device):
    labels = train_loader.dataset.df["label"].values
    counts = np.bincount(labels, minlength=num_classes)
    counts = np.maximum(counts, 1)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def objective(trial):
    cfg = {k: dict(v) if isinstance(v, dict) else v for k, v in BASE_CONFIG.items()}

    lr = trial.suggest_float(
        "learning_rate",
        cfg["training"]["lr_min"],
        cfg["training"]["lr_max"],
        log=True,
    )
    batch_size = trial.suggest_categorical(
        "batch_size", cfg["training"]["batch_sizes"]
    )

    cfg["training"]["learning_rate"] = lr
    cfg["data"]["batch_size"] = batch_size

    device = torch.device(cfg["system"]["device"])
    torch.manual_seed(cfg["system"]["seed"])

    image_size = cfg["data"]["image_size"]
    train_transform = get_train_transform(image_size)
    val_transform = get_val_transform(image_size)
    train_loader, val_loader, _ = get_dataloaders(cfg, train_transform, val_transform)

    model = get_model(cfg).to(device)
    class_weights = compute_class_weights(train_loader, cfg["data"]["num_classes"], device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )

    best_val_loss = float("inf")

    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
        mlflow.log_param("learning_rate", lr)
        mlflow.log_param("batch_size", batch_size)

        for epoch in range(MAX_EPOCHS_PER_TRIAL):
            train_loss, train_acc = train_one_epoch(
                model, train_loader, optimizer, criterion, device
            )
            val_loss, val_acc = validate(model, val_loader, criterion, device)

            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("train_acc", train_acc, step=epoch)
            mlflow.log_metric("val_loss", val_loss, step=epoch)
            mlflow.log_metric("val_acc", val_acc, step=epoch)

            best_val_loss = min(best_val_loss, val_loss)

            trial.report(val_loss, epoch)
            if trial.should_prune():
                logger.info(f"[OPTUNA] Trial {trial.number} pruned at epoch {epoch+1}")
                raise optuna.TrialPruned()

        mlflow.log_metric("best_val_loss", best_val_loss)

    del model
    torch.cuda.empty_cache()

    return best_val_loss


def run_search():
    mlflow_db_path = os.path.abspath("mlflow.db").replace("\\", "/")
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db_path}")
    mlflow.set_experiment(BASE_CONFIG["paths"]["optuna_experiment_name"])

    study = optuna.create_study(
        direction="minimize",
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=WARMUP_STEPS),
        storage=f"sqlite:///{BASE_CONFIG['paths']['optuna_db']}",
        study_name=BASE_CONFIG["paths"]["optuna_study_name"],
        load_if_exists=True,
    )

    n_trials = BASE_CONFIG["training"]["n_trials"]
    logger.info(f"Starting Optuna search: {n_trials} trials, "
                f"{MAX_EPOCHS_PER_TRIAL} epochs max per trial")

    with mlflow.start_run(run_name="optuna_parent_run"):
        study.optimize(objective, n_trials=n_trials)

    logger.info(f"[OPTUNA] Best trial: {study.best_trial.number}")
    logger.info(f"[OPTUNA] Best val_loss: {study.best_value:.4f}")
    logger.info(f"[OPTUNA] Best params: {study.best_params}")

    return study


if __name__ == "__main__":
    run_search()