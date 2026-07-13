import time
import yaml
import torch
import torch.nn as nn
import numpy as np
import mlflow

from src.dataset import get_dataloaders
from src.transforms import get_train_transform, get_val_transform
from src.model import get_model
from src.engine import train_one_epoch, validate
from src.utils import EarlyStopping, save_checkpoint, setup_logging


def compute_class_weights(train_loader, num_classes, device):
    """
    Inverse-frequency class weights computed from the TRAINING set only.
    HAM10000 is heavily imbalanced (nv ~67%, df/vasc <2% combined) —
    without this, a model can score high accuracy by mostly predicting
    the majority class while being clinically useless.
    """
    labels = train_loader.dataset.df["label"].values
    counts = np.bincount(labels, minlength=num_classes)
    counts = np.maximum(counts, 1)  # avoid div-by-zero for any empty class
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train():
    # ── 1. Load config ─────────────────────────────────────────────
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # ── 2. Setup ───────────────────────────────────────────────────
    logger = setup_logging(config["paths"]["log_dir"])
    device = torch.device(config["system"]["device"])
    torch.manual_seed(config["system"]["seed"])

    logger.info("Starting training...")
    logger.info(f"Device: {device}")

    # ── 3. Data ────────────────────────────────────────────────────
    image_size = config["data"]["image_size"]
    train_transform = get_train_transform(image_size)
    val_transform = get_val_transform(image_size)

    train_loader, val_loader, test_loader = get_dataloaders(
        config, train_transform, val_transform
    )

    # ── 4. Model, loss, optimizer ──────────────────────────────────
    model = get_model(config).to(device)

    class_weights = compute_class_weights(
        train_loader, config["data"]["num_classes"], device
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=float(config["training"]["learning_rate"])
    )

    # ── 5. Early stopping ──────────────────────────────────────────
    early_stopping = EarlyStopping(patience=5)
    best_val_loss = float("inf")

    # ── 6. MLflow run ──────────────────────────────────────────────
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("HAM10000_Classification")

    with mlflow.start_run():
        mlflow.log_param("learning_rate", config["training"]["learning_rate"])
        mlflow.log_param("batch_size",    config["data"]["batch_size"])
        mlflow.log_param("image_size",    config["data"]["image_size"])
        mlflow.log_param("architecture",  config["model"]["architecture"])
        mlflow.log_param("freeze_backbone", config["model"]["freeze_backbone"])
        mlflow.log_param("unfreeze_blocks", config["model"]["unfreeze_blocks"])

        total_epochs = config["training"]["epochs"]

        # ── 7. Epoch loop ──────────────────────────────────────────
        for epoch in range(total_epochs):
            logger.info(f"Epoch {epoch+1}/{total_epochs}")
            epoch_start = time.time()

            train_loss, train_acc = train_one_epoch(
                model, train_loader, optimizer, criterion, device
            )

            val_loss, val_acc = validate(
                model, val_loader, criterion, device
            )

            epoch_time = time.time() - epoch_start

            logger.info(f"  Train loss: {train_loss:.4f} | Train acc: {train_acc:.4f}")
            logger.info(f"  Val   loss: {val_loss:.4f} | Val   acc: {val_acc:.4f}")
            logger.info(f"  Epoch time: {epoch_time:.1f}s")

            if epoch == 0:
                projected_total = epoch_time * total_epochs
                logger.info(
                    f"[TIMING] First epoch took {epoch_time:.1f}s. "
                    f"At this rate, {total_epochs} epochs would take "
                    f"~{projected_total/60:.1f} minutes "
                    f"(~{projected_total/3600:.2f} hours). "
                    f"Early stopping may cut this shorter."
                )

            # Log metrics to MLflow
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("train_acc",  train_acc,  step=epoch)
            mlflow.log_metric("val_loss",   val_loss,   step=epoch)
            mlflow.log_metric("val_acc",    val_acc,    step=epoch)
            mlflow.log_metric("epoch_time_sec", epoch_time, step=epoch)

            # ── 8. Checkpoint if best model ────────────────────────
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    state={
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_val_loss": best_val_loss
                    },
                    checkpoint_dir=config["paths"]["checkpoint_dir"]
                )
                logger.info(f"[SAVED] New best model saved (val_loss: {val_loss:.4f})")

            # ── 9. Early stopping ──────────────────────────────────
            early_stopping.step(val_loss)
            if early_stopping.should_stop:
                logger.info("[EARLY STOP] Early stopping triggered.")
                break

    logger.info("Training complete.")


if __name__ == "__main__":
    train()

