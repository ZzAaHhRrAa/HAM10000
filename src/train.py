import yaml
import torch
import torch.nn as nn
import mlflow

from src.dataset import get_dataloaders
from src.transforms import get_train_transform, get_val_transform
from src.model import get_model
from src.engine import train_one_epoch, validate
from src.utils import EarlyStopping, save_checkpoint, setup_logging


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
    train_loader, val_loader, test_loader = get_dataloaders(
        root=config["paths"]["data_root"],
        train_transform=get_train_transform(),
        val_transform=get_val_transform(),
        batch_size=config["data"]["batch_size"],
        seed=config["system"]["seed"]
    )

    # ── 4. Model, loss, optimizer ──────────────────────────────────
    model = get_model(
        num_classes=config["data"]["num_classes"],
        unfreeze_blocks=config["model"]["unfreeze_blocks"]
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config["training"]["learning_rate"]
    )

    # ── 5. Early stopping ──────────────────────────────────────────
    early_stopping = EarlyStopping(patience=5)
    best_val_loss = float("inf")

    # ── 6. MLflow run ──────────────────────────────────────────────
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("EuroSAT_Classification")

    with mlflow.start_run():
        # Log hyperparameters once
        mlflow.log_param("learning_rate", config["training"]["learning_rate"])
        mlflow.log_param("batch_size",    config["data"]["batch_size"])
        mlflow.log_param("architecture",  config["model"]["architecture"])
        mlflow.log_param("unfreeze_blocks", config["model"]["unfreeze_blocks"])

        # ── 7. Epoch loop ──────────────────────────────────────────
        for epoch in range(config["training"]["epochs"]):
            logger.info(f"Epoch {epoch+1}/{config['training']['epochs']}")

            train_loss, train_acc = train_one_epoch(
                model, train_loader, optimizer, criterion, device
            )

            val_loss, val_acc = validate(
                model, val_loader, criterion, device
            )

            logger.info(f"  Train loss: {train_loss:.4f} | Train acc: {train_acc:.4f}")
            logger.info(f"  Val   loss: {val_loss:.4f} | Val   acc: {val_acc:.4f}")

            # Log metrics to MLflow
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("train_acc",  train_acc,  step=epoch)
            mlflow.log_metric("val_loss",   val_loss,   step=epoch)
            mlflow.log_metric("val_acc",    val_acc,    step=epoch)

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

