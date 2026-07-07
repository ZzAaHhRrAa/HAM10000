import os
import logging
import torch
import mlflow

# ── Logging setup ──────────────────────────────────────────────────────

def setup_logging(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(log_dir, "training.log")),
            logging.StreamHandler()   # also prints to terminal
        ]
    )
    return logging.getLogger(__name__)


# ── Checkpointing ──────────────────────────────────────────────────────

def save_checkpoint(state, checkpoint_dir, filename="best_model.pth"):
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, filename)
    torch.save(state, path)

def load_checkpoint(path, model, optimizer):
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint["epoch"], checkpoint["best_val_loss"]


# ── Early Stopping ─────────────────────────────────────────────────────

class EarlyStopping:
    def __init__(self, patience=3):
        self.patience = patience
        self.counter = 0
        self.best_loss = None
        self.should_stop = False

    def step(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss

        elif val_loss < self.best_loss:
            # Improvement — reset counter, update best
            self.best_loss = val_loss
            self.counter = 0           

        else:
            # No improvement
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True