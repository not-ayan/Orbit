"""
Model training engine with early stopping, validation tracking, and checkpointing.
"""

from typing import Any, Dict, Optional, Tuple, Union
from pathlib import Path
import json
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def set_seed(seed: int = 42) -> None:
    """Sets random seeds across random, numpy, and torch for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop


class ModelTrainer:
    """
    Standardized trainer for ORBIT reconstruction models.
    """

    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        patience: int = 5,
        device: Optional[str] = None,
        checkpoint_dir: Union[str, Path] = "results/checkpoints",
        no_val_policy: str = "terminal",
    ):
        if no_val_policy not in ("terminal", "train_loss"):
            raise ValueError(f"Unsupported no_val_policy '{no_val_policy}'. Expected 'terminal' or 'train_loss'.")
        self.no_val_policy = no_val_policy
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable_params:
            trainable_params = list(self.model.parameters())[:1]
        self.optimizer = torch.optim.Adam(
            trainable_params, lr=learning_rate, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=2
        )
        self.criterion = nn.MSELoss()
        self.early_stopping = EarlyStopping(patience=patience)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.history: Dict[str, object] = {
            "train_loss": [],
            "val_loss": [],
            "lr": [],
            "checkpoint_policy": None,
            "selected_epoch": None,
        }
        self.best_val_loss = float("inf")
        self.best_model_path = self.checkpoint_dir / "best_model.pt"
        self.terminal_model_path = self.checkpoint_dir / "terminal_model.pt"

    def train_epoch(self, dataloader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = len(dataloader)

        for batch_x, _ in dataloader:
            batch_x = batch_x.to(self.device)
            self.optimizer.zero_grad()
            recon_x = self.model(batch_x)
            loss = self.criterion(recon_x, batch_x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()
            total_loss += loss.item()

        return total_loss / max(1, num_batches)

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> float:
        self.model.eval()
        total_loss = 0.0
        num_batches = len(dataloader)

        for batch_x, _ in dataloader:
            batch_x = batch_x.to(self.device)
            recon_x = self.model(batch_x)
            loss = self.criterion(recon_x, batch_x)
            total_loss += loss.item()

        return total_loss / max(1, num_batches)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 20,
        restore_best: bool = True,
    ) -> Dict[str, Any]:
        """
        Full training loop with optional validation tracking and early stopping.

        When ``val_loader`` is provided, learning-rate scheduling, early stopping,
        and checkpoint selection strictly track ``val_loss``.
        When ``val_loader`` is ``None`` and ``no_val_policy == 'terminal'``,
        optimization runs for fixed ``epochs`` without training-loss-driven LR
        decay or checkpoint selection, persisting terminal weights to ``terminal_model.pt``.
        """
        initial_policy = "val_loss" if val_loader is not None else self.no_val_policy
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "lr": [],
            "checkpoint_policy": initial_policy,
            "selected_epoch": None,
        }
        self.best_val_loss = float("inf")
        self.early_stopping.counter = 0
        self.early_stopping.best_loss = float("inf")
        self.early_stopping.early_stop = False
        selected_ckpt_path: Optional[Path] = None

        print(f"Training on device: {self.device} | Total Epochs: {epochs} | Policy: {initial_policy}")

        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader)
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.history["train_loss"].append(train_loss)
            self.history["lr"].append(current_lr)

            if val_loader is not None:
                val_loss = self.evaluate(val_loader)
                self.history["val_loss"].append(val_loss)
                self.scheduler.step(val_loss)
                is_best = val_loss < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_loss
                save_checkpoint = is_best
                target_ckpt_path = self.best_model_path
                checkpoint_loss = val_loss
                checkpoint_policy = "val_loss"
                marker = "*" if is_best else " "
            elif self.no_val_policy == "terminal":
                val_loss = None
                save_checkpoint = epoch == epochs
                target_ckpt_path = self.terminal_model_path
                checkpoint_loss = train_loss
                checkpoint_policy = "terminal"
                marker = "T" if save_checkpoint else " "
            else:
                val_loss = None
                self.scheduler.step(train_loss)
                is_best = train_loss < self.best_val_loss
                if is_best:
                    self.best_val_loss = train_loss
                save_checkpoint = is_best
                target_ckpt_path = self.best_model_path
                checkpoint_loss = train_loss
                checkpoint_policy = "train_loss"
                marker = "*" if is_best else " "

            if save_checkpoint:
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "val_loss": val_loss,
                        "train_loss": train_loss,
                        "checkpoint_loss": checkpoint_loss,
                        "checkpoint_policy": checkpoint_policy,
                    },
                    target_ckpt_path,
                )
                selected_ckpt_path = target_ckpt_path

            val_str = f"Val MSE: {val_loss:.6f}" if val_loss is not None else "No Val"
            print(
                f"Epoch {epoch:02d}/{epochs:02d} {marker} | Train MSE: {train_loss:.6f} | {val_str} | LR: {current_lr:.2e}"
            )

            if val_loader is not None and self.early_stopping(val_loss):
                print(f"Early stopping triggered at epoch {epoch}")
                break

        # Load selected model weights from this fit run (best validation checkpoint or terminal checkpoint)
        if restore_best and selected_ckpt_path is not None and selected_ckpt_path.exists():
            checkpoint = torch.load(selected_ckpt_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            policy_used = checkpoint.get("checkpoint_policy", initial_policy)
            self.history["checkpoint_policy"] = policy_used
            self.history["selected_epoch"] = checkpoint["epoch"]
            logged_loss = checkpoint.get("checkpoint_loss", checkpoint.get("val_loss", checkpoint.get("train_loss", 0.0)))
            print(
                f"Loaded checkpoint ({policy_used}) from epoch {checkpoint['epoch']} "
                f"with Loss: {float(logged_loss):.6f}"
            )

        # Save training history after selected_epoch is finalized
        with open(self.checkpoint_dir / "training_history.json", "w") as f:
            json.dump(self.history, f, indent=2)

        return self.history


__all__ = [
    "set_seed",
    "EarlyStopping",
    "ModelTrainer",
]

