"""
Unit tests for ModelTrainer checkpointing, validation selection, and fixed-epoch behavior.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from orbit.training.trainer import ModelTrainer, set_seed


class _LinearAE(nn.Module):
    def __init__(self, dim: int = 4):
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def test_trainer_no_val_uses_terminal_policy_and_constant_lr(tmp_path):
    """When val_loader is None, default no_val_policy='terminal' must keep LR fixed
    and save terminal-epoch weights without writing best_model.pt on train_loss.
    """
    set_seed(42)
    x = torch.randn(16, 8, 4)
    loader = DataLoader(TensorDataset(x, torch.zeros(16)), batch_size=4, shuffle=False)

    # Plant a stale best_model.pt in checkpoint_dir to ensure no_val runs do not load it
    stale_model = _LinearAE(4)
    with torch.no_grad():
        stale_model.proj.weight.fill_(99.0)
    torch.save(
        {"epoch": 1, "model_state_dict": stale_model.state_dict(), "val_loss": 0.0},
        tmp_path / "best_model.pt",
    )

    model = _LinearAE(4)
    trainer = ModelTrainer(model, learning_rate=1e-2, checkpoint_dir=tmp_path)
    history = trainer.fit(loader, val_loader=None, epochs=5)

    assert history["checkpoint_policy"] == "terminal"
    assert history["selected_epoch"] == 5
    assert history["val_loss"] == []
    assert len(history["lr"]) == 5
    assert all(lr == history["lr"][0] for lr in history["lr"])
    assert (tmp_path / "terminal_model.pt").exists()
    # Stale weights must NOT have overwritten the trained weights
    assert not torch.allclose(model.proj.weight, torch.full_like(model.proj.weight, 99.0))


def test_trainer_with_val_restores_best_epoch_and_resets_between_fits(tmp_path):
    """With val_loader present, ModelTrainer selects best val_loss epoch and resets cleanly."""
    set_seed(7)
    x_train = torch.zeros(12, 8, 4)
    x_val = torch.ones(8, 8, 4) * 10.0  # Validation optimum differs from zero train targets
    train_loader = DataLoader(TensorDataset(x_train, torch.zeros(12)), batch_size=4)
    val_loader = DataLoader(TensorDataset(x_val, torch.zeros(8)), batch_size=4)

    model = _LinearAE(4)
    trainer = ModelTrainer(model, learning_rate=5e-2, patience=10, checkpoint_dir=tmp_path)
    history = trainer.fit(train_loader, val_loader=val_loader, epochs=5)

    assert history["checkpoint_policy"] == "val_loss"
    best_epoch = int(history["selected_epoch"])
    assert 1 <= best_epoch <= 5
    ckpt = torch.load(tmp_path / "best_model.pt", map_location="cpu", weights_only=False)
    assert ckpt["epoch"] == best_epoch
    assert torch.allclose(model.proj.weight, ckpt["model_state_dict"]["proj.weight"])

    # Second fit on same trainer resets history length cleanly
    history2 = trainer.fit(train_loader, val_loader=val_loader, epochs=2)
    assert len(history2["train_loss"]) == 2
    assert len(history2["val_loss"]) == 2
