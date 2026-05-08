from __future__ import annotations

import torch
from torch.nn import functional as F

try:
    import pytorch_lightning as pl
except ModuleNotFoundError:  # Lets the rest of the project run without Lightning installed.
    pl = None

from .dqn_agents import QNetwork


if pl is not None:

    class LightningDQN(pl.LightningModule):
        """HW3-3 PyTorch-to-Lightning conversion of the basic DQN model.

        The network architecture is the same as `QNetwork`; Lightning owns the
        optimizer, training step, and gradient clipping hooks.
        """

        def __init__(self, state_dim: int = 64, action_dim: int = 4, hidden_dim: int = 128, lr: float = 1e-3):
            super().__init__()
            self.save_hyperparameters()
            self.q = QNetwork(state_dim, action_dim, hidden_dim)
            self.lr = lr

        def forward(self, states: torch.Tensor) -> torch.Tensor:
            return self.q(states)

        def training_step(self, batch, batch_idx):
            states, actions, targets = batch
            q_values = self(states).gather(1, actions.unsqueeze(1)).squeeze(1)
            loss = F.smooth_l1_loss(q_values, targets)
            self.log("train_loss", loss, prog_bar=True)
            return loss

        def configure_optimizers(self):
            optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.7)
            return {"optimizer": optimizer, "lr_scheduler": scheduler}

        def configure_gradient_clipping(self, optimizer, gradient_clip_val, gradient_clip_algorithm):
            self.clip_gradients(optimizer, gradient_clip_val=10.0, gradient_clip_algorithm="norm")

else:

    class LightningDQN:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise ModuleNotFoundError("Install pytorch-lightning to use LightningDQN.")
