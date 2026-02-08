"""Bare-tensor linear classifier without nn.Module.

Mirrors ``examples/mnist/mnist_linear.rs`` from tch-rs: a simple weight
matrix + bias trained with manual gradient descent.  Expected accuracy: ~91.5%.
"""

import logging

import torch
from torch import Tensor

logger = logging.getLogger(__name__)

IMAGE_DIM = 784
LABELS = 10


class LinearModel:
    """Manually-managed linear classifier (no nn.Module).

    This replicates the tch-rs pattern of creating raw tensors with
    ``requires_grad=True`` and performing manual weight updates.
    """

    def __init__(self, device: torch.device) -> None:
        self.ws = torch.zeros(IMAGE_DIM, LABELS, device=device, requires_grad=True)
        self.bs = torch.zeros(LABELS, device=device, requires_grad=True)
        self.device = device

    def forward(self, images: Tensor) -> Tensor:
        """Compute logits: images @ ws + bs."""
        return images.mm(self.ws) + self.bs

    def train_epoch(self, train_images: Tensor, train_labels: Tensor, lr: float = 1.0) -> float:
        """Run one full-batch training step. Returns the loss value."""
        logits = self.forward(train_images)
        loss = torch.nn.functional.cross_entropy(logits, train_labels)

        # Manual gradient step (mirrors the tch-rs no_grad block)
        if self.ws.grad is not None:
            self.ws.grad.zero_()
        if self.bs.grad is not None:
            self.bs.grad.zero_()
        loss.backward()

        with torch.no_grad():
            self.ws -= lr * self.ws.grad
            self.bs -= lr * self.bs.grad

        return loss.item()

    @torch.no_grad()
    def test_accuracy(self, test_images: Tensor, test_labels: Tensor) -> float:
        """Compute accuracy on the test set."""
        logits = self.forward(test_images)
        predicted = logits.argmax(dim=-1)
        return (predicted == test_labels).float().mean().item()
