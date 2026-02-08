"""Training loop implementation.

Implements the 6-step MNIST training workflow:
  1. Load dataset
  2. Initialize device (VarStore equivalent)
  3. Define model
  4. Configure optimizer
  5. Run training loop
  6. Evaluate on test set

Mirrors the training patterns from the tch-rs MNIST examples.
"""

import logging

import torch
from torch import nn

from src.data.dataset import MNISTDataset

logger = logging.getLogger(__name__)


class Trainer:
    """Orchestrates the training loop for nn.Module-based models.

    This handles the optimizer creation, epoch iteration, loss computation via
    ``cross_entropy_for_logits`` (PyTorch ``F.cross_entropy``), and the
    ``backward_step`` pattern from tch-rs (zero_grad -> backward -> step).
    """

    def __init__(
        self,
        model: nn.Module,
        dataset: MNISTDataset,
        device: torch.device,
        optimizer_type: str = "adam",
        learning_rate: float = 1e-3,
        batch_size: int | None = None,
    ) -> None:
        self.model = model.to(device)
        self.dataset = dataset
        self.device = device
        self.batch_size = batch_size
        self.lr = learning_rate

        # Step 4: Configure optimizer (mirrors nn::Adam::default().build / nn::Sgd::build)
        if optimizer_type == "adam":
            self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        elif optimizer_type == "sgd":
            self.optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}. Use 'adam' or 'sgd'.")

        logger.info(
            "Trainer initialized: optimizer=%s, lr=%s, device=%s, batch_size=%s",
            optimizer_type,
            learning_rate,
            device,
            batch_size or "full-batch",
        )

    def train_epoch(self) -> float:
        """Run one epoch of training. Returns average loss.

        Uses mini-batch iteration when ``batch_size`` is set (matching
        ``Dataset::train_iter`` with ``.shuffle().to_device()``), otherwise
        processes the full training set in one pass.
        """
        self.model.train()

        if self.batch_size is not None:
            # Mini-batch training (used by ConvNet)
            total_loss = 0.0
            num_batches = 0
            for bimages, blabels in self.dataset.train_iter(
                self.batch_size, shuffle=True, device=self.device
            ):
                logits = self.model(bimages)
                loss = torch.nn.functional.cross_entropy(logits, blabels)

                # backward_step: zero_grad -> backward -> step
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()
                num_batches += 1

            return total_loss / max(num_batches, 1)
        else:
            # Full-batch training (used by FeedforwardNet)
            images = self.dataset.train_images.to(self.device)
            labels = self.dataset.train_labels.to(self.device)

            logits = self.model(images)
            loss = torch.nn.functional.cross_entropy(logits, labels)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            return loss.item()

    @torch.no_grad()
    def evaluate(self) -> float:
        """Evaluate accuracy on the test set.

        Mirrors ``batch_accuracy_for_logits`` from tch-rs: processes the test
        set in batches under a ``no_grad`` guard.
        """
        self.model.eval()

        test_images = self.dataset.test_images.to(self.device)
        test_labels = self.dataset.test_labels.to(self.device)

        if self.batch_size is not None:
            # Batch evaluation (for memory efficiency with ConvNet)
            eval_batch = 1024
            correct = 0
            total = test_images.size(0)
            for start in range(0, total, eval_batch):
                end = min(start + eval_batch, total)
                logits = self.model(test_images[start:end])
                predicted = logits.argmax(dim=-1)
                correct += (predicted == test_labels[start:end]).sum().item()
            return correct / total
        else:
            logits = self.model(test_images)
            predicted = logits.argmax(dim=-1)
            return (predicted == test_labels).float().mean().item()

    def fit(self, epochs: int, log_interval: int = 1) -> None:
        """Run the full training loop for the given number of epochs.

        Args:
            epochs: Number of training epochs.
            log_interval: Print metrics every N epochs.
        """
        logger.info("Starting training for %d epochs...", epochs)

        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch()
            test_acc = self.evaluate()

            if epoch % log_interval == 0:
                logger.info(
                    "epoch: %4d  train loss: %8.5f  test acc: %5.2f%%",
                    epoch,
                    train_loss,
                    100.0 * test_acc,
                )

        logger.info("Training complete. Final test accuracy: %.2f%%", 100.0 * test_acc)
