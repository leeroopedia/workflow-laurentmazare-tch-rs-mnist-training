#!/usr/bin/env python3
"""Train an MNIST classifier.

Supports three model architectures mirroring the tch-rs MNIST examples:
  - linear: Bare-tensor linear classifier (~91.5% accuracy)
  - nn:     Two-layer feedforward network (~97% accuracy)
  - conv:   CNN with dropout (~99.1% accuracy)

Usage:
    python scripts/train.py                              # Default: nn model
    python scripts/train.py --model linear               # Linear classifier
    python scripts/train.py --model conv                 # CNN
    python scripts/train.py --config config/default.yaml # Use config file
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import load_mnist
from src.models.conv import ConvNet
from src.models.feedforward import FeedforwardNet
from src.models.linear import LinearModel
from src.training.trainer import Trainer
from src.utils.helpers import get_device, load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def train_linear(data_dir: str, epochs: int, lr: float, device_str: str) -> None:
    """Train the bare-tensor linear model (mirrors mnist_linear.rs)."""
    dataset = load_mnist(data_dir)
    device = get_device(device_str)

    images = dataset.train_images.to(device)
    labels = dataset.train_labels.to(device)
    test_images = dataset.test_images.to(device)
    test_labels = dataset.test_labels.to(device)

    model = LinearModel(device)

    for epoch in range(1, epochs + 1):
        loss = model.train_epoch(images, labels, lr=lr)
        acc = model.test_accuracy(test_images, test_labels)
        logger.info(
            "epoch: %4d  train loss: %8.5f  test acc: %5.2f%%",
            epoch, loss, 100.0 * acc,
        )

    logger.info("Training complete.")


def train_module(
    model_type: str,
    data_dir: str,
    epochs: int,
    lr: float,
    optimizer_type: str,
    device_str: str,
    batch_size: int | None,
    hidden_nodes: int,
    conv_cfg: dict | None,
) -> None:
    """Train an nn.Module-based model (mirrors mnist_nn.rs / mnist_conv.rs)."""
    dataset = load_mnist(data_dir)
    device = get_device(device_str)

    if model_type == "nn":
        model = FeedforwardNet(hidden_nodes=hidden_nodes)
    elif model_type == "conv":
        cfg = conv_cfg or {}
        model = ConvNet(
            conv1_out=cfg.get("conv1_out_channels", 32),
            conv2_out=cfg.get("conv2_out_channels", 64),
            fc1_out=cfg.get("fc1_out_features", 1024),
            kernel_size=cfg.get("kernel_size", 5),
            dropout=cfg.get("dropout", 0.5),
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    trainer = Trainer(
        model=model,
        dataset=dataset,
        device=device,
        optimizer_type=optimizer_type,
        learning_rate=lr,
        batch_size=batch_size,
    )
    trainer.fit(epochs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model", type=str, default=None,
        choices=["linear", "nn", "conv"],
        help="Model architecture (default: from config or 'nn')",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="MNIST data directory")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument(
        "--device", type=str, default=None,
        choices=["auto", "cpu", "cuda"],
        help="Compute device",
    )
    args = parser.parse_args()

    # Load config if provided
    cfg = {}
    if args.config:
        cfg = load_config(args.config)

    # Resolve parameters (CLI overrides config)
    model_type = args.model or cfg.get("model", {}).get("type", "nn")
    data_dir = args.data_dir or cfg.get("data", {}).get("dir", "data")
    device_str = args.device or cfg.get("training", {}).get("device", "auto")

    # Get model-specific config
    model_cfg = cfg.get(model_type, {})
    epochs = args.epochs or model_cfg.get("epochs", 200 if model_type != "conv" else 100)
    lr = args.lr or model_cfg.get("learning_rate", 1e-3)

    logger.info("Training model: %s", model_type)

    if model_type == "linear":
        train_linear(data_dir, epochs, lr, device_str)
    else:
        optimizer_type = model_cfg.get("optimizer", "adam")
        batch_size = model_cfg.get("batch_size") if model_type == "conv" else None
        hidden_nodes = model_cfg.get("hidden_nodes", 128)
        train_module(
            model_type, data_dir, epochs, lr, optimizer_type,
            device_str, batch_size, hidden_nodes,
            conv_cfg=model_cfg if model_type == "conv" else None,
        )


if __name__ == "__main__":
    main()
