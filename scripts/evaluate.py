#!/usr/bin/env python3
"""Evaluate a saved MNIST model checkpoint.

Usage:
    python scripts/evaluate.py --checkpoint model.pt --model nn
    python scripts/evaluate.py --checkpoint model.pt --model conv
    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.data.dataset import load_mnist
from src.models.conv import ConvNet
from src.models.feedforward import FeedforwardNet
from src.utils.helpers import get_device

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to saved model .pt file")
    parser.add_argument(
        "--model", type=str, required=True,
        choices=["nn", "conv"],
        help="Model architecture used for the checkpoint",
    )
    parser.add_argument("--data-dir", type=str, default="data", help="MNIST data directory")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    device = get_device(args.device)
    dataset = load_mnist(args.data_dir)

    # Load model
    if args.model == "nn":
        model = FeedforwardNet()
    elif args.model == "conv":
        model = ConvNet()
    else:
        raise ValueError(f"Unknown model: {args.model}")

    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()

    # Evaluate
    test_images = dataset.test_images.to(device)
    test_labels = dataset.test_labels.to(device)

    with torch.no_grad():
        logits = model(test_images)
        predicted = logits.argmax(dim=-1)
        accuracy = (predicted == test_labels).float().mean().item()

    logger.info("Test accuracy: %.2f%% (%d/%d correct)",
                100.0 * accuracy,
                int(accuracy * test_labels.size(0)),
                test_labels.size(0))


if __name__ == "__main__":
    main()
