"""Helper utilities for device selection and configuration loading."""

import logging
from pathlib import Path
from typing import Any

import torch
import yaml

logger = logging.getLogger(__name__)


def get_device(device_str: str = "auto") -> torch.device:
    """Select compute device.

    Mirrors ``Device::cuda_if_available()`` from tch-rs.

    Args:
        device_str: One of "auto", "cpu", or "cuda".

    Returns:
        A torch.device instance.
    """
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    logger.info("Using device: %s", device)
    return device


def load_config(config_path: str) -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Parsed configuration dictionary.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path) as f:
        config = yaml.safe_load(f)

    logger.info("Loaded config from %s", config_path)
    return config
