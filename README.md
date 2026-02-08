# MNIST Training Workflow

> Train handwritten digit classifiers on MNIST using PyTorch, following the training patterns from the [tch-rs](https://github.com/LaurentMazare/tch-rs) Rust-PyTorch bindings.

## Overview

### What is this?

A complete machine learning training pipeline for the MNIST handwritten digit dataset. It implements three progressively more powerful model architectures — a linear classifier, a feedforward neural network, and a convolutional neural network — demonstrating the canonical deep learning training loop from data loading through evaluation.

### Why use this?

This project provides a clear, well-structured reference implementation of the standard training workflow used in the tch-rs Rust ML library, translated into Python/PyTorch. Each model variant maps directly to the corresponding tch-rs example (`mnist_linear.rs`, `mnist_nn.rs`, `mnist_conv.rs`), making it useful for:

- Understanding the tch-rs training API patterns in familiar Python
- Having a working baseline for MNIST classification experiments
- Learning the six-step training workflow: load data, initialize device, define model, configure optimizer, train, evaluate

### When to use this?

Use this workflow when you want to:

- Train a digit classifier from scratch on MNIST
- Compare different model architectures (linear vs. feedforward vs. CNN) on the same task
- Learn PyTorch training patterns that mirror the tch-rs API
- Start a new image classification project and need a proven template

**Example use cases:**
- Educational deep learning exercises
- Benchmarking new optimizers or architectures against a known baseline
- Quick prototyping before porting to Rust via tch-rs

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+ (CPU or CUDA)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-laurentmazare-tch-rs-mnist-training.git
cd workflow-laurentmazare-tch-rs-mnist-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train the default model (two-layer feedforward, ~97% accuracy)
python scripts/train.py

# Train the CNN model (~99.1% accuracy)
python scripts/train.py --model conv

# Train the bare-tensor linear classifier (~91.5% accuracy)
python scripts/train.py --model linear

# Use a config file
python scripts/train.py --config config/default.yaml --model conv
```

MNIST data is downloaded automatically on first run.

---

## Project Structure

```
workflow-laurentmazare-tch-rs-mnist-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml            # Default hyperparameters for all models
├── src/
│   ├── data/
│   │   └── dataset.py          # MNIST loading (mirrors vision::mnist::load_dir)
│   ├── models/
│   │   ├── linear.py           # Bare-tensor classifier (mnist_linear.rs)
│   │   ├── feedforward.py      # Sequential network (mnist_nn.rs)
│   │   └── conv.py             # CNN with dropout (mnist_conv.rs)
│   ├── training/
│   │   └── trainer.py          # Training loop + evaluation
│   └── utils/
│       └── helpers.py          # Device selection, config loading
├── scripts/
│   ├── train.py                # Main training entry point
│   └── evaluate.py             # Evaluate a saved checkpoint
└── tests/
    └── test_models.py          # Model shape and behavior tests
```

**Why this structure?** The code is organized by responsibility (data, models, training, utils) following standard ML project conventions. Each model is in its own file because they use fundamentally different patterns — the linear model uses raw tensors while the others use `nn.Module`. The `scripts/` directory provides clear entry points separate from the library code.

---

## Configuration

Configuration is managed via YAML files in `config/`. CLI arguments override config values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.type` | Architecture: `linear`, `nn`, or `conv` | `nn` |
| `training.device` | `auto`, `cpu`, or `cuda` | `auto` |
| `nn.hidden_nodes` | Hidden layer size for feedforward model | `128` |
| `nn.learning_rate` | Learning rate for feedforward model | `0.001` |
| `conv.batch_size` | Mini-batch size for CNN training | `256` |
| `conv.learning_rate` | Learning rate for CNN | `0.0001` |
| `conv.dropout` | Dropout rate in CNN | `0.5` |
| `linear.learning_rate` | Learning rate for linear model | `1.0` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows six steps, mirroring the tch-rs training pattern:

1. **Load Dataset** — `src/data/dataset.py` downloads and loads MNIST into flat `[N, 784]` tensors normalized to `[0, 1]`, matching `tch::vision::mnist::load_dir`.

2. **Initialize Device** — `src/utils/helpers.py:get_device()` selects CPU or CUDA, matching `Device::cuda_if_available()`.

3. **Define Model** — Three architectures in `src/models/`, each mapping to a tch-rs example:
   - `linear.py` → `mnist_linear.rs` (manual weight tensors)
   - `feedforward.py` → `mnist_nn.rs` (`nn::seq` with `nn::linear`)
   - `conv.py` → `mnist_conv.rs` (`nn::conv2d` + `max_pool2d` + dropout)

4. **Configure Optimizer** — `src/training/trainer.py` sets up Adam or SGD, matching `nn::Adam::default().build(&vs, lr)`.

5. **Run Training Loop** — The trainer iterates epochs, computing `cross_entropy` loss and calling `backward_step` (zero_grad + backward + step).

6. **Evaluate Test Set** — After each epoch, accuracy is computed on the test set, matching `batch_accuracy_for_logits`.

### Advanced Options

```bash
# Override learning rate and epochs
python scripts/train.py --model nn --lr 0.0005 --epochs 50

# Use specific device
python scripts/train.py --model conv --device cuda

# Evaluate a saved checkpoint
python scripts/evaluate.py --checkpoint model.pt --model conv
```

### Model Comparison

| Model | Architecture | Expected Accuracy | Training Mode |
|-------|-------------|-------------------|---------------|
| `linear` | Single linear layer (784 -> 10) | ~91.5% | Full-batch, manual gradients |
| `nn` | 784 -> 128 -> ReLU -> 10 | ~97% | Full-batch, Adam |
| `conv` | 2x Conv2d + 2x Linear + Dropout | ~99.1% | Mini-batch (256), Adam |

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows the patterns from the tch-rs source. Each module has docstrings explaining the tch-rs API it mirrors.

---

## References

- [tch-rs](https://github.com/LaurentMazare/tch-rs) — Rust bindings for the C++ PyTorch API
- [tch-rs MNIST examples](https://github.com/LaurentMazare/tch-rs/tree/main/examples/mnist) — Original Rust implementations
- [MNIST dataset](http://yann.lecun.com/exdb/mnist/) — Yann LeCun's handwritten digit database
- [PyTorch documentation](https://pytorch.org/docs/stable/) — Python PyTorch API reference

---

## License

MIT
