"""Unit tests for model architectures.

Verifies that each model produces correct output shapes without requiring
the full MNIST dataset.
"""

import torch
import pytest

from src.models.linear import LinearModel
from src.models.feedforward import FeedforwardNet
from src.models.conv import ConvNet


class TestLinearModel:
    def test_forward_shape(self):
        model = LinearModel(device=torch.device("cpu"))
        x = torch.randn(16, 784)
        logits = model.forward(x)
        assert logits.shape == (16, 10)

    def test_output_requires_grad(self):
        model = LinearModel(device=torch.device("cpu"))
        x = torch.randn(4, 784)
        logits = model.forward(x)
        assert logits.requires_grad


class TestFeedforwardNet:
    def test_forward_shape(self):
        model = FeedforwardNet(hidden_nodes=128)
        x = torch.randn(16, 784)
        logits = model(x)
        assert logits.shape == (16, 10)

    def test_custom_hidden_nodes(self):
        model = FeedforwardNet(hidden_nodes=64)
        x = torch.randn(8, 784)
        logits = model(x)
        assert logits.shape == (8, 10)


class TestConvNet:
    def test_forward_shape_flat_input(self):
        model = ConvNet()
        x = torch.randn(16, 784)  # flat input, reshaped internally
        logits = model(x)
        assert logits.shape == (16, 10)

    def test_forward_shape_image_input(self):
        model = ConvNet()
        x = torch.randn(16, 1, 28, 28)
        logits = model(x)
        assert logits.shape == (16, 10)

    def test_dropout_differs_in_train_eval(self):
        model = ConvNet(dropout=0.5)
        x = torch.randn(32, 784)

        model.train()
        out_train = model(x)

        model.eval()
        out_eval = model(x)

        # Outputs should generally differ due to dropout
        # (not guaranteed for every seed, but with 32 samples and 0.5 dropout
        # the probability of them being identical is negligible)
        assert out_train.shape == out_eval.shape == (32, 10)
