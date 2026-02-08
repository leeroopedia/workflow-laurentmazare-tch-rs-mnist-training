"""Convolutional neural network with dropout.

Mirrors ``examples/mnist/mnist_conv.rs`` from tch-rs: two conv layers with
max-pool, followed by two fully-connected layers with dropout.
Expected accuracy: ~99.1%.
"""

from torch import Tensor, nn


class ConvNet(nn.Module):
    """CNN matching the tch-rs ``mnist_conv`` example.

    Architecture:
        Conv2d(1,32,5) -> MaxPool(2) -> Conv2d(32,64,5) -> MaxPool(2) ->
        Flatten -> Linear(1024,1024) -> ReLU -> Dropout(0.5) -> Linear(1024,10)
    """

    def __init__(
        self,
        conv1_out: int = 32,
        conv2_out: int = 64,
        fc1_out: int = 1024,
        kernel_size: int = 5,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, conv1_out, kernel_size)
        self.conv2 = nn.Conv2d(conv1_out, conv2_out, kernel_size)
        self.fc1 = nn.Linear(fc1_out, fc1_out)
        self.fc2 = nn.Linear(fc1_out, 10)
        self.dropout_rate = dropout

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass. Input shape: [batch, 784] (flat) or [batch, 1, 28, 28].

        When ``self.training`` is True, dropout is applied (matching the
        ``train: bool`` parameter in tch-rs ``ModuleT::forward_t``).
        """
        x = x.view(-1, 1, 28, 28)
        x = self.conv1(x).max_pool2d(2)
        x = self.conv2(x).max_pool2d(2)
        x = x.view(-1, 1024)
        x = self.fc1(x).relu()
        x = nn.functional.dropout(x, p=self.dropout_rate, training=self.training)
        x = self.fc2(x)
        return x
