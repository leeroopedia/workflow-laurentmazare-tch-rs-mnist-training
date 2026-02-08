"""Two-layer feedforward network using nn.Sequential.

Mirrors ``examples/mnist/mnist_nn.rs`` from tch-rs: a Sequential model with
one hidden layer (128 units) and ReLU activation.  Expected accuracy: ~97%.
"""

from torch import Tensor, nn

IMAGE_DIM = 784
HIDDEN_NODES = 128
LABELS = 10


class FeedforwardNet(nn.Module):
    """Two-layer feedforward network matching the tch-rs ``nn::seq`` example.

    Architecture:
        Linear(784, 128) -> ReLU -> Linear(128, 10)
    """

    def __init__(self, hidden_nodes: int = HIDDEN_NODES) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(IMAGE_DIM, hidden_nodes),
            nn.ReLU(),
            nn.Linear(hidden_nodes, LABELS),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return logits of shape [batch_size, 10]."""
        return self.net(x)
