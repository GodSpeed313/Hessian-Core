"""Mock market data generation for high-frequency quantization testing."""

import random
from typing import Iterator, Tuple

import torch  # pylint: disable=E0401


class MarketSpikeFeed:
    """Generate synthetic tensors with optional spike events."""

    def __init__(self, batch_size: int = 512, feature_dim: int = 128, seed: int = 42):
        self.batch_size = batch_size
        self.feature_dim = feature_dim
        self.rng = random.Random(seed)

    def _baseline(self) -> torch.Tensor:
        """Create a baseline market tensor with low noise."""
        return torch.randn(
            self.batch_size,
            self.feature_dim,
            dtype=torch.float32,
        ) * 0.5

    def _spike(self) -> torch.Tensor:
        """Create a sparse spike tensor simulating extreme market events."""
        spike = torch.zeros(
            self.batch_size,
            self.feature_dim,
            dtype=torch.float32,
        )
        indices = torch.randperm(self.batch_size * self.feature_dim)[: self.batch_size // 4]
        spike.view(-1)[indices] = torch.randn(
            len(indices),
            dtype=torch.float32,
        ) * 30.0
        return spike

    def sample_batch(self, introduce_spike: bool = False) -> torch.Tensor:
        """Return a market batch, optionally injecting a spike."""
        batch = self._baseline()
        if introduce_spike and self.rng.random() < 0.4:
            batch += self._spike()
        return batch

    def stream(self, iterations: int = 10) -> Iterator[Tuple[torch.Tensor, bool]]:
        """Yield a sequence of batches with periodic spike injection."""
        for i in range(iterations):
            introduce_spike = i % 3 == 0
            yield self.sample_batch(introduce_spike=introduce_spike), introduce_spike
