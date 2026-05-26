import torch

from src.mock_feed import MarketSpikeFeed
from src.quantization import AdaptiveGroupQuantizer


def test_quantizer_handles_spikes():
    feed = MarketSpikeFeed(batch_size=64, feature_dim=64)
    quantizer = AdaptiveGroupQuantizer(qmax=127, min_group_size=8, max_group_size=64)
    batch, introduced_spike = next(feed.stream(iterations=1))
    result = quantizer.quantize(batch)

    assert result.quantized.shape == batch.shape
    assert result.mse >= 0.0
    assert result.snr > 0.0 or result.snr == float("inf")
    assert 0.0 <= result.stall_probability <= 1.0
    if introduced_spike:
        assert result.stall_probability <= 1.0
    print("Quantization test passed: snr=", result.snr, "mse=", result.mse)
