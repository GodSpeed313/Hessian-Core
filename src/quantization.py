"""Adaptive quantization utilities for the Continuum stack prototype."""

import math
from dataclasses import dataclass
from typing import Tuple

import torch  # pylint: disable=E0401

try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False

_triton_quantize_kernel = None

if not TRITON_AVAILABLE:
    def _triton_quantize_kernel_stub(*args, **kwargs):
        raise RuntimeError("Triton is not available in this environment")

    _triton_quantize_kernel = _triton_quantize_kernel_stub

if TRITON_AVAILABLE:
    @triton.jit
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def _triton_quantize_kernel_impl(
        x_ptr,
        q_ptr,
        scale_ptr,
        qmax,
        n_elements,
        # pylint: disable=invalid-name
        BLOCK_SIZE: tl.constexpr,
    ):
        """Triton kernel template for block-wise symmetric quantization."""
        offsets = tl.arange(0, BLOCK_SIZE)
        pid = tl.program_id(0)
        start = pid * BLOCK_SIZE
        mask = start + offsets < n_elements
        x = tl.load(x_ptr + start + offsets, mask=mask, other=0.0)
        max_abs = tl.max(tl.abs(x), axis=0)
        scale = max_abs / qmax
        scale = tl.where(scale == 0.0, 1e-8, scale)
        q = tl.round(x / scale)
        q = tl.clamp(q, -qmax, qmax)
        tl.store(q_ptr + start + offsets, q.to(tl.int8), mask=mask)
        tl.store(scale_ptr + start + offsets, scale, mask=mask)

    _triton_quantize_kernel = _triton_quantize_kernel_impl


@dataclass
class QuantizationResult:
    """Result container for quantization output."""

    quantized: torch.Tensor
    scales: torch.Tensor
    snr: float
    mse: float
    stall_probability: float


class AdaptiveGroupQuantizer:
    """Adaptive group quantizer with an optional Triton kernel template."""

    def __init__(
        self,
        qmax: int = 127,
        min_group_size: int = 16,
        max_group_size: int = 256,
        stall_threshold: float = 0.8,
    ):
        self.qmax = qmax
        self.min_group_size = min_group_size
        self.max_group_size = max_group_size
        self.stall_threshold = stall_threshold

    def _compute_scale(self, block: torch.Tensor) -> torch.Tensor:
        """Compute a block-wise symmetric quantization scale."""
        max_abs = block.abs().amax(dim=-1, keepdim=True)
        scale = max_abs / float(self.qmax)
        return torch.clamp(scale, min=1e-8)

    def _quantize_block(self, block: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Quantize a block using the provided scale."""
        q = torch.round(block / scale)
        q = torch.clamp(q, -self.qmax, self.qmax)
        return q.to(torch.int8)

    def _dequantize_block(self, q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Dequantize a block using the provided scale."""
        return q.float() * scale

    def _triton_quantize(self, tensor: torch.Tensor, group_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize using the Triton kernel if it is available."""
        if not TRITON_AVAILABLE:
            raise RuntimeError("Triton is not available in this environment")
        if not tensor.is_cuda:
            tensor = tensor.cuda()

        flat = tensor.flatten()
        total_elements = flat.numel()
        num_groups = math.ceil(total_elements / group_size)
        q_out = torch.empty(
            total_elements,
            dtype=torch.int8,
            device=tensor.device,
        )
        scales = torch.empty(
            total_elements,
            dtype=torch.float32,
            device=tensor.device,
        )
        _triton_quantize_kernel[(num_groups,)](
            flat,
            q_out,
            scales,
            self.qmax,
            total_elements,
            group_size,
        )
        return q_out, scales

    def _choose_group_size(self, tensor: torch.Tensor) -> int:
        """Select a group size based on outlier intensity."""
        flat = tensor.view(-1)
        std = flat.std(unbiased=False).item()
        if std > 0:
            outlier_ratio = (
                flat.abs() > 3 * std
            ).float().mean().item()
        else:
            outlier_ratio = 0.0
        if outlier_ratio > 0.05:
            return max(self.min_group_size, self.max_group_size // 4)
        if outlier_ratio > 0.02:
            return max(self.min_group_size, self.max_group_size // 2)
        return self.max_group_size

    def _evaluate_metrics(
        self,
        original: torch.Tensor,
        quantized: torch.Tensor,
    ) -> Tuple[float, float, float]:
        """Compute the quantization metrics used by the prototype."""
        mse = torch.mean((original - quantized) ** 2).item()
        signal_power = torch.mean(original ** 2).item()
        snr = 10.0 * math.log10(signal_power / mse) if mse > 0 else float("inf")
        stall_probability = min(
            1.0,
            max(0.0, (quantized.numel() / self.max_group_size) * 0.01),
        )
        return snr, mse, stall_probability

    def quantize(self, tensor: torch.Tensor) -> QuantizationResult:  # pylint: disable=too-many-locals
        """Quantize the tensor and return metrics for governance analysis."""
        if tensor.dtype != torch.float32:
            tensor = tensor.to(torch.float32)

        group_size = self._choose_group_size(tensor)
        total_elements = tensor.numel()
        num_groups = math.ceil(total_elements / group_size)
        quantized_groups = []
        scales = []

        flat = tensor.flatten()
        for group_index in range(num_groups):
            start = group_index * group_size
            end = min(start + group_size, total_elements)
            block = flat[start:end]
            scale = self._compute_scale(block)
            qblock = self._quantize_block(block, scale)
            quantized_groups.append(qblock)
            scales.append(scale)

        quantized_flat = torch.cat(quantized_groups, dim=0)
        quantized_tensor = self._dequantize_block(
            quantized_flat.float(), torch.cat(scales, dim=0)
        )
        snr, mse, stall_probability = self._evaluate_metrics(
            tensor.flatten(), quantized_tensor
        )

        if stall_probability > self.stall_threshold:
            return self.quantize(tensor)

        return QuantizationResult(
            quantized=quantized_tensor.view_as(tensor),
            scales=torch.cat(scales, dim=0),
            snr=snr,
            mse=mse,
            stall_probability=stall_probability,
        )

    def dequantize(self, quantized_tensor: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        """Reconstruct a tensor from quantized values and scale data."""
        return quantized_tensor.float() * scales
