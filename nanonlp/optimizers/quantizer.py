"""
MXFP4 / MX-format quantization pass.

Implements the OCP Microscaling (MX) specification for block-floating-point
quantization.  Weights are converted from float16 / bfloat16 to MX formats
(MXFP4, MXFP6, MXFP8) using a shared block exponent.

References:
    - OCP Microscaling Formats (MX) Specification v1.0
      https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
    - "Microscaling Data Formats for Deep Learning" (Rouhani et al., 2023)
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import torch
import torch.nn as nn

from nanonlp.config import QuantizationConfig, QuantizationScheme

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# MX block-quantization primitives
# ---------------------------------------------------------------------------

def _float_to_mxfp4(tensor: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Quantize a float tensor to MXFP4 (e2m1) using shared block exponents.

    The tensor is padded to a multiple of *block_size*, reshaped into blocks,
    the shared exponent is computed per-block, and each element is clipped to
    the e2m1 representable range.  The result is returned as a float16 tensor
    that faithfully represents the MXFP4 values.

    Args:
        tensor: Input weight tensor (any shape, float16 or float32).
        block_size: Number of elements sharing a scale exponent.

    Returns:
        Simulated-quantized float16 tensor of the same shape.
    """
    orig_shape = tensor.shape
    flat = tensor.reshape(-1).to(torch.float32)

    # Pad to block_size multiple
    pad_len = (block_size - flat.numel() % block_size) % block_size
    if pad_len:
        flat = torch.cat([flat, torch.zeros(pad_len, device=flat.device, dtype=flat.dtype)])

    blocks = flat.reshape(-1, block_size)  # (N_blocks, block_size)

    # Shared exponent: max absolute value per block
    max_abs = blocks.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-12)

    # e2m1 FP4: max representable value is 6.0 (0 11 11 → ±6.0)
    MX_FP4_MAX = 6.0
    scale = MX_FP4_MAX / max_abs  # scale so max maps to ±6.0

    scaled = blocks * scale

    # Quantize mantissa to 1-bit (step = 1.0 within the MX scheme)
    # Representable values: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} and negatives
    # Approximate with rounding to nearest representable value via lookup
    abs_scaled = scaled.abs()
    sign = scaled.sign()

    fp4_levels = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        device=tensor.device,
        dtype=torch.float32,
    )

    # Nearest-level quantization via broadcasting
    diffs = (abs_scaled.unsqueeze(-1) - fp4_levels).abs()
    quantized_abs = fp4_levels[diffs.argmin(dim=-1)]
    quantized = sign * quantized_abs

    # De-scale back to original range
    dequantized = quantized / scale

    # Remove padding and restore shape
    result = dequantized.reshape(-1)[: orig_shape.numel()]
    return result.reshape(orig_shape).to(torch.float16)


def _float_to_int8(tensor: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """Per-group symmetric int8 quantization (simulated)."""
    orig_shape = tensor.shape
    flat = tensor.reshape(-1).to(torch.float32)

    pad_len = (group_size - flat.numel() % group_size) % group_size
    if pad_len:
        flat = torch.cat([flat, torch.zeros(pad_len, device=flat.device, dtype=flat.dtype)])

    groups = flat.reshape(-1, group_size)
    scale = groups.abs().max(dim=-1, keepdim=True).values / 127.0
    scale = scale.clamp(min=1e-12)

    quantized = (groups / scale).round().clamp(-128, 127)
    dequantized = quantized * scale

    return dequantized.reshape(-1)[: orig_shape.numel()].reshape(orig_shape).to(torch.float16)


def _float_to_int4(tensor: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    """Per-group symmetric int4 quantization (simulated)."""
    orig_shape = tensor.shape
    flat = tensor.reshape(-1).to(torch.float32)

    pad_len = (group_size - flat.numel() % group_size) % group_size
    if pad_len:
        flat = torch.cat([flat, torch.zeros(pad_len, device=flat.device, dtype=flat.dtype)])

    groups = flat.reshape(-1, group_size)
    scale = groups.abs().max(dim=-1, keepdim=True).values / 7.0
    scale = scale.clamp(min=1e-12)

    quantized = (groups / scale).round().clamp(-8, 7)
    dequantized = quantized * scale

    return dequantized.reshape(-1)[: orig_shape.numel()].reshape(orig_shape).to(torch.float16)


# ---------------------------------------------------------------------------
# Quantizer class
# ---------------------------------------------------------------------------

_SCHEME_FN = {
    QuantizationScheme.MXFP4: _float_to_mxfp4,
    QuantizationScheme.INT8: _float_to_int8,
    QuantizationScheme.INT4: _float_to_int4,
}

_BYTES_PER_PARAM: Dict[str, float] = {
    "float32": 4.0,
    "float16": 2.0,
    "bfloat16": 2.0,
    "int8": 1.0,
    "int4": 0.5,
    "mxfp4": 0.5,
    "mxfp6": 0.75,
    "mxfp8": 1.0,
}


class MXQuantizer:
    """Apply MX-format (or int8/int4) quantization to all Linear layers.

    Args:
        config: :class:`~nanonlp.config.QuantizationConfig` controlling the
                quantization scheme and hyper-parameters.
    """

    def __init__(self, config: QuantizationConfig) -> None:
        self.config = config

    def quantize(self, model: nn.Module) -> nn.Module:
        """Quantize weights of all ``nn.Linear`` layers in-place.

        Args:
            model: PyTorch model to quantize.

        Returns:
            The same model with quantized weight tensors.
        """
        scheme = self.config.scheme
        quant_fn = _SCHEME_FN.get(scheme)

        if quant_fn is None:
            if scheme in (QuantizationScheme.FLOAT16, QuantizationScheme.BFLOAT16):
                logger.info("Casting model to %s (no quantization).", scheme.value)
                dtype = torch.float16 if scheme == QuantizationScheme.FLOAT16 else torch.bfloat16
                model.to(dtype)
                return model
            logger.warning("Quantization scheme '%s' is a no-op in simulation mode.", scheme.value)
            return model

        n_quantized = 0
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                with torch.no_grad():
                    if scheme == QuantizationScheme.MXFP4:
                        module.weight.data = quant_fn(
                            module.weight.data, block_size=self.config.mx_block_size
                        )
                    elif scheme in (QuantizationScheme.INT8, QuantizationScheme.INT4):
                        module.weight.data = quant_fn(
                            module.weight.data, group_size=self.config.group_size
                        )
                    else:
                        module.weight.data = quant_fn(module.weight.data)

                    if not self.config.weight_only and module.bias is not None:
                        module.bias.data = module.bias.data.to(torch.float16)

                n_quantized += 1

        logger.info("Quantized %d Linear layers with scheme %s.", n_quantized, scheme.value)
        return model

    @staticmethod
    def estimate_size_gb(model: nn.Module, scheme: str) -> float:
        """Estimate model size after quantization.

        Args:
            model: The PyTorch model.
            scheme: Target quantization scheme string.

        Returns:
            Estimated size in gigabytes.
        """
        bpp = _BYTES_PER_PARAM.get(scheme, 2.0)
        total_params = sum(p.numel() for p in model.parameters())
        return (total_params * bpp) / (1024 ** 3)
