"""
Configuration dataclasses for NanoNLP optimization passes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Union


class HardwareTarget(str, Enum):
    """Convenience enum for well-known hardware targets."""

    APPLE_M1_NPU = "apple-m1-npu"
    APPLE_M2_NPU = "apple-m2-npu"
    APPLE_M3_NPU = "apple-m3-npu"
    APPLE_M4_NPU = "apple-m4-npu"
    APPLE_A17_NPU = "apple-a17-npu"
    QUALCOMM_8GEN3 = "qualcomm-snapdragon-8-gen3"
    QUALCOMM_8GEN4 = "qualcomm-snapdragon-8-gen4"
    GOOGLE_TENSOR_G4 = "google-tensor-g4"
    MEDIATEK_9400 = "mediatek-dimensity-9400"
    GENERIC_CPU = "generic-cpu"
    GENERIC_ARM = "generic-arm-cpu"


class QuantizationScheme(str, Enum):
    """Supported quantization data formats."""

    FLOAT32 = "float32"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"
    INT8 = "int8"
    INT4 = "int4"
    MXFP4 = "mxfp4"  # Microscaling FP4 (OCP MX spec)
    MXFP6 = "mxfp6"  # Microscaling FP6
    MXFP8 = "mxfp8"  # Microscaling FP8


class PruningStrategy(str, Enum):
    """Pruning strategies supported by NanoNLP."""

    NONE = "none"
    MAGNITUDE = "magnitude"
    """Unstructured weight magnitude pruning."""
    STRUCTURED_WIDTH = "structured_width"
    """Structured pruning aligned to the target chip's SIMD lane width."""
    STRUCTURED_HEADS = "structured_heads"
    """Attention head pruning."""
    STRUCTURED_LAYERS = "structured_layers"
    """Layer-level pruning (drops entire transformer blocks)."""


@dataclass
class QuantizationConfig:
    """Fine-grained control over quantization behaviour."""

    scheme: QuantizationScheme = QuantizationScheme.MXFP4
    """Target quantization format."""

    weight_only: bool = False
    """If True, only quantize weights (activations stay float16)."""

    group_size: int = 32
    """Number of weights sharing a scale factor (lower = more accurate, larger model)."""

    calibration_samples: int = 128
    """Number of calibration samples used for activation statistics."""

    mx_block_size: int = 32
    """Block size for MX-format shared exponent (OCP spec default: 32)."""

    mx_element_dtype: str = "e2m1"
    """MX element dtype: 'e2m1' (FP4), 'e3m2' (FP6), 'e4m3'/'e5m2' (FP8)."""


@dataclass
class PruningConfig:
    """Fine-grained control over structured/unstructured pruning."""

    strategy: PruningStrategy = PruningStrategy.STRUCTURED_WIDTH
    """Which pruning strategy to apply."""

    sparsity_ratio: float = 0.20
    """Target fraction of weights to prune (0.0–1.0)."""

    simd_align: bool = True
    """If True, align pruning granularity to the hardware SIMD width."""

    importance_metric: str = "gradient_magnitude"
    """Metric used to rank weight importance: 'gradient_magnitude', 'taylor', 'wanda'."""

    num_calibration_steps: int = 64
    """Number of forward passes used to compute importance scores."""


@dataclass
class DistillationConfig:
    """Configuration for optional knowledge distillation post-pruning."""

    enabled: bool = False
    """Whether to run a distillation fine-tuning pass."""

    teacher_model_name: Optional[str] = None
    """HuggingFace model ID for the teacher.  If None, the original model acts as teacher."""

    num_epochs: int = 1
    """Training epochs for distillation."""

    learning_rate: float = 5e-5
    """Learning rate for distillation optimizer."""

    alpha: float = 0.5
    """Interpolation weight between hard-label loss (1-alpha) and KL-divergence (alpha)."""

    temperature: float = 2.0
    """Softmax temperature for the teacher logits."""


@dataclass
class OptimizationConfig:
    """Full configuration passed to :func:`nanonlp.optimize`.

    In most cases you won't need to build this directly – use the
    :func:`nanonlp.optimize` convenience function which auto-selects a
    sensible config from the ``target_hardware`` and ``memory_budget_gb``
    arguments.
    """

    target_hardware: Union[str, HardwareTarget] = HardwareTarget.GENERIC_CPU
    """Target hardware identifier."""

    memory_budget_gb: Optional[float] = None
    """Maximum on-device footprint in GB (None = no budget enforced)."""

    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    """Quantization pass configuration."""

    pruning: PruningConfig = field(default_factory=PruningConfig)
    """Pruning pass configuration."""

    distillation: DistillationConfig = field(default_factory=DistillationConfig)
    """Optional distillation pass configuration."""

    calibration_data: Optional[Union[str, List[str]]] = None
    """Dataset name (HuggingFace Hub) or list of raw strings for calibration."""

    max_perplexity_delta: float = 1.0
    """Safety valve: max allowed perplexity increase vs. the base model.
    If exceeded, NanoNLP automatically backs off to a less aggressive strategy."""

    verbose: bool = True
    """Print a rich optimization summary table."""

    seed: int = 42
    """Random seed for reproducibility."""

    # ── Internal / advanced ──────────────────────────────────────────────
    _strategy_order: List[str] = field(
        default_factory=lambda: ["quantization", "pruning", "distillation"],
        repr=False,
    )
    """Order in which optimization passes are applied."""

    def __post_init__(self) -> None:
        if isinstance(self.target_hardware, HardwareTarget):
            self.target_hardware = self.target_hardware.value
        if self.memory_budget_gb is not None and self.memory_budget_gb <= 0:
            raise ValueError("memory_budget_gb must be a positive number.")
        if not (0.0 <= self.pruning.sparsity_ratio <= 1.0):
            raise ValueError("pruning.sparsity_ratio must be between 0.0 and 1.0.")
