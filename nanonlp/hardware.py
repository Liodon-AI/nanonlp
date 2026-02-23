"""
Hardware target definitions and profiles.

Each profile captures the NPU/ISA characteristics used to make
hardware-aware pruning and quantization decisions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass(frozen=True)
class HardwareProfile:
    """Describes the capabilities of a target hardware platform."""

    name: str
    """Human-readable name, e.g. 'Apple M4 NPU'."""

    vendor: str
    """Chip vendor: 'apple', 'qualcomm', 'mediatek', 'google', 'generic'."""

    npu_tops: float
    """Approximate NPU throughput in TOPS (Tera-Operations Per Second)."""

    simd_width: int
    """SIMD lane width in bits (affects width-aligned pruning)."""

    supported_dtypes: List[str]
    """Quantization formats natively accelerated on this chip."""

    max_model_size_gb: float
    """Practical upper bound on deployable model size in GB."""

    export_format: str
    """Default export format: 'mlpackage', 'tflite', 'onnx', 'qnn'."""

    npu_memory_bandwidth_gbps: float = 0.0
    """Memory bandwidth to/from NPU SRAM in GB/s."""

    extra: Dict[str, Any] = field(default_factory=dict)
    """Vendor-specific metadata."""


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_HARDWARE_REGISTRY: Dict[str, HardwareProfile] = {
    # ── Apple Silicon ──────────────────────────────────────────────────────
    "apple-m1-npu": HardwareProfile(
        name="Apple M1 Neural Engine",
        vendor="apple",
        npu_tops=11.0,
        simd_width=128,
        supported_dtypes=["float16", "int8", "int4"],
        max_model_size_gb=4.0,
        export_format="mlpackage",
        npu_memory_bandwidth_gbps=68.25,
    ),
    "apple-m2-npu": HardwareProfile(
        name="Apple M2 Neural Engine",
        vendor="apple",
        npu_tops=15.8,
        simd_width=128,
        supported_dtypes=["float16", "int8", "int4"],
        max_model_size_gb=6.0,
        export_format="mlpackage",
        npu_memory_bandwidth_gbps=100.0,
    ),
    "apple-m3-npu": HardwareProfile(
        name="Apple M3 Neural Engine",
        vendor="apple",
        npu_tops=18.0,
        simd_width=128,
        supported_dtypes=["float16", "int8", "int4", "mxfp4"],
        max_model_size_gb=8.0,
        export_format="mlpackage",
        npu_memory_bandwidth_gbps=120.0,
    ),
    "apple-m4-npu": HardwareProfile(
        name="Apple M4 Neural Engine",
        vendor="apple",
        npu_tops=38.0,
        simd_width=256,
        supported_dtypes=["float16", "bfloat16", "int8", "int4", "mxfp4"],
        max_model_size_gb=16.0,
        export_format="mlpackage",
        npu_memory_bandwidth_gbps=273.0,
        extra={"supports_speculative_decoding": True},
    ),
    "apple-a17-npu": HardwareProfile(
        name="Apple A17 Pro Neural Engine",
        vendor="apple",
        npu_tops=35.0,
        simd_width=256,
        supported_dtypes=["float16", "int8", "int4", "mxfp4"],
        max_model_size_gb=8.0,
        export_format="mlpackage",
        npu_memory_bandwidth_gbps=136.5,
    ),
    # ── Qualcomm ───────────────────────────────────────────────────────────
    "qualcomm-snapdragon-8-gen3": HardwareProfile(
        name="Snapdragon 8 Gen 3 Hexagon NPU",
        vendor="qualcomm",
        npu_tops=73.0,
        simd_width=256,
        supported_dtypes=["float16", "int8", "int4", "mxfp4"],
        max_model_size_gb=12.0,
        export_format="qnn",
        npu_memory_bandwidth_gbps=77.0,
        extra={"hexagon_version": "v75", "qnn_sdk_min": "2.20"},
    ),
    "qualcomm-snapdragon-8-gen4": HardwareProfile(
        name="Snapdragon 8 Gen 4 (Elite) Hexagon NPU",
        vendor="qualcomm",
        npu_tops=98.0,
        simd_width=512,
        supported_dtypes=["float16", "bfloat16", "int8", "int4", "mxfp4"],
        max_model_size_gb=16.0,
        export_format="qnn",
        npu_memory_bandwidth_gbps=120.0,
        extra={"hexagon_version": "v79", "qnn_sdk_min": "2.25"},
    ),
    # ── Google ─────────────────────────────────────────────────────────────
    "google-tensor-g4": HardwareProfile(
        name="Google Tensor G4 TPU",
        vendor="google",
        npu_tops=42.0,
        simd_width=256,
        supported_dtypes=["float16", "bfloat16", "int8", "int4"],
        max_model_size_gb=8.0,
        export_format="tflite",
        npu_memory_bandwidth_gbps=68.0,
    ),
    # ── MediaTek ───────────────────────────────────────────────────────────
    "mediatek-dimensity-9400": HardwareProfile(
        name="MediaTek Dimensity 9400 APU",
        vendor="mediatek",
        npu_tops=50.0,
        simd_width=256,
        supported_dtypes=["float16", "int8", "int4", "mxfp4"],
        max_model_size_gb=12.0,
        export_format="tflite",
        npu_memory_bandwidth_gbps=100.0,
    ),
    # ── Generic fallback ───────────────────────────────────────────────────
    "generic-cpu": HardwareProfile(
        name="Generic CPU (ONNX)",
        vendor="generic",
        npu_tops=0.0,
        simd_width=256,
        supported_dtypes=["float32", "float16", "int8"],
        max_model_size_gb=32.0,
        export_format="onnx",
        npu_memory_bandwidth_gbps=0.0,
    ),
    "generic-arm-cpu": HardwareProfile(
        name="Generic ARM CPU (ONNX)",
        vendor="generic",
        npu_tops=0.0,
        simd_width=128,
        supported_dtypes=["float32", "float16", "int8", "int4"],
        max_model_size_gb=16.0,
        export_format="onnx",
        npu_memory_bandwidth_gbps=0.0,
    ),
}


def list_hardware_targets() -> List[str]:
    """Return all registered hardware target IDs.

    Returns:
        Sorted list of target ID strings.
    """
    return sorted(_HARDWARE_REGISTRY.keys())


def get_hardware_profile(target: str) -> HardwareProfile:
    """Return the :class:`HardwareProfile` for a given target ID.

    Args:
        target: Hardware target string, e.g. ``"apple-m4-npu"``.

    Raises:
        HardwareNotSupportedError: If *target* is not in the registry.
    """
    from nanonlp.exceptions import HardwareNotSupportedError

    if target not in _HARDWARE_REGISTRY:
        raise HardwareNotSupportedError(target)
    return _HARDWARE_REGISTRY[target]


def register_hardware(target_id: str, profile: HardwareProfile) -> None:
    """Register a custom hardware target.

    Args:
        target_id: Unique string key for this target.
        profile: :class:`HardwareProfile` describing the hardware.
    """
    _HARDWARE_REGISTRY[target_id] = profile
