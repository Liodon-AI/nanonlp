"""
ONNX export backend — universal fallback for any hardware.

Exports to ``.onnx`` format compatible with ONNXRuntime, OpenVINO,
TensorRT, and other inference engines.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from nanonlp.backends.base import BaseExporter
from nanonlp.exceptions import ExportError

logger = logging.getLogger(__name__)


class ONNXExporter(BaseExporter):
    """Export an optimized model to ONNX format.

    Args:
        opset_version: ONNX opset version to target (default 17).
        dynamic_axes: Dynamic axis configuration for variable-length sequences.
            If None, defaults to allowing dynamic batch and sequence dimensions.
    """

    def __init__(
        self,
        opset_version: int = 17,
        dynamic_axes: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.opset_version = opset_version
        self.dynamic_axes = dynamic_axes or {
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "output": {0: "batch", 1: "sequence"},
        }

    @property
    def name(self) -> str:
        return "ONNX"

    def is_available(self) -> bool:
        try:
            import onnx  # noqa: F401
            return True
        except ImportError:
            return False

    def export(
        self,
        model: nn.Module,
        output_path: str | Path,
        tokenizer: Optional[Any] = None,
        sample_inputs: Optional[Dict[str, Any]] = None,
        sequence_length: int = 512,
        **kwargs: Any,
    ) -> Path:
        """Export model to ONNX.

        Args:
            model: Optimized PyTorch model.
            output_path: Destination path (should end in ``.onnx``).
            tokenizer: HuggingFace tokenizer for generating trace inputs.
            sample_inputs: Pre-built sample inputs dict.
            sequence_length: Sequence length for traced shape.

        Returns:
            Path to the ``.onnx`` file.
        """
        output_path = Path(output_path)
        if not output_path.suffix:
            output_path = output_path.with_suffix(".onnx")

        logger.info("Exporting to ONNX (opset %d): %s", self.opset_version, output_path)

        inputs, input_names = self._make_sample_inputs(
            model, tokenizer, sample_inputs, sequence_length
        )

        model.eval()
        try:
            torch.onnx.export(
                model,
                inputs,
                str(output_path),
                opset_version=self.opset_version,
                input_names=input_names,
                output_names=["logits"],
                dynamic_axes=self.dynamic_axes,
                do_constant_folding=True,
            )
        except Exception as exc:
            raise ExportError(f"ONNX export failed: {exc}") from exc

        # Validate if onnx is available
        try:
            import onnx  # type: ignore[import]
            onnx.checker.check_model(str(output_path))
            logger.info("ONNX model validation passed.")
        except ImportError:
            logger.warning("onnx not installed – skipping model validation.")
        except Exception as exc:
            logger.warning("ONNX validation warning: %s", exc)

        logger.info("ONNX export complete: %s", output_path)
        return output_path

    def _make_sample_inputs(
        self,
        model: nn.Module,
        tokenizer: Optional[Any],
        sample_inputs: Optional[Dict[str, Any]],
        sequence_length: int,
    ) -> Tuple[Tuple[torch.Tensor, ...], list]:
        if sample_inputs is not None:
            tensors = tuple(
                v.to("cpu") if isinstance(v, torch.Tensor) else v
                for v in sample_inputs.values()
            )
            return tensors, list(sample_inputs.keys())

        if tokenizer is not None:
            enc = tokenizer(
                "Hello, world!",
                return_tensors="pt",
                padding="max_length",
                max_length=sequence_length,
                truncation=True,
            )
            return (enc["input_ids"], enc["attention_mask"]), ["input_ids", "attention_mask"]

        vocab_size = getattr(getattr(model, "config", None), "vocab_size", 32000)
        input_ids = torch.randint(0, vocab_size, (1, sequence_length))
        attention_mask = torch.ones(1, sequence_length, dtype=torch.long)
        return (input_ids, attention_mask), ["input_ids", "attention_mask"]
