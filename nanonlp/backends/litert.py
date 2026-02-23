"""
LiteRT (formerly TensorFlow Lite) export backend for Android / Google Tensor NPUs.

Exports to ``.tflite`` format using the ``ai-edge-torch`` bridge that converts
PyTorch models directly to LiteRT without requiring a TensorFlow graph.

Requirements:
    pip install nanonlp[litert]
    # i.e. ai-edge-torch>=0.2.0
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


class LiteRTExporter(BaseExporter):
    """Export an optimized model to Google LiteRT (``.tflite``) format.

    Args:
        quantize_for_inference: Apply post-training integer quantization in the
            exported flatbuffer for further size reduction.
    """

    def __init__(self, quantize_for_inference: bool = True) -> None:
        self.quantize_for_inference = quantize_for_inference

    @property
    def name(self) -> str:
        return "LiteRT"

    def is_available(self) -> bool:
        try:
            import ai_edge_torch  # noqa: F401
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
        """Export model to ``.tflite`` flatbuffer.

        Args:
            model: Optimized PyTorch model.
            output_path: Destination path (should end in ``.tflite``).
            tokenizer: HuggingFace tokenizer for generating trace inputs.
            sample_inputs: Pre-built sample inputs dict.
            sequence_length: Sequence length for traced shape.

        Returns:
            Path to the ``.tflite`` file.
        """
        if not self.is_available():
            raise ExportError(
                "ai-edge-torch is not installed. Install with: pip install nanonlp[litert]"
            )

        import ai_edge_torch  # type: ignore[import]

        output_path = Path(output_path)
        if not output_path.suffix:
            output_path = output_path.with_suffix(".tflite")

        logger.info("Exporting to LiteRT: %s", output_path)

        inputs = self._make_sample_inputs(model, tokenizer, sample_inputs, sequence_length)

        model.eval()
        try:
            edge_model = ai_edge_torch.convert(model, sample_kwargs=None, sample_args=inputs)
            if self.quantize_for_inference:
                # Dynamic-range quantization (free at export time)
                edge_model = ai_edge_torch.quantize(edge_model, "dynamic")
            edge_model.export(str(output_path))
        except Exception as exc:
            raise ExportError(f"LiteRT export failed: {exc}") from exc

        logger.info("LiteRT export complete: %s", output_path)
        return output_path

    def _make_sample_inputs(
        self,
        model: nn.Module,
        tokenizer: Optional[Any],
        sample_inputs: Optional[Dict[str, Any]],
        sequence_length: int,
    ) -> Tuple[torch.Tensor, ...]:
        if sample_inputs is not None:
            return tuple(
                v.to("cpu") if isinstance(v, torch.Tensor) else v
                for v in sample_inputs.values()
            )
        if tokenizer is not None:
            enc = tokenizer(
                "Hello, world!",
                return_tensors="pt",
                padding="max_length",
                max_length=sequence_length,
                truncation=True,
            )
            return (enc["input_ids"], enc["attention_mask"])
        vocab_size = getattr(getattr(model, "config", None), "vocab_size", 32000)
        input_ids = torch.randint(0, vocab_size, (1, sequence_length))
        attention_mask = torch.ones(1, sequence_length, dtype=torch.long)
        return (input_ids, attention_mask)
