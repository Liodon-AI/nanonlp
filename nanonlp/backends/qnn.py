"""
Qualcomm AI Hub / QNN export backend for Snapdragon Hexagon NPUs.

Exports to ``.bin`` (QNN serialized context) or ``.tflite`` via
the Qualcomm AI Hub cloud-compilation API.

Requirements:
    pip install nanonlp[qualcomm]
    # i.e. qai-hub>=0.10.0
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from nanonlp.backends.base import BaseExporter
from nanonlp.exceptions import ExportError

logger = logging.getLogger(__name__)

# Map NanoNLP hardware IDs to Qualcomm AI Hub device names
_QAI_DEVICE_MAP: Dict[str, str] = {
    "qualcomm-snapdragon-8-gen3": "Samsung Galaxy S24 (Family)",
    "qualcomm-snapdragon-8-gen4": "Samsung Galaxy S25 (Family)",
}


class QNNExporter(BaseExporter):
    """Export an optimized model to QNN / Qualcomm AI Hub format.

    Args:
        hardware_id: NanoNLP hardware target ID, used to select the
            correct Qualcomm device in AI Hub.
        use_cloud_compile: If True, use Qualcomm AI Hub cloud compilation
            (requires ``QAI_HUB_API_TOKEN`` env var).  If False, export
            to ONNX as a fallback.
    """

    def __init__(
        self,
        hardware_id: str = "qualcomm-snapdragon-8-gen3",
        use_cloud_compile: bool = False,
    ) -> None:
        self.hardware_id = hardware_id
        self.use_cloud_compile = use_cloud_compile

    @property
    def name(self) -> str:
        return "QNN"

    def is_available(self) -> bool:
        try:
            import qai_hub  # noqa: F401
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
        """Export model targeting a Snapdragon Hexagon NPU.

        If ``use_cloud_compile=True`` and ``qai-hub`` is available,
        submits the model to Qualcomm AI Hub for on-device profiling
        and downloads the compiled binary.

        Otherwise, produces a traced ONNX model with a ``.qnn.onnx``
        suffix that can be fed into the Qualcomm QNN SDK locally.
        """
        output_path = Path(output_path)

        if self.use_cloud_compile and self.is_available():
            return self._export_via_hub(model, output_path, tokenizer, sample_inputs, sequence_length)

        logger.warning(
            "qai-hub not installed or cloud compile disabled. "
            "Falling back to ONNX export. Install with: pip install nanonlp[qualcomm]"
        )
        return self._export_onnx_fallback(model, output_path, tokenizer, sample_inputs, sequence_length)

    def _export_via_hub(
        self,
        model: nn.Module,
        output_path: Path,
        tokenizer: Optional[Any],
        sample_inputs: Optional[Dict[str, Any]],
        sequence_length: int,
    ) -> Path:
        import qai_hub  # type: ignore[import]
        import os

        api_token = os.environ.get("QAI_HUB_API_TOKEN")
        if not api_token:
            raise ExportError(
                "QAI_HUB_API_TOKEN environment variable not set. "
                "Get your token at https://aihub.qualcomm.com"
            )

        device_name = _QAI_DEVICE_MAP.get(
            self.hardware_id, "Samsung Galaxy S24 (Family)"
        )
        device = qai_hub.Device(device_name)

        logger.info("Submitting model to Qualcomm AI Hub for device: %s", device_name)

        try:
            compile_job = qai_hub.submit_compile_job(
                model=model,
                device=device,
                name=output_path.stem,
            )
            compile_job.wait()
            target_model = compile_job.get_target_model()

            out_path = output_path.with_suffix(".bin")
            target_model.download(str(out_path))
            logger.info("QNN export complete: %s", out_path)
            return out_path
        except Exception as exc:
            raise ExportError(f"Qualcomm AI Hub compile failed: {exc}") from exc

    def _export_onnx_fallback(
        self,
        model: nn.Module,
        output_path: Path,
        tokenizer: Optional[Any],
        sample_inputs: Optional[Dict[str, Any]],
        sequence_length: int,
    ) -> Path:
        from nanonlp.backends.onnx import ONNXExporter

        onnx_path = output_path.with_suffix(".qnn.onnx")
        exporter = ONNXExporter()
        return exporter.export(
            model, onnx_path, tokenizer=tokenizer,
            sample_inputs=sample_inputs, sequence_length=sequence_length
        )
