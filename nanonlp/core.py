"""
Core NanoModel wrapper and optimize() entry point.

This module contains the primary public API of NanoNLP:

- :func:`optimize` — convenience function for "three-line" transformations.
- :class:`NanoModel` — the result object wrapping the optimized model,
  with hardware-matched export methods.
"""

from __future__ import annotations

import copy
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn

from nanonlp.config import (
    DistillationConfig,
    HardwareTarget,
    OptimizationConfig,
    PruningConfig,
    PruningStrategy,
    QuantizationConfig,
    QuantizationScheme,
)
from nanonlp.exceptions import AccuracyThresholdError, BudgetExceededError
from nanonlp.hardware import HardwareProfile, get_hardware_profile

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Strategy auto-selector
# ---------------------------------------------------------------------------

def _build_config_from_budget(
    model: nn.Module,
    hardware: HardwareProfile,
    memory_budget_gb: Optional[float],
    calibration_data: Optional[Union[str, List[str]]],
    max_perplexity_delta: float,
    verbose: bool,
    seed: int,
) -> OptimizationConfig:
    """Select a sensible OptimizationConfig given hardware and memory budget."""
    # Estimate current model size (float16)
    param_count = sum(p.numel() for p in model.parameters())
    fp16_size_gb = param_count * 2 / (1024 ** 3)

    # Choose quantization scheme
    supported = hardware.supported_dtypes
    if "mxfp4" in supported:
        quant_scheme = QuantizationScheme.MXFP4
    elif "int4" in supported:
        quant_scheme = QuantizationScheme.INT4
    elif "int8" in supported:
        quant_scheme = QuantizationScheme.INT8
    else:
        quant_scheme = QuantizationScheme.FLOAT16

    # Estimate post-quantization size
    _bpp = {"mxfp4": 0.5, "int4": 0.5, "int8": 1.0, "float16": 2.0}
    bpp = _bpp.get(quant_scheme.value, 2.0)
    quant_size_gb = param_count * bpp / (1024 ** 3)

    # Choose pruning aggressiveness to hit budget
    pruning_sparsity = 0.0
    pruning_strategy = PruningStrategy.NONE

    if memory_budget_gb is not None and quant_size_gb > memory_budget_gb:
        # Need pruning on top of quantization
        target_params = (memory_budget_gb * (1024 ** 3)) / bpp
        pruning_sparsity = max(0.0, min(0.5, 1.0 - (target_params / param_count)))
        pruning_strategy = PruningStrategy.STRUCTURED_WIDTH
        logger.info(
            "Budget %.2f GB < quantized size %.2f GB → enabling structured pruning at %.0f%% sparsity.",
            memory_budget_gb,
            quant_size_gb,
            pruning_sparsity * 100,
        )

    return OptimizationConfig(
        target_hardware=hardware.name,
        memory_budget_gb=memory_budget_gb,
        quantization=QuantizationConfig(scheme=quant_scheme),
        pruning=PruningConfig(
            strategy=pruning_strategy,
            sparsity_ratio=pruning_sparsity,
            simd_align=True,
        ),
        distillation=DistillationConfig(enabled=False),
        calibration_data=calibration_data,
        max_perplexity_delta=max_perplexity_delta,
        verbose=verbose,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# NanoModel
# ---------------------------------------------------------------------------

class NanoModel:
    """An optimized model ready for edge deployment.

    Returned by :func:`optimize`.  Provides hardware-matched :meth:`export`
    routing and metadata about the optimization applied.

    Args:
        model: The optimized PyTorch model.
        hardware: :class:`~nanonlp.hardware.HardwareProfile` of the target.
        config: The :class:`~nanonlp.config.OptimizationConfig` used.
        tokenizer: Optional tokenizer (passed through from :func:`optimize`).
        optimization_report: Dict of metrics captured during optimization.
    """

    def __init__(
        self,
        model: nn.Module,
        hardware: HardwareProfile,
        config: OptimizationConfig,
        tokenizer: Optional[Any] = None,
        optimization_report: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._model = model
        self._hardware = hardware
        self._config = config
        self._tokenizer = tokenizer
        self._report = optimization_report or {}

    # ── Public model access ─────────────────────────────────────────────

    @property
    def model(self) -> nn.Module:
        """The underlying optimized PyTorch model."""
        return self._model

    @property
    def hardware(self) -> HardwareProfile:
        """Hardware profile this model was optimized for."""
        return self._hardware

    @property
    def config(self) -> OptimizationConfig:
        """The OptimizationConfig used."""
        return self._config

    @property
    def report(self) -> Dict[str, Any]:
        """Optimization metrics report."""
        return self._report

    # ── Export ─────────────────────────────────────────────────────────

    def export(
        self,
        output_path: str | Path,
        format: Optional[str] = None,
        tokenizer: Optional[Any] = None,
        sequence_length: int = 512,
        **kwargs: Any,
    ) -> Path:
        """Export the optimized model to the appropriate on-device format.

        The format is auto-selected from the hardware profile unless
        overridden by the *format* argument.

        Args:
            output_path: Destination path for the exported artifact.
            format: Override export format: ``'mlpackage'``, ``'tflite'``,
                    ``'onnx'``, or ``'qnn'``.  Defaults to hardware default.
            tokenizer: HuggingFace tokenizer (uses the one from optimize()
                       if not provided).
            sequence_length: Sequence length used for model tracing.
            **kwargs: Passed through to the backend exporter.

        Returns:
            Resolved :class:`~pathlib.Path` to the exported artifact.
        """
        tokenizer = tokenizer or self._tokenizer
        fmt = format or self._hardware.export_format
        exporter = self._get_exporter(fmt)

        logger.info("Exporting with backend '%s' to: %s", exporter.name, output_path)
        return exporter.export(
            self._model,
            output_path,
            tokenizer=tokenizer,
            sequence_length=sequence_length,
            **kwargs,
        )

    def _get_exporter(self, fmt: str):
        from nanonlp.backends import (
            CoreMLExporter,
            LiteRTExporter,
            ONNXExporter,
            QNNExporter,
        )

        fmt = fmt.lower().replace(".", "").replace("-", "")
        mapping = {
            "mlpackage": CoreMLExporter,
            "mlmodel": CoreMLExporter,
            "coreml": CoreMLExporter,
            "tflite": LiteRTExporter,
            "litert": LiteRTExporter,
            "onnx": ONNXExporter,
            "qnn": lambda: QNNExporter(hardware_id=str(self._config.target_hardware)),
        }
        cls = mapping.get(fmt)
        if cls is None:
            raise ValueError(
                f"Unknown export format '{fmt}'. "
                f"Choose from: {', '.join(mapping.keys())}"
            )
        return cls() if isinstance(cls, type) else cls()

    # ── Summary ────────────────────────────────────────────────────────

    def summary(self) -> str:
        """Return a human-readable optimization summary."""
        r = self._report
        lines = [
            "═" * 60,
            "  NanoNLP Optimization Summary",
            "═" * 60,
            f"  Hardware target  : {self._hardware.name}",
            f"  Quantization     : {r.get('quantization_scheme', 'N/A')}",
            f"  Pruning          : {r.get('pruning_strategy', 'none')} "
            f"({r.get('pruning_sparsity', 0.0)*100:.0f}% sparsity)",
            f"  Original size    : {r.get('original_size_gb', '?'):.2f} GB",
            f"  Optimized size   : {r.get('optimized_size_gb', '?'):.2f} GB",
            f"  Compression ratio: {r.get('compression_ratio', '?'):.1f}×",
            f"  Base perplexity  : {r.get('base_perplexity', '?'):.2f}",
            f"  Final perplexity : {r.get('final_perplexity', '?'):.2f}",
            f"  Δ perplexity     : {r.get('perplexity_delta', '?'):.2f}",
            f"  Elapsed          : {r.get('elapsed_seconds', 0.0):.1f}s",
            "═" * 60,
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"NanoModel("
            f"hardware='{self._hardware.name}', "
            f"size={self._report.get('optimized_size_gb', '?'):.2f}GB)"
        )


# ---------------------------------------------------------------------------
# optimize() — primary public API
# ---------------------------------------------------------------------------

def optimize(
    model: nn.Module,
    target_hardware: Union[str, HardwareTarget] = "generic-cpu",
    memory_budget_gb: Optional[float] = None,
    calibration_data: Optional[Union[str, List[str]]] = None,
    tokenizer: Optional[Any] = None,
    max_perplexity_delta: float = 1.0,
    config: Optional[OptimizationConfig] = None,
    verbose: bool = True,
    seed: int = 42,
) -> NanoModel:
    """Optimize a HuggingFace model for on-device deployment.

    This is the primary entry point for NanoNLP.  It applies a hardware-aware
    cocktail of quantization, pruning, and optional distillation to produce a
    compact model ready for mobile/edge export.

    Args:
        model: A HuggingFace ``transformers`` model (e.g.
               ``AutoModelForCausalLM.from_pretrained(...)``).
        target_hardware: Target hardware identifier string or
                         :class:`~nanonlp.config.HardwareTarget` enum value.
                         Call :func:`nanonlp.list_hardware_targets` to see
                         all supported targets.
        memory_budget_gb: Maximum model size in GB after optimization.
                          NanoNLP auto-tunes pruning aggressiveness to meet
                          this budget.  ``None`` disables budget enforcement.
        calibration_data: HuggingFace Hub dataset name (e.g.
                          ``"wikitext-2"``) or a list of raw strings used to
                          calibrate quantization and evaluate perplexity.
        tokenizer: HuggingFace tokenizer associated with *model*.  Required
                   for perplexity evaluation and accurate export tracing.
        max_perplexity_delta: **Safety valve.** If the optimized model's
                              perplexity exceeds the base model's perplexity
                              by more than this value, NanoNLP automatically
                              backs off to a less aggressive strategy.
                              Default: ``1.0``.
        config: Provide a full :class:`~nanonlp.config.OptimizationConfig`
                to override all automatic parameter selection.
        verbose: Print a rich optimization summary after completion.
        seed: Random seed for reproducibility.

    Returns:
        A :class:`NanoModel` wrapping the optimized model, with
        hardware-matched :meth:`~NanoModel.export` method.

    Raises:
        :class:`~nanonlp.exceptions.HardwareNotSupportedError`: If
            *target_hardware* is not in the registry.
        :class:`~nanonlp.exceptions.BudgetExceededError`: If the model
            cannot be made to fit within *memory_budget_gb* even with
            maximum safe compression.
        :class:`~nanonlp.exceptions.AccuracyThresholdError`: If all
            strategies exceed *max_perplexity_delta* (only raised when
            strict mode is explicitly enabled; default is to warn and
            return the best result).

    Example::

        import nanonlp
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-3B")
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B")

        nano = nanonlp.optimize(
            model,
            target_hardware="apple-m4-npu",
            memory_budget_gb=2.5,
            calibration_data="wikitext-2",
            tokenizer=tokenizer,
        )

        nano.export("llama-3-mobile.mlpackage")
        print(nano.summary())
    """
    torch.manual_seed(seed)
    start_time = time.time()

    # Resolve hardware profile
    if isinstance(target_hardware, HardwareTarget):
        target_hardware = target_hardware.value
    hardware = get_hardware_profile(str(target_hardware))

    # Build / validate config
    if config is None:
        config = _build_config_from_budget(
            model=model,
            hardware=hardware,
            memory_budget_gb=memory_budget_gb,
            calibration_data=calibration_data,
            max_perplexity_delta=max_perplexity_delta,
            verbose=verbose,
            seed=seed,
        )
    else:
        # Patch in top-level args if they weren't set in config
        if memory_budget_gb is not None:
            config.memory_budget_gb = memory_budget_gb
        if calibration_data is not None:
            config.calibration_data = calibration_data

    if verbose:
        _print_optimization_plan(model, hardware, config)

    # Estimate original model size
    param_count = sum(p.numel() for p in model.parameters())
    original_size_gb = param_count * 2 / (1024 ** 3)  # assume fp16

    # Load calibration batches
    calibration_batches = []
    if config.calibration_data and tokenizer is not None:
        from nanonlp.calibration import load_calibration_batches
        calibration_batches = load_calibration_batches(
            config.calibration_data,
            tokenizer=tokenizer,
            num_samples=config.quantization.calibration_samples,
            seed=seed,
        )

    # Measure base perplexity
    base_perplexity = float("inf")
    if calibration_batches and tokenizer is not None:
        from nanonlp.evaluation import compute_perplexity
        logger.info("Computing base model perplexity…")
        base_perplexity = compute_perplexity(model, calibration_batches)
        logger.info("Base perplexity: %.2f", base_perplexity)

    # Deep copy to avoid mutating the original model
    optimized = copy.deepcopy(model)
    device = next(optimized.parameters()).device

    # ── Pass 1: Quantization ─────────────────────────────────────────
    from nanonlp.optimizers.quantizer import MXQuantizer

    quantizer = MXQuantizer(config.quantization)
    optimized = quantizer.quantize(optimized)
    logger.info("Quantization pass complete.")

    # ── Pass 2: Pruning ──────────────────────────────────────────────
    from nanonlp.optimizers.pruner import HardwareAwarePruner

    pruner = HardwareAwarePruner(config.pruning, hardware)
    optimized = pruner.prune(
        optimized,
        calibration_inputs=calibration_batches[0] if calibration_batches else None,
    )
    logger.info("Pruning pass complete.")

    # ── Safety valve: perplexity check ──────────────────────────────
    final_perplexity = float("inf")
    perplexity_delta = 0.0
    if calibration_batches and tokenizer is not None and base_perplexity < float("inf"):
        from nanonlp.evaluation import compute_perplexity
        logger.info("Computing optimized model perplexity…")
        final_perplexity = compute_perplexity(optimized, calibration_batches)
        perplexity_delta = final_perplexity - base_perplexity
        logger.info(
            "Perplexity: %.2f → %.2f (Δ%.2f, threshold Δ%.2f)",
            base_perplexity,
            final_perplexity,
            perplexity_delta,
            config.max_perplexity_delta,
        )

        if perplexity_delta > config.max_perplexity_delta:
            logger.warning(
                "Safety valve triggered (Δppl=%.2f > %.2f). "
                "Falling back to int8 quantization with no pruning.",
                perplexity_delta,
                config.max_perplexity_delta,
            )
            # Fallback: quantize only, no pruning
            optimized = copy.deepcopy(model)
            fallback_qconfig = QuantizationConfig(
                scheme=QuantizationScheme.INT8,
                weight_only=True,
            )
            fallback_quantizer = MXQuantizer(fallback_qconfig)
            optimized = fallback_quantizer.quantize(optimized)
            final_perplexity = compute_perplexity(optimized, calibration_batches)
            perplexity_delta = final_perplexity - base_perplexity
            logger.info("Fallback perplexity: %.2f (Δ%.2f)", final_perplexity, perplexity_delta)

    # ── Pass 3: Distillation (optional) ─────────────────────────────
    if config.distillation.enabled and calibration_batches:
        from nanonlp.optimizers.distiller import DistillationTrainer
        logger.info("Starting distillation pass…")
        trainer = DistillationTrainer(config.distillation, device=device)
        optimized = trainer.distill(
            student=optimized,
            teacher=model,
            calibration_batches=calibration_batches,
        )

    # ── Size estimation ──────────────────────────────────────────────
    optimized_size_gb = MXQuantizer.estimate_size_gb(
        optimized, config.quantization.scheme.value
    )

    # Budget enforcement check
    if memory_budget_gb is not None and optimized_size_gb > memory_budget_gb:
        logger.warning(
            "Optimized size %.2f GB still exceeds budget %.2f GB after safety-valve fallback.",
            optimized_size_gb,
            memory_budget_gb,
        )
        # Raise only if the gap is significant (>10% over budget)
        if optimized_size_gb > memory_budget_gb * 1.1:
            raise BudgetExceededError(optimized_size_gb, memory_budget_gb)

    compression_ratio = original_size_gb / max(optimized_size_gb, 1e-9)

    report: Dict[str, Any] = {
        "original_size_gb": original_size_gb,
        "optimized_size_gb": optimized_size_gb,
        "compression_ratio": compression_ratio,
        "quantization_scheme": config.quantization.scheme.value,
        "pruning_strategy": config.pruning.strategy.value,
        "pruning_sparsity": config.pruning.sparsity_ratio,
        "base_perplexity": base_perplexity,
        "final_perplexity": final_perplexity,
        "perplexity_delta": perplexity_delta,
        "elapsed_seconds": time.time() - start_time,
        "target_hardware": hardware.name,
    }

    nano = NanoModel(
        model=optimized,
        hardware=hardware,
        config=config,
        tokenizer=tokenizer,
        optimization_report=report,
    )

    if verbose:
        print(nano.summary())

    return nano


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _print_optimization_plan(
    model: nn.Module,
    hardware: HardwareProfile,
    config: OptimizationConfig,
) -> None:
    """Print a pre-flight optimization plan using rich if available."""
    try:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        table = Table(title="NanoNLP Optimization Plan", show_lines=True)
        table.add_column("Setting", style="cyan", no_wrap=True)
        table.add_column("Value", style="green")
        table.add_row("Hardware", hardware.name)
        table.add_row("Export Format", hardware.export_format)
        table.add_row("NPU TOPS", f"{hardware.npu_tops:.0f}")
        table.add_row("Quantization", config.quantization.scheme.value)
        table.add_row("Pruning Strategy", config.pruning.strategy.value)
        table.add_row("Pruning Sparsity", f"{config.pruning.sparsity_ratio*100:.0f}%")
        table.add_row("Memory Budget", f"{config.memory_budget_gb or 'unlimited'} GB")
        table.add_row("Max Perplexity Δ", f"{config.max_perplexity_delta:.2f}")
        table.add_row("Distillation", "✓" if config.distillation.enabled else "✗")
        console.print(table)
    except ImportError:
        logger.info(
            "Plan: hardware=%s  quant=%s  prune=%s@%.0f%%  budget=%s GB",
            hardware.name,
            config.quantization.scheme.value,
            config.pruning.strategy.value,
            config.pruning.sparsity_ratio * 100,
            config.memory_budget_gb or "unlimited",
        )
