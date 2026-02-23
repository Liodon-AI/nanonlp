"""Custom exceptions for NanoNLP."""

from __future__ import annotations


class NanoNLPError(Exception):
    """Base exception for all NanoNLP errors."""


class BudgetExceededError(NanoNLPError):
    """Raised when the model cannot fit within the specified memory budget."""

    def __init__(self, current_gb: float, budget_gb: float) -> None:
        self.current_gb = current_gb
        self.budget_gb = budget_gb
        super().__init__(
            f"Model size {current_gb:.2f} GB exceeds memory budget of {budget_gb:.2f} GB. "
            f"Try a smaller model, a tighter quantization scheme, or increase the budget."
        )


class AccuracyThresholdError(NanoNLPError):
    """Raised when optimization causes accuracy to drop below the configured threshold."""

    def __init__(self, current_perplexity: float, threshold: float) -> None:
        self.current_perplexity = current_perplexity
        self.threshold = threshold
        super().__init__(
            f"Model perplexity {current_perplexity:.2f} exceeds allowed threshold of {threshold:.2f}. "
            f"NanoNLP reverted to the previous best strategy. "
            f"Consider raising `max_perplexity_delta` or reducing pruning aggressiveness."
        )


class HardwareNotSupportedError(NanoNLPError):
    """Raised when the requested hardware target is not recognised."""

    def __init__(self, target: str) -> None:
        self.target = target
        super().__init__(
            f"Hardware target '{target}' is not supported. "
            f"Call `nanonlp.list_hardware_targets()` for available options."
        )


class ExportError(NanoNLPError):
    """Raised when model export fails."""
