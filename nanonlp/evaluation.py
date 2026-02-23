"""
Perplexity measurement for the safety-valve mechanism.

Used to detect when optimization has degraded model quality beyond
the user-specified ``max_perplexity_delta`` threshold, triggering
automatic strategy fallback.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def compute_perplexity(
    model: nn.Module,
    batches: List[Dict[str, torch.Tensor]],
    device: Optional[torch.device] = None,
    max_batches: int = 32,
) -> float:
    """Compute language-model perplexity over a set of calibration batches.

    Args:
        model: Model to evaluate (must output a ``loss`` when labels are provided).
        batches: List of tokenized input dicts.  Each dict must have
                 ``input_ids`` and ``attention_mask``.
        device: Torch device.  Defaults to model's first parameter device.
        max_batches: Cap on number of batches to evaluate (for speed).

    Returns:
        Perplexity score (lower is better).  Returns ``float('inf')`` if
        evaluation cannot be completed.
    """
    if not batches:
        return float("inf")

    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for batch in batches[:max_batches]:
            try:
                batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
                # Add labels so the model returns loss
                if "labels" not in batch:
                    batch["labels"] = batch["input_ids"].clone()

                out = model(**batch)
                loss = out.loss
                if loss is None or torch.isnan(loss) or torch.isinf(loss):
                    continue

                n_tokens = batch["attention_mask"].sum().item()
                total_loss += loss.item() * n_tokens
                total_tokens += n_tokens
            except Exception as exc:  # noqa: BLE001
                logger.debug("Perplexity eval batch error: %s", exc)
                continue

    if total_tokens == 0:
        return float("inf")

    avg_loss = total_loss / total_tokens
    return math.exp(min(avg_loss, 20.0))  # Cap to avoid overflow
