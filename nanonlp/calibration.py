"""
Calibration dataset utilities.

Loads and tokenizes calibration data from either a HuggingFace Hub dataset
name or a list of raw strings provided by the user.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Union

import torch

logger = logging.getLogger(__name__)


def load_calibration_batches(
    calibration_data: Union[str, List[str]],
    tokenizer,
    batch_size: int = 4,
    max_length: int = 512,
    num_samples: int = 256,
    seed: int = 42,
) -> List[Dict[str, torch.Tensor]]:
    """Load and tokenize calibration data.

    Args:
        calibration_data: Either a HuggingFace Hub dataset name (e.g.
            ``"wikitext-2"``) or a list of plain-text strings.
        tokenizer: HuggingFace tokenizer compatible with the model.
        batch_size: Samples per batch tensor.
        max_length: Maximum token sequence length.
        num_samples: Total calibration samples to use.
        seed: Random seed for sample selection.

    Returns:
        List of tokenized batch dicts, each with ``input_ids`` and
        ``attention_mask`` tensors of shape ``(batch_size, max_length)``.
    """
    texts: List[str] = []

    if isinstance(calibration_data, list):
        texts = calibration_data[:num_samples]
        logger.info("Using %d user-provided calibration strings.", len(texts))
    else:
        texts = _load_hub_dataset(calibration_data, num_samples=num_samples, seed=seed)

    if not texts:
        logger.warning("No calibration texts found – returning empty list.")
        return []

    if tokenizer is None:
        logger.warning("No tokenizer provided – cannot tokenize calibration data.")
        return []

    batches: List[Dict[str, torch.Tensor]] = []

    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        try:
            enc = tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            batches.append(dict(enc))
        except Exception as exc:  # noqa: BLE001
            logger.debug("Tokenization error for batch %d: %s", i // batch_size, exc)

    logger.info("Created %d calibration batches (batch_size=%d).", len(batches), batch_size)
    return batches


def _load_hub_dataset(
    dataset_name: str,
    num_samples: int,
    seed: int,
    split: str = "train",
) -> List[str]:
    """Load text samples from a HuggingFace Hub dataset."""
    try:
        from datasets import load_dataset  # type: ignore[import]
    except ImportError:
        logger.error(
            "'datasets' package not installed.  Install with: pip install datasets"
        )
        return []

    _DATASET_CONFIG: Dict[str, Dict] = {
        "wikitext-2": {"path": "wikitext", "name": "wikitext-2-raw-v1", "text_col": "text"},
        "wikitext-103": {"path": "wikitext", "name": "wikitext-103-raw-v1", "text_col": "text"},
        "c4": {"path": "c4", "name": "en", "text_col": "text"},
        "pile": {"path": "EleutherAI/pile", "name": None, "text_col": "text"},
        "ptb": {"path": "ptb_text_only", "name": "penn_treebank", "text_col": "sentence"},
    }

    cfg = _DATASET_CONFIG.get(dataset_name)
    if cfg is None:
        # Try to load directly as a path
        logger.info("Loading unknown dataset '%s' directly from Hub.", dataset_name)
        cfg = {"path": dataset_name, "name": None, "text_col": "text"}

    try:
        kwargs = {"split": split, "streaming": True}
        if cfg.get("name"):
            kwargs["name"] = cfg["name"]

        ds = load_dataset(cfg["path"], **kwargs)
        ds = ds.shuffle(seed=seed, buffer_size=10_000)

        texts = []
        text_col = cfg.get("text_col", "text")
        for row in ds.take(num_samples * 2):  # over-sample to account for empty strings
            t = row.get(text_col, "")
            if isinstance(t, str) and len(t.strip()) > 50:
                texts.append(t.strip())
            if len(texts) >= num_samples:
                break

        logger.info("Loaded %d calibration texts from '%s'.", len(texts), dataset_name)
        return texts

    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to load dataset '%s': %s", dataset_name, exc)
        return []
