"""
Knowledge distillation pass for NanoNLP.

After pruning/quantization, an optional distillation fine-tuning step
recovers accuracy by having the optimized (student) model learn from
the original (teacher) model's soft-probability distributions.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanonlp.config import DistillationConfig

logger = logging.getLogger(__name__)


class DistillationTrainer:
    """Run a lightweight distillation pass after compression.

    Args:
        config: :class:`~nanonlp.config.DistillationConfig` settings.
        device: Torch device for training (defaults to model's current device).
    """

    def __init__(
        self,
        config: DistillationConfig,
        device: Optional[torch.device] = None,
    ) -> None:
        self.config = config
        self.device = device or torch.device("cpu")

    def distill(
        self,
        student: nn.Module,
        teacher: nn.Module,
        calibration_batches: List[Dict[str, torch.Tensor]],
    ) -> nn.Module:
        """Fine-tune *student* to mimic *teacher* output distributions.

        Args:
            student: The compressed (pruned + quantized) model.
            teacher: The original full-precision model.
            calibration_batches: List of tokenized input dicts used for
                                  training.  Each dict should contain at
                                  least ``input_ids`` and ``attention_mask``.

        Returns:
            The fine-tuned student model.
        """
        if not self.config.enabled:
            return student

        if not calibration_batches:
            logger.warning("No calibration batches available – skipping distillation.")
            return student

        logger.info(
            "Starting distillation: epochs=%d  lr=%.2e  alpha=%.2f  T=%.1f",
            self.config.num_epochs,
            self.config.learning_rate,
            self.config.alpha,
            self.config.temperature,
        )

        student.train()
        teacher.eval()
        teacher.requires_grad_(False)

        optimizer = torch.optim.AdamW(
            student.parameters(), lr=self.config.learning_rate, weight_decay=0.01
        )

        T = self.config.temperature
        alpha = self.config.alpha
        total_steps = self.config.num_epochs * len(calibration_batches)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

        global_step = 0
        for epoch in range(self.config.num_epochs):
            epoch_loss = 0.0
            for batch in calibration_batches:
                batch = {k: v.to(self.device) for k, v in batch.items()}

                with torch.no_grad():
                    teacher_out = teacher(**batch)
                teacher_logits = teacher_out.logits  # (B, seq, vocab)

                student_out = student(**batch)
                student_logits = student_out.logits

                # Hard-label cross-entropy loss
                shift_logits = student_logits[:, :-1, :].contiguous()
                shift_labels = batch["input_ids"][:, 1:].contiguous()
                hard_loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )

                # Soft-label KL divergence loss
                soft_student = F.log_softmax(student_logits / T, dim=-1)
                soft_teacher = F.softmax(teacher_logits / T, dim=-1)
                kl_loss = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (T ** 2)

                loss = (1 - alpha) * hard_loss + alpha * kl_loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                epoch_loss += loss.item()
                global_step += 1

            logger.info(
                "Distillation epoch %d/%d  avg_loss=%.4f",
                epoch + 1,
                self.config.num_epochs,
                epoch_loss / max(1, len(calibration_batches)),
            )

        student.eval()
        logger.info("Distillation complete.")
        return student
