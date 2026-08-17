"""
Custom metrics module template for gpt2-custom framework.

Copy this file to custom/custom_metrics.py and modify as needed.
Set in configs/model_parameters.yml:
    custom_metrics: custom/custom_metrics.py

Changes to this file do NOT invalidate the tokenized dataset cache.
"""

import numpy as np
from transformers import PreTrainedTokenizer, EvalPrediction

# ═══════════════════════════════════════════════════════════════════════════════
# Module-level config variables (read by the framework)
# ═══════════════════════════════════════════════════════════════════════════════

# Metric used for best model selection and early stopping
metric_for_best_model: str = "eval_loss"
greater_is_better: bool = False

# ── Runtime-injected attributes ──────────────────────────────────────────────
# The framework attaches these to this module (``sys.modules[__name__]``) so
# compute_metrics can reach them.  Access them via ``sys.modules[__name__].<attr>``.
#
# Always present when ``custom_metrics`` is configured:
#   tokenizer: PreTrainedTokenizer   — the tokenizer used for training
#
# Present only when ``compute_metrics`` is defined:
#   model:         the model under evaluation   (set at eval time, not import)
#   device:        torch.device of that model   (set at eval time)
#   eval_dataset:  the val split (sharded per rank in DDP)
#
#   Autoregressive (AR) generation knobs, read from model_parameters.yml:
#   ar_temperature:     float
#   ar_max_new_tokens:  int
#   ar_batch_size:      int
#   ar_start_token:     str | None   — None when unset in the config
#   ar_stop_token:      str | None   — None when unset in the config

# ═══════════════════════════════════════════════════════════════════════════════
# preprocess_logits_for_metrics
# ═══════════════════════════════════════════════════════════════════════════════

# def preprocess_logits_for_metrics(logits, labels):
#     """Convert logits to token ids to reduce memory during evaluation."""
#     return logits.argmax(dim=-1)

# ═══════════════════════════════════════════════════════════════════════════════
# compute_metrics — Custom evaluation metrics
# ═══════════════════════════════════════════════════════════════════════════════

# def compute_metrics(eval_pred: EvalPrediction) -> dict[str, float]:
#     """
#     Custom metric computation.
#
#     Access the tokenizer via:
#         import sys
#         _tokenizer = sys.modules[__name__].tokenizer
#
#     Args:
#         eval_pred: contains .predictions and .label_ids (numpy arrays)
#
#     Returns:
#         dict of metric_name -> value
#     """
#     pass
