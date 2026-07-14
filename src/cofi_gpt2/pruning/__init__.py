"""
CoFi structural (physical) pruning for GPT-2.

This subpackage is a port of the official Princeton-NLP CoFiPruning
implementation (originally written for BERT/RoBERTa) to GPT-2, following the
same additive design as ``cofi_distilbert.pruning``: nothing here is
imported by ``run_sweep.py``, ``cofi.py``, ``data.py`` or ``metrics.py``, so
the existing activation-masking training pipeline is unaffected unless a
caller explicitly opts in to this module.

Where the existing ``cofi_gpt2.cofi`` module implements *activation
masking* (forward hooks that zero out activations at inference time, leaving
every weight tensor at its original size), this subpackage implements *real*
structural pruning: attention heads, FFN intermediate neurons, and whole
hidden-state columns are physically removed from the weight tensors, so the
resulting checkpoint is smaller on disk and faster to run.

Public API:
    - ``config_shim.load_cofi_config``: build a GPT2Config with the extra
      attributes CoFi's model classes expect.
    - ``l0_module.GPT2L0Module``: Hard-Concrete L0 gate module that produces
      the same ``zs`` dict keys as the official BERT L0Module (``hidden_z``,
      ``head_z``, ``head_layer_z``, ``intermediate_z``, ``mlp_z``).
    - ``modeling_gpt2.CoFiGPT2ForSequenceClassification``: a GPT-2 classifier
      whose forward pass accepts those ``zs`` for differentiable soft
      masking during CoFi training.
    - ``cofi_utils``: physical head/FFN/hidden pruning, compact model
      generation, export, and loading.
"""

from cofi_gpt2.pruning.config_shim import edit_config, load_cofi_config
from cofi_gpt2.pruning.l0_module import GPT2L0Module
from cofi_gpt2.pruning.modeling_gpt2 import (
    CoFiGPT2ForSequenceClassification,
    CoFiGPT2Model,
)
from cofi_gpt2.pruning.cofi_utils import (
    calculate_parameters,
    generate_compact_model,
    export_compact_model,
    load_compact_model,
    load_zs,
    prune_model_with_z,
    update_params,
)

__all__ = [
    "edit_config",
    "load_cofi_config",
    "GPT2L0Module",
    "CoFiGPT2ForSequenceClassification",
    "CoFiGPT2Model",
    "calculate_parameters",
    "generate_compact_model",
    "export_compact_model",
    "load_compact_model",
    "load_zs",
    "prune_model_with_z",
    "update_params",
]
