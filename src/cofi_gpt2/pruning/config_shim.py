"""
Port of ``cofi_distilbert.pruning.config_shim`` (itself a port of
``utils/cofi_utils.py::edit_config`` from the official CoFiPruning
repository) to ``GPT2Config``.

The official function stamps a handful of extra attributes onto a
``BertConfig`` so the CoFi model classes (``CoFiBertForSequenceClassification``
etc.) know whether to build a layer-distillation projection head and whether
distillation is enabled at all:

    def edit_config(config, additional_args):
        config.transform_embedding = additional_args.transform_embedding
        config.do_distill = additional_args.do_distill
        config.do_layer_distill = additional_args.do_layer_distill

GPT-2's config object uses different field names for the core dimensions
(``n_embd`` / ``n_inner`` / ``n_head`` / ``n_layer`` instead of BERT's
``hidden_size`` / ``intermediate_size`` / ``num_attention_heads`` /
``num_hidden_layers``), so in addition to the port of ``edit_config`` this
module provides a small set of read-only aliases (``required_l0_fields``)
used by ``l0_module.py`` to validate a config before building gates from it,
and a convenience constructor, ``load_cofi_config``, mirroring the
``AutoConfig.from_pretrained`` + ``edit_config`` pattern used throughout the
official ``run_glue_prune.py``.

Unlike BERT/DistilBERT, GPT-2's ``n_inner`` (the FFN inner dimension) is
``None`` by default, in which case the stock ``GPT2MLP``/``GPT2Block`` fall
back to ``4 * n_embd``. ``load_cofi_config`` resolves that fallback eagerly
and writes it back onto ``config.n_inner`` so every downstream consumer
(the L0 module, the CoFi model classes, ``cofi_utils``) can rely on
``config.n_inner`` always being a concrete int, never ``None``.
"""

from __future__ import annotations

from dataclasses import dataclass

from transformers import AutoConfig, GPT2Config

REQUIRED_L0_FIELDS = ("n_embd", "n_inner", "n_head", "n_layer")

BERT_TO_GPT2_FIELD_MAP = {
    "hidden_size": "n_embd",
    "intermediate_size": "n_inner",
    "num_attention_heads": "n_head",
    "num_hidden_layers": "n_layer",
}


@dataclass
class CoFiAdditionalArgs:
    """
    Stand-in for the ``additional_args`` Namespace the official
    ``edit_config`` expects. Only the fields CoFi's model classes actually
    branch on are kept.
    """

    do_distill: bool = True
    do_layer_distill: bool = False
    transform_embedding: bool = False


def edit_config(config: GPT2Config, additional_args: CoFiAdditionalArgs) -> GPT2Config:
    """Direct port of the official ``edit_config``, unchanged from the DistilBERT shim."""
    config.transform_embedding = additional_args.transform_embedding
    config.do_distill = additional_args.do_distill
    config.do_layer_distill = additional_args.do_layer_distill
    return config


def validate_l0_fields(config: GPT2Config) -> None:
    """
    Raise a clear error early if ``config`` is missing a field the L0
    module or the CoFi model classes rely on, instead of failing deep
    inside a tensor-shape mismatch later.
    """
    missing = [f for f in REQUIRED_L0_FIELDS if not hasattr(config, f)]
    if missing:
        raise AttributeError(
            "GPT2L0Module requires the GPT-2-style config fields "
            f"{REQUIRED_L0_FIELDS}, but this config is missing {missing}. "
            "If you loaded a BERT config by mistake, note the field mapping: "
            f"{BERT_TO_GPT2_FIELD_MAP}."
        )


def load_cofi_config(
    model_name_or_path: str,
    num_labels: int,
    do_layer_distill: bool = False,
    transform_embedding: bool = False,
    do_distill: bool = True,
    output_hidden_states: bool = True,
    pad_token_id: int | None = None,
) -> GPT2Config:
    """
    Convenience constructor mirroring the
    ``AutoConfig.from_pretrained(...) + edit_config(...)`` pattern used in
    the official ``run_glue_prune.py``. Also forces
    ``output_hidden_states=True`` because the existing hidden-state
    distillation loss in ``cofi_gpt2.cofi.distillation_loss`` reads
    ``student_outputs.hidden_states`` / ``teacher_outputs.hidden_states``,
    and resolves ``n_inner``'s ``None`` default to ``4 * n_embd`` (see
    module docstring). ``pad_token_id`` must be set explicitly for GPT-2
    (``tokenizer.pad_token = tokenizer.eos_token``, per the FNN reference
    notebooks) since sequence classification pooling locates the last
    non-pad token from it.
    """
    config = AutoConfig.from_pretrained(
        model_name_or_path,
        num_labels=num_labels,
        output_hidden_states=output_hidden_states,
    )
    if config.n_inner is None:
        config.n_inner = 4 * config.n_embd
    if pad_token_id is not None:
        config.pad_token_id = pad_token_id
    additional_args = CoFiAdditionalArgs(
        do_distill=do_distill,
        do_layer_distill=do_layer_distill,
        transform_embedding=transform_embedding,
    )
    edit_config(config, additional_args)
    validate_l0_fields(config)
    return config
