"""
Port of ``cofi_distilbert.pruning.cofi_utils`` (itself a port of
``utils/cofi_utils.py`` from the official CoFiPruning repository) to GPT-2's
module layout.

This is where "soft" masking (differentiable ``zs`` tensors multiplied into
activations during CoFi training, see ``modeling_gpt2.py``) turns into
"hard", physical pruning: the functions below permanently resize the
underlying ``Conv1D`` / ``nn.LayerNorm`` / ``nn.Embedding`` / ``nn.Linear``
weight tensors, the same two-step design the official implementation uses
for BERT/RoBERTa and the DistilBERT port uses for DistilBERT.

Path mapping from the DistilBERT port's ``distilbert = model.distilbert`` accessor:

    DistilBERT path                                          GPT-2 path
    ------------------------------------------------------    -----------------------------------------------
    distilbert.transformer.layer[i].attention.q_lin/k_lin      (folded into) transformer.h[i].attn.c_attn
    distilbert.transformer.layer[i].attention.v_lin             (folded into) transformer.h[i].attn.c_attn
    distilbert.transformer.layer[i].attention.out_lin            transformer.h[i].attn.c_proj
    distilbert.transformer.layer[i].sa_layer_norm                 transformer.h[i].ln_1 (pre-attention, not post-)
    distilbert.transformer.layer[i].ffn.lin1                       transformer.h[i].mlp.c_fc
    distilbert.transformer.layer[i].ffn.lin2                        transformer.h[i].mlp.c_proj
    distilbert.transformer.layer[i].output_layer_norm                 transformer.h[i].ln_2 (pre-FFN, not post-)
    distilbert.embeddings.word_embeddings/position_embeddings          transformer.wte / transformer.wpe
    model.pre_classifier (DistilBERT's closest BERT-pooler analogue)     (none -- GPT-2 has no pooler/pre_classifier)
    model.classifier                                                      model.score (bias-free, pools last token)

**Axis convention flip.** GPT-2's attention/FFN projections are ``Conv1D``
(``weight`` shaped ``(in_features, out_features)``), the transpose of
``nn.Linear``'s ``(out_features, in_features)``. Concretely, wherever the
DistilBERT/BERT code prunes an ``nn.Linear``'s *output* side on ``dim=0``
and *input* side on ``dim=1``, the ``Conv1D`` equivalent below prunes
*output* on ``dim=1`` and *input* on ``dim=0``. Every function below notes
this explicitly where it applies.
"""

from __future__ import annotations

import copy
import os
from typing import Dict, Optional

import torch
from transformers import AutoConfig
from transformers.modeling_utils import prune_linear_layer

from cofi_gpt2.pruning.modeling_gpt2 import prune_conv1d_layer

# ``keys`` here mirror the official ``utils/utils.py::calculate_parameters``:
# these submodules are excluded from the "prunable" parameter count because
# CoFi's L0 module's ``prunable_model_size`` also excludes them (embeddings,
# the optional layer-distillation projection, and the classification head).
# GPT-2's embedding attributes are named ``wte``/``wpe`` (not "...embedding...",
# unlike BERT/DistilBERT), and its classification head is ``score`` (not
# "classifier"), so the exclusion fragments differ from the DistilBERT port.
_EXCLUDED_PARAM_NAME_FRAGMENTS = ("wte", "wpe", "layer_transformation", "score")


def calculate_parameters(module: torch.nn.Module) -> int:
    """Direct port of ``utils/utils.py::calculate_parameters``."""
    return sum(
        p.numel() for n, p in module.named_parameters() if not any(key in n for key in _EXCLUDED_PARAM_NAME_FRAGMENTS)
    )


def initialize_layer_transformation(model) -> None:
    """Port of the official helper: sets the layer-distillation projection to identity + zero bias."""
    model.layer_transformation.weight.data.copy_(torch.eye(len(model.layer_transformation.weight)))
    model.layer_transformation.bias.data.fill_(0)


# --------------------------------------------------------------------------
# Soft -> physical weight pre-multiplication (must happen before physically
# resizing tensors, otherwise pruning would discard the *unmasked* weight
# values instead of the trained, gate-scaled ones).
# --------------------------------------------------------------------------
def update_params(model, zs: Optional[Dict[str, torch.Tensor]]) -> None:
    """
    Port of the official ``update_params``. Multiplies weight tensors by
    their corresponding ``z`` values in place, so that the physical pruning
    step in ``prune_model_with_z`` (which only *removes* rows/columns, it
    never rescales them) discards exactly the same information the soft
    mask would have zeroed out during training.
    """
    if zs is None:
        return

    transformer = model.transformer
    config = model.config
    hidden_dims = config.n_embd
    num_heads = config.n_head
    dims_per_head = hidden_dims // num_heads
    num_layers = config.n_layer
    device = model.device

    if "intermediate_z" in zs:
        for layer in range(num_layers):
            # intermediate_z lives on mlp.c_proj's *input* side (Conv1D axis 0,
            # "nx"), the flip of DistilBERT's ffn.lin2 where it sits on the
            # *last* (input) axis of an nn.Linear weight -- both are the
            # intermediate-neuron axis, just transposed.
            intermediate_z = zs["intermediate_z"][layer].to(device).squeeze().clone()
            mlp = transformer.h[layer].mlp
            mlp.c_proj.weight.data = mlp.c_proj.weight.data.mul(intermediate_z.view(-1, 1))
            if "mlp_z" in zs:
                # mlp_z is a single scalar per layer, so it broadcasts identically
                # regardless of axis convention -- no transpose dance needed.
                mlp_z = zs["mlp_z"][layer].to(device)
                mlp.c_proj.weight.data = mlp.c_proj.weight.data.mul(mlp_z)
                mlp.c_proj.bias.data = mlp.c_proj.bias.data.mul(mlp_z)

    if "head_z" in zs:
        for layer in range(num_layers):
            # head_z scales the "value" third of the combined c_attn Conv1D's
            # *output* side (Conv1D axis 1, "nf"), analogous to DistilBERT's
            # v_lin output-side scaling -- only the value projection needs
            # scaling for the downstream context vector to inherit head_z.
            head_z = zs["head_z"][layer].to(device).squeeze().clone()
            head_z = torch.repeat_interleave(head_z, dims_per_head)
            attn = transformer.h[layer].attn
            full_head_z = torch.ones(3 * hidden_dims, device=device)
            full_head_z[2 * hidden_dims : 3 * hidden_dims] = head_z
            attn.c_attn.weight.data = attn.c_attn.weight.data.mul(full_head_z)
            if "head_layer_z" in zs:
                head_layer_z = zs["head_layer_z"][layer].to(device)
                attn.c_proj.weight.data = attn.c_proj.weight.data.mul(head_layer_z)
                attn.c_proj.bias.data = attn.c_proj.bias.data.mul(head_layer_z)

    if "hidden_z" in zs:
        hidden_z = zs["hidden_z"].to(device).squeeze().clone()
        # wte/wpe: (vocab_or_positions, n_embd) -- hidden dim is already the
        # last axis, same as DistilBERT's word/position embeddings.
        transformer.wte.weight.data = transformer.wte.weight.data.mul(hidden_z)
        transformer.wpe.weight.data = transformer.wpe.weight.data.mul(hidden_z)
        for layer in range(num_layers):
            block = transformer.h[layer]
            attn = block.attn
            # c_attn consumes the hidden dim on its *input* side (Conv1D axis 0).
            attn.c_attn.weight.data = attn.c_attn.weight.data.mul(hidden_z.view(-1, 1))
            # c_proj produces the hidden dim on its *output* side (Conv1D axis 1,
            # the last axis) -- broadcasts directly, the flip of DistilBERT's
            # out_lin which needed a transpose to hit its axis-0 output side.
            attn.c_proj.weight.data = attn.c_proj.weight.data.mul(hidden_z)
            attn.c_proj.bias.data = attn.c_proj.bias.data.mul(hidden_z)
            block.mlp.c_fc.weight.data = block.mlp.c_fc.weight.data.mul(hidden_z.view(-1, 1))
            block.mlp.c_proj.weight.data = block.mlp.c_proj.weight.data.mul(hidden_z)
        if hasattr(model, "score"):
            # GPT-2 has no pre_classifier: `score` consumes the hidden dim
            # directly, so (unlike DistilBERT's classifier) it must be scaled
            # and later physically pruned.
            model.score.weight.data = model.score.weight.data.mul(hidden_z)


# --------------------------------------------------------------------------
# Physical pruning
# --------------------------------------------------------------------------
def _prune_layer_norm(layernorm, index: torch.Tensor) -> None:
    layernorm.weight = torch.nn.parameter.Parameter(layernorm.weight.index_select(0, index))
    layernorm.bias = torch.nn.parameter.Parameter(layernorm.bias.index_select(0, index))
    layernorm.normalized_shape = (len(index),)


def prune_intermediate_layers(model, keep_dims: Dict[int, list]) -> None:
    """
    Physical FFN pruning: port of the official ``prune_intermediate_layers``.
    ``keep_dims[layer]`` is the list of intermediate (``c_fc``/``c_proj``)
    indices to keep for that layer; an empty list physically removes the
    entire FFN sublayer (``CoFiGPT2MLP.forward`` already knows how to skip a
    ``None`` ``c_fc``). ``c_fc``'s intermediate axis is its Conv1D *output*
    side (dim=1); ``c_proj``'s is its *input* side (dim=0) -- the flip of
    DistilBERT's ``lin1``/``lin2`` (dim=0 output / dim=1 input).
    """
    transformer = model.transformer
    device = model.device
    for layer in keep_dims:
        mlp = transformer.h[layer].mlp
        if len(keep_dims[layer]) == 0:
            mlp.c_fc = None
            mlp.c_proj = None
        else:
            index = torch.LongTensor(keep_dims[layer]).to(device)
            mlp.c_fc = prune_conv1d_layer(mlp.c_fc, index=index, dim=1)
            mlp.c_proj = prune_conv1d_layer(mlp.c_proj, index=index, dim=0)


def prune_model_with_z(zs: Optional[Dict[str, torch.Tensor]], model) -> None:
    """
    Physical structural pruning: port of the official ``prune_model_with_z``.
    Performs, in order:
        1. Physical attention head pruning (``head_z`` / ``head_layer_z``)
        2. Physical FFN pruning (``intermediate_z`` / ``mlp_z``)
        3. Physical hidden-dimension pruning (``hidden_z``), which touches
           every remaining weight tensor in the model (``wte``/``wpe``,
           every ``c_attn``/``c_proj``, every ``mlp.c_fc``/``c_proj``,
           ``ln_1``/``ln_2``/``ln_f``, ``score``, and the optional
           ``layer_transformation`` projection).
    """
    if zs is None:
        return None

    transformer = model.transformer

    if "head_z" in zs:
        head_z = zs.get("head_z")
        head_layer_z = zs.get("head_layer_z")

        prune_heads = {}
        for layer in range(len(head_z)):
            head_z_layer = head_z[layer].cpu().squeeze().clone()
            if head_layer_z is not None:
                head_z_layer = head_z_layer * head_layer_z[layer]
            index = torch.where(head_z_layer == 0)[0].tolist()
            prune_heads[layer] = index
            print(f"Layer {layer}, heads {' '.join(str(i) for i in index)} pruned.")
        transformer._prune_heads(prune_heads)

    kept_intermediate_dims = None
    if "intermediate_z" in zs:
        kept_intermediate_dims = {}
        intermediate_zs = zs["intermediate_z"]
        mlp_z = zs.get("mlp_z")
        for layer in range(len(intermediate_zs)):
            intermediate_z_layer = intermediate_zs[layer].squeeze().cpu().clone()
            if mlp_z is not None:
                intermediate_z_layer = intermediate_z_layer * mlp_z[layer]
            kept_intermediate_dims[layer] = intermediate_z_layer.nonzero().reshape(-1).tolist()

    if "hidden_z" in zs:
        hidden_zs = zs["hidden_z"]
        index = torch.LongTensor(hidden_zs.squeeze().nonzero().squeeze(-1).tolist())
        index = index.to(model.device)

        transformer.wte.weight = torch.nn.parameter.Parameter(
            transformer.wte.weight.index_select(1, index).clone().detach()
        )
        transformer.wte.embedding_dim = index.shape[0]
        transformer.wpe.weight = torch.nn.parameter.Parameter(
            transformer.wpe.weight.index_select(1, index).clone().detach()
        )
        transformer.wpe.embedding_dim = index.shape[0]

        num_layers = model.config.n_layer
        for layer in range(num_layers):
            block = transformer.h[layer]
            # ln_1/ln_2 always operate over the (shrinking) hidden dim,
            # regardless of whether attn/mlp themselves survive.
            _prune_layer_norm(block.ln_1, index)
            _prune_layer_norm(block.ln_2, index)
            attn = block.attn
            if attn.c_attn is not None:
                attn.c_attn = prune_conv1d_layer(attn.c_attn, index, dim=0)
            if attn.c_proj is not None:
                attn.c_proj = prune_conv1d_layer(attn.c_proj, index, dim=1)
            if block.mlp.c_fc is not None:
                block.mlp.c_fc = prune_conv1d_layer(block.mlp.c_fc, index, dim=0)
            if block.mlp.c_proj is not None:
                block.mlp.c_proj = prune_conv1d_layer(block.mlp.c_proj, index, dim=1)
        _prune_layer_norm(transformer.ln_f, index)

        if hasattr(model, "score"):
            # Unlike DistilBERT's classifier (left untouched because its input
            # came from a pre_classifier whose output width never shrank),
            # GPT-2 has no pre_classifier: `score` consumes the hidden dim
            # directly and must be pruned along its input axis (dim=1, the
            # standard nn.Linear convention).
            model.score = prune_linear_layer(model.score, index, dim=1)
        if getattr(model, "layer_transformation", None) is not None:
            model.layer_transformation = prune_linear_layer(model.layer_transformation, index, dim=1)
            print("layer_transformation", model.layer_transformation.weight.shape)

    if kept_intermediate_dims is not None:
        prune_intermediate_layers(model, kept_intermediate_dims)

    num_layers = model.config.n_layer
    for layer in range(num_layers):
        block = transformer.h[layer]
        print("Layer:", layer)
        if block.attn.c_attn is not None:
            print("c_attn:", block.attn.c_attn.weight.shape)
            print("c_proj (attn):", block.attn.c_proj.weight.shape)
        else:
            print("c_attn:", None)
            print("c_proj (attn):", None)
        if block.mlp.c_fc is not None:
            print("c_fc:", block.mlp.c_fc.weight.shape)
            print("c_proj (mlp):", block.mlp.c_proj.weight.shape)
        else:
            print("c_fc:", None)
            print("c_proj (mlp):", None)


# --------------------------------------------------------------------------
# Compact model generation, export, loading
# --------------------------------------------------------------------------
def generate_compact_model(model, zs: Optional[Dict[str, torch.Tensor]]):
    """
    Compact model generation. Deep-copies ``model`` (never mutates the
    trained soft-masked model in place, so the caller keeps a full-size
    copy for further training/evaluation if needed), applies
    ``update_params`` to bake the gate values into the surviving weights,
    then physically prunes via ``prune_model_with_z``. Returns a smaller
    ``nn.Module`` whose forward pass no longer needs any ``zs`` argument.
    """
    compact_model = copy.deepcopy(model)
    print(f"Model size before pruning: {calculate_parameters(compact_model)}")
    update_params(compact_model, zs)
    prune_model_with_z(zs, compact_model)
    print(f"Model size after pruning: {calculate_parameters(compact_model)}")
    return compact_model


def export_compact_model(model, output_dir: str, zs: Optional[Dict[str, torch.Tensor]] = None) -> str:
    """
    Compact model export. Because a physically-pruned checkpoint has a
    different tensor shape per layer (variable head/FFN/hidden counts), it
    cannot be reloaded through ``config.json``'s single scalar
    ``n_head``/``n_inner``/``n_embd`` fields the way a dense model can.
    Following the official implementation's approach (and the DistilBERT
    port), we therefore save:
        - ``pytorch_model.bin``: the pruned ``state_dict``
        - ``config.json``: the *original, dense* config (used only to
          recover static hyperparameters like ``vocab_size``,
          ``num_labels``, activation function, etc.)
        - ``zs.pt`` (optional): the hard zs used to prune, so
          ``load_compact_model`` can skip shape inference if desired
    ``load_compact_model`` below reconstructs a dense model from
    ``config.json``, then infers each layer's actual shape directly from
    the saved weight tensors -- exactly mirroring the official
    ``load_pruned_model``.
    """
    os.makedirs(output_dir, exist_ok=True)
    model.config.save_pretrained(output_dir)
    torch.save(model.state_dict(), os.path.join(output_dir, "pytorch_model.bin"))
    if zs is not None:
        torch.save(zs, os.path.join(output_dir, "zs.pt"))
    print(f"Exported compact model to {output_dir}")
    return output_dir


def load_zs(model_path: str):
    """Port of the official ``load_zs``."""
    zs_path = model_path if model_path.endswith("zs.pt") else os.path.join(model_path, "zs.pt")
    if os.path.exists(zs_path):
        return torch.load(zs_path, map_location="cpu")
    return None


def load_pruned_model(model, weights: Dict[str, torch.Tensor]):
    """
    Port of the official ``load_pruned_model``: infers a ``zs`` dict purely
    from the *shapes* of a saved (already pruned) state_dict, physically
    prunes a freshly constructed dense model down to match those shapes,
    then loads the weights in. This is what lets a compact checkpoint be
    reloaded without needing per-layer shape metadata anywhere else.
    """
    config = model.config
    dim_per_head = config.n_embd // config.n_head
    intermediate_size = config.n_inner if config.n_inner is not None else 4 * config.n_embd
    zs = {}

    hidden_z = torch.zeros(config.n_embd)
    hidden_z[: weights["transformer.wte.weight"].shape[1]] = 1
    zs["hidden_z"] = hidden_z

    head_z = torch.zeros(config.n_layer, config.n_head)
    head_layer_z = torch.zeros(config.n_layer)
    for i in range(config.n_layer):
        key = f"transformer.h.{i}.attn.c_proj.weight"
        if key in weights:
            # c_proj weight shape (nx, nf): nx (axis 0) is the surviving
            # heads' concatenated context width.
            remaining_heads = weights[key].shape[0] // dim_per_head
            head_z[i, :remaining_heads] = 1
            head_layer_z[i] = 1
    zs["head_z"] = head_z
    zs["head_layer_z"] = head_layer_z

    int_z = torch.zeros(config.n_layer, intermediate_size)
    mlp_z = torch.zeros(config.n_layer)
    for i in range(config.n_layer):
        key = f"transformer.h.{i}.mlp.c_proj.weight"
        if key in weights:
            # mlp.c_proj weight shape (nx, nf): nx (axis 0) is the surviving
            # intermediate width.
            remaining_int_dims = weights[key].shape[0]
            int_z[i, :remaining_int_dims] = 1
            mlp_z[i] = 1
    zs["intermediate_z"] = int_z
    zs["mlp_z"] = mlp_z

    prune_model_with_z(zs, model)
    model.load_state_dict(weights, strict=False)
    return model


def load_compact_model(model_path: str, model_class=None, num_labels: Optional[int] = None):
    """
    Compact model loading, entry point mirroring the official
    ``load_model`` / ``load_model_with_zs``. Reads ``config.json`` (the
    dense config saved by ``export_compact_model``), builds a fresh dense
    model from it, then calls ``load_pruned_model`` to shape-infer and
    physically prune it down to whatever shape the checkpoint actually is,
    before loading the pruned weights.
    """
    from cofi_gpt2.pruning.modeling_gpt2 import CoFiGPT2ForSequenceClassification

    model_class = model_class or CoFiGPT2ForSequenceClassification

    config_path = os.path.join(model_path, "config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"No config.json found in {model_path}; was this exported with export_compact_model?")
    config = AutoConfig.from_pretrained(model_path)
    if config.n_inner is None:
        config.n_inner = 4 * config.n_embd
    if num_labels is not None:
        config.num_labels = num_labels
    config.do_layer_distill = getattr(config, "do_layer_distill", False)

    model = model_class(config)

    weights_path = os.path.join(model_path, "pytorch_model.bin")
    loaded_weights = torch.load(weights_path, map_location="cpu")
    print(f"Loaded weights from {model_path}")

    print(f"Model size before pruning: {calculate_parameters(model)}")
    load_pruned_model(model, loaded_weights)
    print(f"Model size after pruning: {calculate_parameters(model)}")
    return model


def get_full_model_size(model_class, model_name: str) -> int:
    """Port of the official ``get_full_model_size``."""
    model = model_class.from_pretrained(model_name)
    return calculate_parameters(model)
