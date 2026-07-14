"""
Clean-room CoFi-style reimplementation of GPT-2, ported from
``cofi_distilbert.pruning.modeling_distilbert`` (itself a port of
``models/modeling_bert.py`` in the official CoFiPruning repository).

Weight names in every class below match ``transformers``' stock ``gpt2``
exactly (``wte``, ``wpe``, ``h.{i}.ln_1``, ``h.{i}.attn.c_attn``,
``h.{i}.attn.c_proj``, ``h.{i}.ln_2``, ``h.{i}.mlp.c_fc``,
``h.{i}.mlp.c_proj``, ``ln_f``, ``score``), so a plain ``state_dict()`` from
``AutoModelForSequenceClassification.from_pretrained("gpt2")`` loads into
these classes with ``strict=True`` (before any pruning), and a pruned
checkpoint saved from these classes loads back into stock
``GPT2ForSequenceClassification`` for any layer that ended up untouched.

Mapping from the DistilBERT port (which is itself mapped from BERT) to GPT-2:

    CoFiDistilBertEmbeddings      -> folded into CoFiGPT2Model (wte + wpe,
                                      no separate embeddings submodule the
                                      way BERT/DistilBERT have -- this
                                      matches stock GPT2Model's own layout)
    CoFiMultiHeadSelfAttention    -> CoFiGPT2Attention   (single combined
                                      c_attn Conv1D producing q/k/v, plus
                                      c_proj; GPT-2 attention is *causal*,
                                      unlike BERT/DistilBERT's bidirectional
                                      attention, so a triangular mask is
                                      combined with the padding mask)
    CoFiFFN                       -> CoFiGPT2MLP          (c_fc/c_proj)
    CoFiTransformerBlock          -> CoFiGPT2Block        (pre-LayerNorm
                                      residual structure: GPT-2 applies
                                      LayerNorm *before* each sublayer and
                                      adds the raw sublayer output straight
                                      to the residual stream, unlike BERT/
                                      DistilBERT's post-LayerNorm structure
                                      where LayerNorm is applied *after* the
                                      residual add. This is the one place
                                      the block-level control flow genuinely
                                      differs from the BERT port -- see the
                                      docstring on CoFiGPT2Block below.)
    CoFiTransformer                -> folded into CoFiGPT2Model.h (a plain
                                       nn.ModuleList of blocks, matching
                                       stock GPT2Model -- no separate
                                       "encoder" submodule)
    CoFiDistilBertModel             -> CoFiGPT2Model
    CoFiDistilBertForSequenceClassification -> CoFiGPT2ForSequenceClassification
                                      (pools the *last non-pad token*'s
                                      hidden state through a bias-free
                                      ``score`` Linear, exactly like stock
                                      ``GPT2ForSequenceClassification`` --
                                      GPT-2 has no [CLS] token the way BERT/
                                      DistilBERT do, so there is no
                                      DistilBERT-style ``pre_classifier``
                                      step either)

Every forward method below accepts the same five z-tensors the official
code threads through BERT: ``head_z``, ``head_layer_z``, ``intermediate_z``,
``mlp_z``, ``hidden_z``. During CoFi training these are soft (fractional,
differentiable) masks sampled from ``GPT2L0Module``; at hard-pruning time
they are removed entirely because ``cofi_utils.prune_model_with_z``
physically resizes the underlying ``Conv1D``/``nn.LayerNorm`` modules
instead, exactly mirroring the official two-stage design (soft mask during
training -> physical resize once for the final checkpoint).

GPT-2's attention/FFN projections are ``Conv1D`` (``y = x @ weight + bias``
with ``weight`` shaped ``(in_features, out_features)``) rather than
``nn.Linear`` (``weight`` shaped ``(out_features, in_features)``). This is
the other place the DistilBERT port's pruning axes flip: wherever the
DistilBERT/BERT code prunes an ``nn.Linear``'s *output* side on ``dim=0``
and *input* side on ``dim=1``, the GPT-2 ``Conv1D`` equivalent prunes
*output* on ``dim=1`` and *input* on ``dim=0``. See ``cofi_utils.py`` for
where this matters.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional, Set, Tuple, Union

import torch
from torch import nn
from torch.nn import CrossEntropyLoss, MSELoss
from torch.nn import functional as F

from transformers import AutoConfig
from transformers.activations import ACT2FN
from transformers.modeling_outputs import BaseModelOutput, SequenceClassifierOutput
from transformers.modeling_utils import find_pruneable_heads_and_indices
from transformers.models.gpt2.modeling_gpt2 import (
    Conv1D,
    GPT2ForSequenceClassification,
    GPT2Model,
    GPT2PreTrainedModel,
)

logger = logging.getLogger(__name__)


def prune_conv1d_layer(layer: Conv1D, index: torch.LongTensor, dim: int = 1) -> Conv1D:
    """
    Physically prune a ``Conv1D`` layer (``weight`` shaped
    ``(in_features, out_features)``) to keep only ``index`` along ``dim``.
    ``transformers.modeling_utils.prune_linear_layer`` is the ``nn.Linear``
    analogue used throughout the BERT/DistilBERT ports; this is its
    ``Conv1D`` counterpart, matching the official HF ``GPT2Attention``'s
    own (undocumented, version-fragile) internal helper of the same name --
    reimplemented locally here so this module does not depend on that
    helper's continued presence at a particular import path.
    """
    index = index.to(layer.weight.device)
    weight = layer.weight.index_select(dim, index).clone().detach()
    if dim == 0:
        bias = layer.bias.clone().detach()
    else:
        bias = layer.bias[index].clone().detach()
    new_size = list(layer.weight.size())
    new_size[dim] = len(index)
    new_layer = Conv1D(new_size[1], new_size[0]).to(layer.weight.device)
    new_layer.weight.requires_grad = False
    new_layer.weight.copy_(weight.contiguous())
    new_layer.weight.requires_grad = True
    new_layer.bias.requires_grad = False
    new_layer.bias.copy_(bias.contiguous())
    new_layer.bias.requires_grad = True
    return new_layer


class CoFiLayerNorm(torch.nn.LayerNorm):
    """
    Identical to the official ``CoFiLayerNorm`` (unchanged from the
    DistilBERT port aside from a GPT-2-appropriate default ``eps``): a
    LayerNorm that can optionally compress its input/weight/bias down to
    only the hidden dimensions that survive ``hidden_z`` before
    normalizing, so soft hidden-dimension masking during training behaves
    like the eventual physical pruning of those dimensions.
    """

    def __init__(self, normalized_shape, eps: float = 1e-5, elementwise_affine: bool = True) -> None:
        super().__init__(normalized_shape, eps, elementwise_affine)

    def forward(self, input, hidden_z=None):
        if hidden_z is not None:
            remaining_index = torch.where(~hidden_z.eq(0))[0]
            compressed_input = torch.index_select(input, dim=-1, index=remaining_index)
            compressed_weight = self.weight[remaining_index]
            compressed_bias = self.bias[remaining_index]
            normalized_shape = len(remaining_index)
            normed_input = F.layer_norm(compressed_input, [normalized_shape], compressed_weight, compressed_bias, self.eps)
            output = input.clone()
            output[..., remaining_index] = normed_input
        else:
            output = F.layer_norm(input, self.normalized_shape, self.weight, self.bias, self.eps)
        return output


class CoFiGPT2Attention(nn.Module):
    """
    Port of ``CoFiMultiHeadSelfAttention`` (BERT: ``CoFiBertSelfAttention`` +
    ``CoFiBertSelfOutput`` combined) to GPT-2's causal self-attention.
    GPT-2 packs q/k/v into a single ``c_attn`` ``Conv1D`` rather than three
    separate projections, and its attention is causal (each position may
    only attend to itself and earlier positions), enforced with a
    triangular mask combined with the padding mask -- BERT/DistilBERT's
    attention is bidirectional and has no such mask. ``head_z`` soft-masks
    each head's contribution to the context vector before the output
    projection (mirrors ``context_layer *= head_z`` in the official code);
    ``head_layer_z`` soft-masks the whole layer's attention output
    post-projection (mirrors ``CoFiBertSelfOutput``'s
    ``hidden_states.mul(head_layer_z)``).
    """

    def __init__(self, config):
        super().__init__()
        max_positions = config.max_position_embeddings
        self.register_buffer(
            "bias",
            torch.tril(torch.ones((max_positions, max_positions), dtype=torch.bool)).view(
                1, 1, max_positions, max_positions
            ),
            persistent=False,
        )

        self.embed_dim = config.n_embd
        self.num_heads = config.n_head
        self.head_dim = self.embed_dim // self.num_heads
        self.split_size = self.embed_dim
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError(
                f"embed_dim {self.embed_dim} must be divisible by num_heads {self.num_heads}"
            )
        self.scale_attn_weights = getattr(config, "scale_attn_weights", True)

        self.c_attn = Conv1D(3 * self.embed_dim, self.embed_dim)
        self.c_proj = Conv1D(self.embed_dim, self.embed_dim)

        self.attn_dropout = nn.Dropout(config.attn_pdrop)
        self.resid_dropout = nn.Dropout(config.resid_pdrop)

        self.pruned_heads: Set[int] = set()

    def prune_heads(self, heads: List[int]):
        """
        Physical head pruning. Extends stock ``GPT2Attention.prune_heads``
        with the official CoFi behaviour of setting both Conv1Ds to
        ``None`` when *all* heads in a layer are pruned, matching
        ``CoFiBertAttention.prune_heads``'s handling of a fully zeroed-out
        ``head_z`` layer.
        """
        len_heads = len(heads)
        if len_heads == 0:
            return
        if self.c_attn is None:
            # Already fully pruned in a previous call.
            return

        heads, index = find_pruneable_heads_and_indices(heads, self.num_heads, self.head_dim, self.pruned_heads)
        index_attn = torch.cat([index, index + self.split_size, index + 2 * self.split_size])

        if len(index) == 0:
            self.c_attn = None
            self.c_proj = None
        else:
            self.c_attn = prune_conv1d_layer(self.c_attn, index_attn, dim=1)
            self.c_proj = prune_conv1d_layer(self.c_proj, index, dim=0)
            self.split_size = (self.split_size // self.num_heads) * (self.num_heads - len(heads))

        self.num_heads = self.num_heads - len(heads)
        self.pruned_heads = self.pruned_heads.union(heads)

    def _split_heads(self, tensor: torch.Tensor, num_heads: int, attn_head_size: int) -> torch.Tensor:
        new_shape = tensor.size()[:-1] + (num_heads, attn_head_size)
        tensor = tensor.view(new_shape)
        return tensor.permute(0, 2, 1, 3)

    def _merge_heads(self, tensor: torch.Tensor, num_heads: int, attn_head_size: int) -> torch.Tensor:
        tensor = tensor.permute(0, 2, 1, 3).contiguous()
        new_shape = tensor.size()[:-2] + (num_heads * attn_head_size,)
        return tensor.view(new_shape)

    def _attn(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attention_mask: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_weights = torch.matmul(query, key.transpose(-1, -2))
        if self.scale_attn_weights:
            attn_weights = attn_weights / (value.size(-1) ** 0.5)

        query_length, key_length = query.size(-2), key.size(-2)
        causal_mask = self.bias[:, :, key_length - query_length : key_length, :key_length]
        mask_value = torch.finfo(attn_weights.dtype).min
        mask_value = torch.full([], mask_value, dtype=attn_weights.dtype, device=attn_weights.device)
        attn_weights = torch.where(causal_mask, attn_weights, mask_value)

        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, value)
        return attn_output, attn_weights

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        head_z: Optional[torch.Tensor] = None,
        head_layer_z: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], ...]:
        if self.c_attn is None:
            # The whole attention sublayer was physically pruned away.
            return (None, None) if output_attentions else (None,)

        query, key, value = self.c_attn(hidden_states).split(self.split_size, dim=2)
        query = self._split_heads(query, self.num_heads, self.head_dim)
        key = self._split_heads(key, self.num_heads, self.head_dim)
        value = self._split_heads(value, self.num_heads, self.head_dim)

        attn_output, attn_weights = self._attn(query, key, value, attention_mask)

        if head_z is not None:
            # head_z: (num_heads,) -- soft-masks each head's contribution to the
            # context vector before the output projection, exactly like the
            # official CoFiBertSelfAttention.
            attn_output = attn_output * head_z.view(1, -1, 1, 1)

        attn_output = self._merge_heads(attn_output, self.num_heads, self.head_dim)
        attn_output = self.c_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)

        if head_layer_z is not None:
            attn_output = attn_output.mul(head_layer_z)

        if output_attentions:
            return (attn_output, attn_weights)
        return (attn_output,)


class CoFiGPT2MLP(nn.Module):
    """
    Port of ``CoFiFFN`` to GPT-2's ``c_fc``/``c_proj`` Conv1D pair.
    ``intermediate_z`` soft-masks individual FFN neurons (post-activation,
    pre ``c_proj``, mirroring ``intermediate_output.mul(intermediate_z)``);
    ``mlp_z`` soft-masks the whole FFN sublayer's contribution.
    """

    def __init__(self, intermediate_size: int, config):
        super().__init__()
        embed_dim = config.n_embd
        self.c_fc = Conv1D(intermediate_size, embed_dim)
        self.c_proj = Conv1D(embed_dim, intermediate_size)
        self.act = ACT2FN[config.activation_function]
        self.dropout = nn.Dropout(config.resid_pdrop)

    def forward(
        self,
        hidden_states: torch.Tensor,
        intermediate_z: Optional[torch.Tensor] = None,
        mlp_z: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if self.c_fc is None:
            return None
        hidden_states = self.c_fc(hidden_states)
        hidden_states = self.act(hidden_states)
        if intermediate_z is not None:
            hidden_states = hidden_states.mul(intermediate_z)
        hidden_states = self.c_proj(hidden_states)
        if mlp_z is not None:
            hidden_states = hidden_states.mul(mlp_z)
        hidden_states = self.dropout(hidden_states)
        return hidden_states


class CoFiGPT2Block(nn.Module):
    """
    Port of ``CoFiTransformerBlock`` (BERT: ``CoFiBertLayer``) to GPT-2's
    pre-LayerNorm residual structure.

    BERT/DistilBERT are *post*-LayerNorm: ``LayerNorm(sublayer(x) + x)``.
    GPT-2 is *pre*-LayerNorm: ``x + sublayer(LayerNorm(x))`` -- LayerNorm
    normalizes the sublayer's *input*, and the raw sublayer output is added
    straight back onto the unnormalized residual stream, with no LayerNorm
    following the addition. This is a direct, load-bearing consequence of
    GPT-2's own architecture (unrelated to CoFi), so the CoFi block control
    flow is adjusted accordingly: ``hidden_z`` still masks both the
    LayerNorm's compressed output and each sublayer's output (exactly as in
    the BERT/DistilBERT port), but there is no post-residual LayerNorm call
    to mask, and therefore no "skip the LayerNorm when the sublayer output
    is all-zero" shortcut either -- that optimization was specific to
    paying for a LayerNorm that CoFi's hidden_z had already zeroed out, and
    GPT-2 never pays for a post-residual LayerNorm in the first place.
    """

    def __init__(self, config):
        super().__init__()
        hidden_size = config.n_embd
        inner_dim = config.n_inner if config.n_inner is not None else 4 * hidden_size

        self.ln_1 = CoFiLayerNorm(hidden_size, eps=config.layer_norm_epsilon)
        self.attn = CoFiGPT2Attention(config)
        self.ln_2 = CoFiLayerNorm(hidden_size, eps=config.layer_norm_epsilon)
        self.mlp = CoFiGPT2MLP(inner_dim, config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        head_z=None,
        head_layer_z=None,
        intermediate_z=None,
        mlp_z=None,
        hidden_z=None,
        inference: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        residual = hidden_states
        ln1_out = self.ln_1(hidden_states, hidden_z)
        if hidden_z is not None:
            ln1_out = ln1_out.mul(hidden_z)

        attn_outputs = self.attn(
            ln1_out,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            head_z=head_z,
            head_layer_z=head_layer_z,
        )
        attn_output = attn_outputs[0]

        if attn_output is None:
            # Entire attention sublayer physically pruned away: passthrough.
            hidden_states = residual
        else:
            if hidden_z is not None:
                attn_output = attn_output.mul(hidden_z)
            hidden_states = attn_output + residual

        residual = hidden_states
        if self.mlp.c_fc is None:
            # Entire FFN sublayer physically pruned away: passthrough.
            pass
        else:
            ln2_out = self.ln_2(hidden_states, hidden_z)
            if hidden_z is not None:
                ln2_out = ln2_out.mul(hidden_z)
            feed_forward_output = self.mlp(ln2_out, intermediate_z=intermediate_z, mlp_z=mlp_z)
            if hidden_z is not None:
                feed_forward_output = feed_forward_output.mul(hidden_z)
            hidden_states = residual + feed_forward_output

        outputs = (hidden_states,)
        if output_attentions:
            outputs = (attn_outputs[1],) + outputs
        return outputs


class CoFiGPT2Model(GPT2PreTrainedModel):
    """
    Port of ``CoFiDistilBertModel``/``CoFiBertModel``: token + position
    embeddings feeding a stack of ``CoFiGPT2Block``s, both z-aware. Matches
    stock ``GPT2Model``'s flat layout (``wte``, ``wpe``, ``h``, ``ln_f``)
    rather than DistilBERT/BERT's separate embeddings/encoder submodules.
    """

    def __init__(self, config):
        super().__init__(config)
        self.embed_dim = config.n_embd
        self.wte = nn.Embedding(config.vocab_size, self.embed_dim)
        self.wpe = nn.Embedding(config.max_position_embeddings, self.embed_dim)
        self.drop = nn.Dropout(config.embd_pdrop)
        self.h = nn.ModuleList([CoFiGPT2Block(config) for _ in range(config.n_layer)])
        self.ln_f = CoFiLayerNorm(self.embed_dim, eps=config.layer_norm_epsilon)
        self.post_init()

    def get_input_embeddings(self):
        return self.wte

    def set_input_embeddings(self, new_embeddings):
        self.wte = new_embeddings

    def _prune_heads(self, heads_to_prune):
        for layer, heads in heads_to_prune.items():
            self.h[layer].attn.prune_heads(heads)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        inputs_embeds=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        head_z=None,
        head_layer_z=None,
        intermediate_z=None,
        mlp_z=None,
        hidden_z=None,
        inference: bool = False,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        elif input_ids is not None:
            input_shape = input_ids.size()
            input_ids = input_ids.view(-1, input_shape[-1])
            batch_size = input_ids.shape[0]
        elif inputs_embeds is not None:
            input_shape = inputs_embeds.size()[:-1]
            batch_size = inputs_embeds.shape[0]
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        device = input_ids.device if input_ids is not None else inputs_embeds.device

        position_ids = torch.arange(0, input_shape[-1], dtype=torch.long, device=device).unsqueeze(0)

        if inputs_embeds is None:
            inputs_embeds = self.wte(input_ids)
        position_embeds = self.wpe(position_ids)
        hidden_states = inputs_embeds + position_embeds
        if hidden_z is not None:
            hidden_states = hidden_states.mul(hidden_z)

        if attention_mask is not None:
            attention_mask = attention_mask.view(batch_size, -1)[:, None, None, :]
            attention_mask = attention_mask.to(dtype=hidden_states.dtype)
            attention_mask = (1.0 - attention_mask) * torch.finfo(hidden_states.dtype).min

        hidden_states = self.drop(hidden_states)

        all_hidden_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None

        for i, block in enumerate(self.h):
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

            layer_outputs = block(
                hidden_states,
                attention_mask=attention_mask,
                output_attentions=output_attentions,
                head_z=head_z[i] if head_z is not None else None,
                head_layer_z=head_layer_z[i] if head_layer_z is not None else None,
                intermediate_z=intermediate_z[i] if intermediate_z is not None else None,
                mlp_z=mlp_z[i] if mlp_z is not None else None,
                hidden_z=hidden_z,
                inference=inference,
            )
            hidden_states = layer_outputs[0]
            if output_attentions:
                all_attentions = all_attentions + (layer_outputs[1],)

        hidden_states = self.ln_f(hidden_states, hidden_z)
        if hidden_z is not None:
            hidden_states = hidden_states.mul(hidden_z)

        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)

        if not return_dict:
            return tuple(v for v in [hidden_states, all_hidden_states, all_attentions] if v is not None)
        return BaseModelOutput(last_hidden_state=hidden_states, hidden_states=all_hidden_states, attentions=all_attentions)


class CoFiGPT2ForSequenceClassification(GPT2PreTrainedModel):
    """
    Port of ``CoFiDistilBertForSequenceClassification``/
    ``CoFiBertForSequenceClassification``. GPT-2 has no [CLS]-equivalent
    first token, so -- exactly like stock ``GPT2ForSequenceClassification``
    -- this pools the hidden state at the *last non-pad token* through a
    bias-free ``score`` Linear, wired through ``hidden_z`` (its input
    dimension shrinks whenever hidden dimensions are pruned). There is
    accordingly no DistilBERT-style ``pre_classifier`` step. Also exposes
    an optional ``layer_transformation`` projection for layer-wise
    distillation, mirroring the official ``do_layer_distill`` flag.
    """

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.config = config

        self.transformer = CoFiGPT2Model(config)
        self.score = nn.Linear(config.n_embd, self.num_labels, bias=False)

        self.do_layer_distill = getattr(config, "do_layer_distill", False)
        if self.do_layer_distill:
            self.layer_transformation = nn.Linear(config.n_embd, config.n_embd)
        else:
            self.layer_transformation = None

        self.post_init()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        """
        Loads a *dense* (unpruned) checkpoint into the CoFi classes, e.g. a
        fine-tuned ``gpt2`` teacher, so it can be used as the starting
        point for CoFi training. For loading an already physically-pruned
        compact checkpoint (where layer shapes vary), use
        ``cofi_utils.load_compact_model`` instead -- that path infers each
        layer's shape from the checkpoint itself before construction.
        """
        if os.path.isdir(pretrained_model_name_or_path):
            weights_path = os.path.join(pretrained_model_name_or_path, "pytorch_model.bin")
            if os.path.exists(weights_path):
                weights = torch.load(weights_path, map_location="cpu")
            else:
                dense = GPT2ForSequenceClassification.from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
                weights = dense.state_dict()
        else:
            dense = GPT2ForSequenceClassification.from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
            weights = dense.state_dict()

        config = kwargs.get("config", None)
        if config is None:
            config = AutoConfig.from_pretrained(pretrained_model_name_or_path)
            if config.n_inner is None:
                config.n_inner = 4 * config.n_embd
            config.do_layer_distill = False

        model = cls(config)
        missing, unexpected = model.load_state_dict(weights, strict=False)
        expected_missing = {"layer_transformation.weight", "layer_transformation.bias"}
        unexpected_missing = [m for m in missing if m not in expected_missing]
        if unexpected_missing:
            logger.warning(f"Unexpected missing keys when loading dense weights: {unexpected_missing}")
        if unexpected:
            logger.warning(f"Unexpected extra keys when loading dense weights: {unexpected}")
        return model

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        inputs_embeds=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        head_z=None,
        head_layer_z=None,
        intermediate_z=None,
        mlp_z=None,
        hidden_z=None,
        inference: bool = False,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        transformer_outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            head_z=head_z,
            head_layer_z=head_layer_z,
            intermediate_z=intermediate_z,
            mlp_z=mlp_z,
            hidden_z=hidden_z,
            inference=inference,
        )

        hidden_states = transformer_outputs[0]  # (bs, seq_len, n_embd)
        logits = self.score(hidden_states)  # (bs, seq_len, num_labels)

        batch_size = input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]

        if self.config.pad_token_id is None:
            sequence_lengths = -1
        elif input_ids is not None:
            # Index of the last non-pad token, mirroring stock
            # GPT2ForSequenceClassification exactly (relies on
            # tokenizer.pad_token == tokenizer.eos_token, per the FNN
            # reference notebooks).
            sequence_lengths = torch.eq(input_ids, self.config.pad_token_id).int().argmax(-1) - 1
            sequence_lengths = (sequence_lengths % input_ids.shape[-1]).to(logits.device)
        else:
            sequence_lengths = -1

        pooled_logits = logits[torch.arange(batch_size, device=logits.device), sequence_lengths]

        loss = None
        if labels is not None:
            if self.num_labels == 1:
                loss_fct = MSELoss()
                loss = loss_fct(pooled_logits.view(-1), labels.view(-1))
            else:
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(pooled_logits.view(-1, self.num_labels), labels.view(-1))

        if not return_dict:
            output = (pooled_logits,) + transformer_outputs[1:]
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutput(
            loss=loss,
            logits=pooled_logits,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
        )
