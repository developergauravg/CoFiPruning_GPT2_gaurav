# CoFi-GPT2

CoFi-style structured pruning for GPT-2, following exactly the same CoFi
pipeline used in the official [CoFiPruning](https://github.com/princeton-nlp/CoFiPruning)
implementation for BERT-base and in the companion `cofi_distilbert` project
for DistilBERT. **No new pruning method is introduced here** -- this project
only adapts the *architecture* (GPT-2's causal, Conv1D-based transformer
blocks) while reusing the identical L0/Hard-Concrete pruning algorithm,
training pipeline, experiment scripts, and CSV/JSON output schema.

## What this is (and is not)

- **Pruning algorithm & architecture adaptation**: ported from the official
  BERT-base CoFiPruning implementation (`models/l0_module.py`,
  `models/modeling_bert.py`, `utils/cofi_utils.py`).
- **Project organization, experiment pipeline, metrics, CSV/JSON generation,
  coding style**: ported from `cofi_distilbert` (`cofi.py`, `data.py`,
  `metrics.py`, `utils.py`, `run_sweep.py`, `train_dense.py`, `run_one.sh`,
  `run_all.sh`).
- **Hyperparameters, tokenizer configuration, preprocessing, dataset
  settings**: taken from the `FNN_PRUNING_GPT2_{SST2,QNLI,AGNEWZ}` reference
  notebooks (dataset identity/fields, `tokenizer.pad_token =
  tokenizer.eos_token`, `padding="max_length"`, `max_length=128`) combined
  with the explicitly specified training hyperparameters: learning rate
  `2e-5`, `3` epochs, batch size `8`, weight decay `0.01`, `500` warmup
  steps, seed `42`.
- **Not implemented**: the notebooks' own FFN-pruning method (magnitude /
  movement / drift scoring with an `alpha`/`beta`/`gamma` grid search over
  score-combination weights). That is a different pruning method and is
  intentionally excluded. `run_sweep.py` does have its own `--alpha`,
  `--beta`, `--gamma` flags, but these are the *CoFi* framework's KL/hidden
  distillation weights and Lagrangian sparsity-regularization weight
  (identical in meaning to `cofi_distilbert`'s flags of the same name) --
  unrelated to the notebooks' grid.

## Package layout

```
src/cofi_gpt2/
  cofi.py                     # activation-masking gate module + hooks (training-time)
  data.py                     # dataset loading/tokenization (GPT-2 tokenizer, pad=eos)
  metrics.py                  # accuracy/F1/precision/recall/latency (unchanged from DistilBERT)
  utils.py                    # seeding, JSON I/O, device helpers (unchanged from DistilBERT)
  pruning/
    config_shim.py            # GPT2Config + CoFi flags (do_distill, do_layer_distill, ...)
    l0_module.py               # official Hard-Concrete L0Module, GPT-2 field mapping
    modeling_gpt2.py            # CoFi GPT-2 model classes (Conv1D-aware, causal, pre-LN)
    cofi_utils.py                # physical (structural) pruning, compact model export/load
```

## Architecture adaptation notes

- GPT-2's `c_attn`/`c_proj`/`c_fc` projections are `Conv1D` layers
  (`weight` shaped `(in_features, out_features)`), the transpose of BERT/
  DistilBERT's `nn.Linear` (`(out_features, in_features)`). Every pruning
  axis in `cofi_utils.py` and `modeling_gpt2.py` is flipped accordingly
  relative to the DistilBERT port; see the module docstrings for exactly
  where.
- GPT-2 is causal (each position attends only to itself and earlier
  positions) and pre-LayerNorm (`x + sublayer(LayerNorm(x))`), unlike BERT/
  DistilBERT's bidirectional, post-LayerNorm (`LayerNorm(sublayer(x) + x)`)
  design. `CoFiGPT2Block` reflects this directly.
- GPT-2 has no `[CLS]` token, no pooler, and no `pre_classifier`. Sequence
  classification pools the *last non-pad token*'s hidden state through a
  bias-free `score` Linear, exactly like stock
  `GPT2ForSequenceClassification` (this relies on `tokenizer.pad_token =
  tokenizer.eos_token`, as in the FNN reference notebooks).
- Weight names throughout (`wte`, `wpe`, `h.{i}.ln_1`, `h.{i}.attn.c_attn`,
  `h.{i}.attn.c_proj`, `h.{i}.ln_2`, `h.{i}.mlp.c_fc`, `h.{i}.mlp.c_proj`,
  `ln_f`, `score`) match stock `transformers` `gpt2` exactly, so a dense
  checkpoint's `state_dict()` loads into these classes with `strict=True`.

## Usage

Identical CLI/interface to `cofi_distilbert`:

```bash
pip install -r requirements.txt
pip install -e .

# Fine-tune a dense GPT-2 baseline only
python train_dense.py --task sst2

# Full CoFi sweep (dense teacher -> soft-masked CoFi training per ratio ->
# physical pruning -> compact model export -> spreadsheet CSV/JSON)
./run_one.sh sst2
./run_all.sh                 # runs sst2, qnli, ag_news
```

Outputs land under `outputs/<task>/`, including
`cofi_gpt2_spreadsheet_results.csv` / `.json` with the same schema as
`cofi_distilbert`'s spreadsheet: `Method`, `Variant / Config`,
`Pruning Ratio`, `Dataset`, `Accuracy`, `Precision (Macro)`,
`Recall (Macro)`, `F1 Score (Macro)`, `Effective Model Size (MB)`,
`Compression Ratio`, `Sparsity (%)`, `Inference Latency (s)`, `Speedup (x)`,
`Energy (Joules)`.
