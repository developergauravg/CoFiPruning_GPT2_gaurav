from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

from cofi_gpt2.data import load_task_config, load_tokenized_dataset, load_gpt2_tokenizer
from cofi_gpt2.metrics import evaluate_model, model_size_mb
from cofi_gpt2.utils import default_device, ensure_dir, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune dense GPT-2 baseline.")
    parser.add_argument("--task", choices=["sst2", "qnli", "ag_news"], required=True)
    parser.add_argument("--config", default="configs/tasks.yaml")
    parser.add_argument("--model-name", default="gpt2")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_task_config(args.config, args.task)
    set_seed(cfg.seed)
    device = default_device()

    datasets, collator = load_tokenized_dataset(cfg, args.model_name)
    tokenizer = load_gpt2_tokenizer(args.model_name)
    train_loader = DataLoader(
        datasets["train"],
        batch_size=cfg.train_batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    eval_loader = DataLoader(
        datasets["eval"],
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=cfg.num_labels)
    # GPT-2 has no dedicated pad token; every FNN reference notebook sets
    # tokenizer.pad_token = tokenizer.eos_token and then wires that id onto
    # the model config so sequence-classification pooling can locate the
    # last non-pad token. problem_type mirrors the notebooks exactly.
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.problem_type = "single_label_classification"
    model.to(device)

    epochs = args.epochs or cfg.num_train_epochs
    lr = args.learning_rate or cfg.learning_rate
    weight_decay = args.weight_decay if args.weight_decay is not None else cfg.weight_decay
    warmup_steps = args.warmup_steps if args.warmup_steps is not None else cfg.warmup_steps

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    for epoch in range(epochs):
        model.train()
        progress = tqdm(train_loader, desc=f"{args.task} dense epoch {epoch + 1}/{epochs}")
        for batch in progress:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            progress.set_postfix(loss=f"{loss.item():.4f}")

    out_dir = ensure_dir(Path(args.output_dir) / args.task / "dense")
    model.save_pretrained(out_dir)
    metrics = evaluate_model(model, eval_loader, device)
    save_json(
        {
            "task": args.task,
            "model_name": args.model_name,
            "accuracy": metrics.accuracy,
            "precision_macro": metrics.precision_macro,
            "recall_macro": metrics.recall_macro,
            "f1_macro": metrics.f1_macro,
            "latency_s_per_example": metrics.latency_s,
            "parameter_size_mb": model_size_mb(model),
            "epochs": epochs,
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "warmup_steps": warmup_steps,
            "device": str(device),
        },
        out_dir / "metrics.json",
    )
    print(f"Saved dense baseline to {out_dir}")


if __name__ == "__main__":
    main()
