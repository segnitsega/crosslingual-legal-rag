"""Continue XLM-R pretraining with masked language modeling on legal text."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset

CORPUS_PATH = Path("data/processed/corpus.jsonl")
OUTPUT_DIR = Path("models/mlm-legal-xlm-roberta")
BASE_MODEL = "xlm-roberta-base"


def load_corpus(path: Path = CORPUS_PATH) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    with path.open(encoding="utf-8") as corpus_file:
        for line_number, line in enumerate(corpus_file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            text = row.get("text_norm")
            lang = row.get("lang")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{path}:{line_number}: missing non-empty 'text_norm'")
            if lang not in {"am", "om"}:
                raise ValueError(
                    f"{path}:{line_number}: expected lang 'am' or 'om', got {lang!r}"
                )
            records.append({"text": text, "lang": lang})
    if len(records) < 2:
        raise ValueError(f"At least two legal text records are required in {path}")
    return records


def split_corpus(
    records: list[dict[str, str]],
    validation_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")

    by_language: dict[str, list[dict[str, str]]] = {}
    for record in records:
        by_language.setdefault(record["lang"], []).append(record)

    rng = random.Random(seed)
    train_records: list[dict[str, str]] = []
    validation_records: list[dict[str, str]] = []
    for language_records in by_language.values():
        shuffled = language_records.copy()
        rng.shuffle(shuffled)
        if len(shuffled) < 2:
            train_records.extend(shuffled)
            continue
        validation_size = min(
            len(shuffled) - 1,
            max(1, round(len(shuffled) * validation_fraction)),
        )
        validation_records.extend(shuffled[:validation_size])
        train_records.extend(shuffled[validation_size:])

    if not train_records or not validation_records:
        raise ValueError("The corpus must produce non-empty train and validation splits")
    return train_records, validation_records


class TokenizedTextDataset(Dataset[dict[str, list[int]]]):
    def __init__(
        self,
        texts: list[str],
        tokenizer: Any,
        max_length: int,
    ) -> None:
        self.encodings: dict[str, list[list[int]]] = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            add_special_tokens=True,
        )

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return {key: values[index] for key, values in self.encodings.items()}


def adapt_mlm(
    corpus_path: Path = CORPUS_PATH,
    output_dir: Path = OUTPUT_DIR,
    model_name: str = BASE_MODEL,
    *,
    epochs: float = 1.0,
    max_steps: int | None = None,
    batch_size: int = 2,
    max_length: int = 128,
    validation_fraction: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    if epochs <= 0:
        raise ValueError("epochs must be greater than zero")
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be greater than zero")
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero")
    if max_length < 2:
        raise ValueError("max_length must be at least two")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}; choose another path"
        )

    from transformers import (
        AutoModelForMaskedLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    records = load_corpus(corpus_path)
    train_records, validation_records = split_corpus(
        records, validation_fraction=validation_fraction, seed=seed
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.mask_token_id is None:
        raise ValueError(f"Tokenizer for {model_name!r} has no mask token")
    model = AutoModelForMaskedLM.from_pretrained(model_name)

    train_dataset = TokenizedTextDataset(
        [record["text"] for record in train_records], tokenizer, max_length
    )
    validation_dataset = TokenizedTextDataset(
        [record["text"] for record in validation_records], tokenizer, max_length
    )
    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=0.15,
    )
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        max_steps=max_steps if max_steps is not None else -1,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=5e-5,
        weight_decay=0.01,
        optim="adamw_torch",
        eval_strategy="no",
        save_strategy="no",
        logging_strategy="steps",
        logging_steps=1 if max_steps is not None else 50,
        gradient_checkpointing=True,
        seed=seed,
        data_seed=seed,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=collator,
        processing_class=tokenizer,
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(output_dir)

    metrics = {
        "base_model": model_name,
        "adaptation": "masked_language_modeling",
        "corpus": str(corpus_path),
        "corpus_records": len(records),
        "train_records": len(train_records),
        "validation_records": len(validation_records),
        "epochs": epochs,
        "max_steps": max_steps,
        "batch_size": batch_size,
        "max_length": max_length,
        "seed": seed,
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "training_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(
        f"saved MLM-adapted model to {output_dir} "
        f"(train={len(train_records)}, validation={len(validation_records)}, "
        f"eval_loss={eval_metrics.get('eval_loss')})"
    )
    return metrics


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Continue XLM-R masked-language-model pretraining on legal text"
    )
    parser.add_argument("--corpus", type=Path, default=CORPUS_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument(
        "--max-steps",
        type=int,
        help="Stop after this many optimizer steps instead of completing all epochs",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    adapt_mlm(
        corpus_path=args.corpus,
        output_dir=args.output_dir,
        model_name=args.model,
        epochs=args.epochs,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        max_length=args.max_length,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )


if __name__ == "__main__":
    _cli()
