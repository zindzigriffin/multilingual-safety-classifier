"""
train.py
--------
Fine-tunes XLM-RoBERTa-base on a combined multilingual hate speech dataset
(HatEval + MLMA) for binary content safety classification.

Usage:
    python src/train.py

Outputs:
    models/xlm-roberta-finetuned/   — saved model weights and tokenizer
    logs/training_results.json      — per-epoch metrics
"""

import os
import json
import logging
from pathlib import Path
from dotenv import load_dotenv

import numpy as np
import torch
from datasets import load_dataset, DatasetDict, concatenate_datasets
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
import wandb

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

MODEL_NAME = "xlm-roberta-base"
OUTPUT_DIR = "models/xlm-roberta-finetuned"
LOGS_DIR = "logs"
MAX_LENGTH = 128
BATCH_SIZE = 16
NUM_EPOCHS = 4
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
SEED = 42

HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN")
WANDB_KEY = os.getenv("WANDB_API_KEY")
USE_WANDB = bool(WANDB_KEY)

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
Path(LOGS_DIR).mkdir(parents=True, exist_ok=True)


# ── Dataset Loading ───────────────────────────────────────────────────────────

def load_hateval():
    """Load HatEval 2019 — English and Spanish binary hate speech."""
    logger.info("Loading HatEval dataset...")
    datasets = []
    for lang in ["en", "es"]:
        try:
            ds = load_dataset("hateval2019", lang, trust_remote_code=True)
            # Rename label column to 'labels' and add language column
            ds = ds.map(lambda x: {"labels": x["label"], "language": lang})
            ds = ds.remove_columns([c for c in ds["train"].column_names
                                    if c not in ["text", "labels", "language"]])
            datasets.append(ds)
            logger.info(f"  HatEval {lang}: {len(ds['train'])} train samples")
        except Exception as e:
            logger.warning(f"  Could not load HatEval {lang}: {e}")
    return datasets


def load_mlma():
    """Load MLMA — Arabic, French, German, English. Collapse to binary labels."""
    logger.info("Loading MLMA dataset...")
    HARMFUL_LABELS = {"hateful", "offensive", "abusive", "disrespectful", "fearful"}

    datasets = []
    for lang in ["ar", "fr", "de", "en"]:
        try:
            ds = load_dataset("MLMA_hate_speech", lang, trust_remote_code=True)
            # Collapse multi-class to binary
            def harmonize(example):
                label_str = example.get("sentiment", example.get("label", "normal"))
                return {
                    "labels": 1 if label_str in HARMFUL_LABELS else 0,
                    "language": lang
                }
            ds = ds.map(harmonize)
            ds = ds.rename_column("tweet", "text") if "tweet" in ds["train"].column_names else ds
            ds = ds.remove_columns([c for c in ds["train"].column_names
                                    if c not in ["text", "labels", "language"]])
            datasets.append(ds)
            logger.info(f"  MLMA {lang}: {len(ds['train'])} train samples")
        except Exception as e:
            logger.warning(f"  Could not load MLMA {lang}: {e}")
    return datasets


def build_combined_dataset():
    """Combine HatEval + MLMA with stratified per-language splits."""
    all_datasets = load_hateval() + load_mlma()

    if not all_datasets:
        raise RuntimeError("No datasets loaded. Check your HuggingFace token and dataset availability.")

    # Combine all train/validation/test splits
    combined = {}
    for split in ["train", "validation", "test"]:
        split_key = split if split != "validation" else "validation"
        # Some datasets use 'test' as validation — handle both
        available = []
        for ds in all_datasets:
            if split_key in ds:
                available.append(ds[split_key])
            elif split == "validation" and "test" in ds:
                # Use a slice of test as validation if no val split exists
                test_split = ds["test"].train_test_split(test_size=0.5, seed=SEED)
                available.append(test_split["train"])
        if available:
            combined[split] = concatenate_datasets(available).shuffle(seed=SEED)

    logger.info(f"\nCombined dataset sizes:")
    for split, ds in combined.items():
        lang_counts = {}
        for lang in ds["language"]:
            lang_counts[lang] = lang_counts.get(lang, 0) + 1
        logger.info(f"  {split}: {len(ds)} total | {lang_counts}")

    return DatasetDict(combined)


# ── Tokenization ──────────────────────────────────────────────────────────────

def tokenize_dataset(dataset, tokenizer):
    def tokenize(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
        )
    return dataset.map(tokenize, batched=True)


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "f1": f1_score(labels, predictions, average="weighted"),
        "precision": precision_score(labels, predictions, average="weighted", zero_division=0),
        "recall": recall_score(labels, predictions, average="weighted", zero_division=0),
    }


# ── Training ──────────────────────────────────────────────────────────────────

def train():
    if USE_WANDB:
        wandb.login(key=WANDB_KEY)
        wandb.init(project=os.getenv("WANDB_PROJECT", "multilingual-safety-classifier"))

    logger.info(f"Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)

    logger.info("Building combined dataset...")
    dataset = build_combined_dataset()

    logger.info("Tokenizing...")
    tokenized = tokenize_dataset(dataset, tokenizer)
    tokenized.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    logger.info(f"Loading model: {MODEL_NAME}")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label={0: "not_harmful", 1: "harmful"},
        label2id={"not_harmful": 0, "harmful": 1},
        token=HF_TOKEN,
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="wandb" if USE_WANDB else "none",
        seed=SEED,
        logging_dir=LOGS_DIR,
        logging_steps=50,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized.get("train"),
        eval_dataset=tokenized.get("validation"),
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    logger.info("Starting training...")
    trainer.train()

    logger.info(f"Saving model to {OUTPUT_DIR}")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    # Final evaluation on test set
    logger.info("Running final evaluation on test set...")
    results = trainer.evaluate(tokenized.get("test"))
    logger.info(f"Test results: {results}")

    with open(f"{LOGS_DIR}/training_results.json", "w") as f:
        json.dump(results, f, indent=2)

    if USE_WANDB:
        wandb.finish()

    return trainer, tokenizer, tokenized


if __name__ == "__main__":
    train()
