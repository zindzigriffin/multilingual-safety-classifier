"""
safety_evaluator.py
-------------------
Reusable evaluation script for the multilingual content safety classifier.
Produces per-language fairness metrics and surfaces where the model
underprotects or over-flags specific linguistic communities.

Usage:
    python src/safety_evaluator.py

    Or import and use directly:
        from src.safety_evaluator import SafetyEvaluator
        evaluator = SafetyEvaluator("models/xlm-roberta-finetuned")
        results = evaluator.evaluate_from_csv("data/my_dataset.csv")
"""

import os
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR = "models/xlm-roberta-finetuned"
MAX_LENGTH = 128


class SafetyEvaluator:
    """
    Evaluates a fine-tuned content safety classifier with disaggregated
    fairness metrics broken down by language.
    """

    def __init__(self, model_dir: str = MODEL_DIR):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading model from {model_dir} on {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, texts: list[str], batch_size: int = 32) -> list[int]:
        """Run inference on a list of texts. Returns predicted label indices."""
        all_preds = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**encoded).logits
            preds = torch.argmax(logits, dim=-1).cpu().numpy().tolist()
            all_preds.extend(preds)
        return all_preds

    def evaluate_dataframe(self, df: pd.DataFrame) -> dict:
        """
        Evaluate on a DataFrame with columns: text, labels, language.
        Returns overall metrics and per-language disaggregated metrics.
        """
        required = {"text", "labels", "language"}
        if not required.issubset(df.columns):
            raise ValueError(f"DataFrame must have columns: {required}. Got: {set(df.columns)}")

        logger.info(f"Running evaluation on {len(df)} samples...")
        predictions = self.predict(df["text"].tolist())
        df = df.copy()
        df["predictions"] = predictions

        results = {
            "overall": self._compute_metrics(df["labels"].tolist(), predictions),
            "per_language": {},
            "equity_summary": {},
        }

        # Per-language breakdown
        for lang in sorted(df["language"].unique()):
            subset = df[df["language"] == lang]
            lang_metrics = self._compute_metrics(
                subset["labels"].tolist(),
                subset["predictions"].tolist(),
            )
            lang_metrics["n_samples"] = len(subset)
            results["per_language"][lang] = lang_metrics
            logger.info(f"  {lang}: F1={lang_metrics['f1']:.3f} | "
                        f"Precision={lang_metrics['precision']:.3f} | "
                        f"Recall={lang_metrics['recall']:.3f} | "
                        f"FPR={lang_metrics['false_positive_rate']:.3f} | "
                        f"n={lang_metrics['n_samples']}")

        # Equity summary — flag languages that underperform vs overall F1
        overall_f1 = results["overall"]["f1"]
        for lang, metrics in results["per_language"].items():
            gap = overall_f1 - metrics["f1"]
            results["equity_summary"][lang] = {
                "f1_gap_vs_overall": round(gap, 3),
                "status": "underperforming" if gap > 0.05 else "within_threshold",
            }

        return results

    def evaluate_from_csv(self, csv_path: str) -> dict:
        """Load a CSV and evaluate. CSV must have: text, labels, language columns."""
        df = pd.read_csv(csv_path)
        return self.evaluate_dataframe(df)

    def _compute_metrics(self, labels: list, predictions: list) -> dict:
        """Compute classification metrics including false positive rate."""
        labels_arr = np.array(labels)
        preds_arr = np.array(predictions)

        tn, fp, fn, tp = confusion_matrix(labels_arr, preds_arr, labels=[0, 1]).ravel() \
            if len(set(labels_arr)) > 1 else (0, 0, 0, 0)

        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        return {
            "f1": round(f1_score(labels_arr, preds_arr, average="weighted", zero_division=0), 4),
            "precision": round(precision_score(labels_arr, preds_arr, average="weighted", zero_division=0), 4),
            "recall": round(recall_score(labels_arr, preds_arr, average="weighted", zero_division=0), 4),
            "false_positive_rate": round(fpr, 4),
            "classification_report": classification_report(
                labels_arr, preds_arr,
                target_names=["not_harmful", "harmful"],
                zero_division=0,
            ),
        }

    def save_results(self, results: dict, output_path: str = "logs/fairness_audit_results.json"):
        """Save evaluation results to JSON."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        # Remove classification_report from JSON (verbose string — better in notebook)
        clean = json.loads(json.dumps(results, default=str))
        for lang_data in clean.get("per_language", {}).values():
            lang_data.pop("classification_report", None)
        clean["overall"].pop("classification_report", None)
        with open(output_path, "w") as f:
            json.dump(clean, f, indent=2)
        logger.info(f"Results saved to {output_path}")


def run_evaluation():
    """Run full evaluation pipeline from saved model."""
    # Try to load test data — fall back to a sample CSV if not found
    test_csv = "data/test_sample.csv"

    if not Path(test_csv).exists():
        logger.warning(f"{test_csv} not found. Run train.py first to generate test data, "
                       f"or provide your own CSV with columns: text, labels, language")
        return

    evaluator = SafetyEvaluator(MODEL_DIR)
    results = evaluator.evaluate_from_csv(test_csv)
    evaluator.save_results(results)

    print("\n" + "="*60)
    print("FAIRNESS AUDIT SUMMARY")
    print("="*60)
    print(f"\nOverall F1: {results['overall']['f1']}")
    print(f"\nPer-Language Performance:")
    for lang, metrics in results["per_language"].items():
        status = results["equity_summary"][lang]["status"]
        gap = results["equity_summary"][lang]["f1_gap_vs_overall"]
        print(f"  {lang.upper()}: F1={metrics['f1']} | FPR={metrics['false_positive_rate']} "
              f"| Gap={gap:+.3f} | {status.upper()}")

    print("\nFull results saved to logs/fairness_audit_results.json")
    print("Run the fairness audit notebook for visualizations.")


if __name__ == "__main__":
    run_evaluation()
