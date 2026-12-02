"""Evaluate BACE molecular classification on repeated scaffold-group splits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay, average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train import prepare_dataset, scaffolds, select_scaffold_split, to_fingerprints


def run_repeated(data: pd.DataFrame, n_splits: int = 10, seed: int = 42):
    """Repeat a fixed-model benchmark on distinct, predetermined group holdouts."""
    if n_splits < 1:
        raise ValueError("n_splits must be positive")
    cleaned = prepare_dataset(data)
    x = to_fingerprints(cleaned["smiles"])
    y = cleaned["label"].to_numpy(dtype=np.int64)
    groups = np.asarray(scaffolds(cleaned["smiles"]))
    records, predictions = [], []
    for i in range(n_splits):
        train, test, split_seed = select_scaffold_split(y, groups.tolist(), seed + 100 * i)
        if not set(groups[train]).isdisjoint(set(groups[test])):
            raise AssertionError("Scaffold overlap between train and test")
        model = RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=-1
        )
        model.fit(x[train], y[train])
        scores = model.predict_proba(x[test])[:, 1]
        baseline = DummyClassifier(strategy="prior")
        baseline.fit(x[train], y[train])
        baseline_scores = baseline.predict_proba(x[test])[:, 1]
        records.append({
            "repeat": i + 1, "split_seed": int(split_seed),
            "n_train": int(len(train)), "n_test": int(len(test)),
            "n_scaffolds_train": int(len(set(groups[train]))),
            "n_scaffolds_test": int(len(set(groups[test]))),
            "test_positive_prevalence": float(np.mean(y[test])),
            "rf_roc_auc": float(roc_auc_score(y[test], scores)),
            "rf_average_precision": float(average_precision_score(y[test], scores)),
            "prior_roc_auc": float(roc_auc_score(y[test], baseline_scores)),
            "prior_average_precision": float(average_precision_score(y[test], baseline_scores)),
        })
        predictions.append((y[test], scores))
    summary = {}
    for metric in ("rf_roc_auc", "rf_average_precision", "prior_roc_auc", "prior_average_precision"):
        values = [r[metric] for r in records]
        summary[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if n_splits > 1 else None,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }
    return {
        "dataset": "MoleculeNet BACE (classification)",
        "method": "Repeated independent scaffold-group holdouts; fixed model, no tuning",
        "n_unique_molecules": int(len(y)), "n_repeats": n_splits,
        "base_seed": seed, "summary": summary, "splits": records
    }, predictions


def save_curves(predictions, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    for kind, filename in (("roc", "roc_curves.png"), ("pr", "precision_recall_curves.png")):
        fig, ax = plt.subplots(figsize=(6.5, 5))
        for y_true, scores in predictions:
            if kind == "roc":
                display = RocCurveDisplay.from_predictions(
                    y_true, scores, ax=ax, name="Scaffold split"
                )
                display.line_.set_alpha(0.35)
            else:
                display = PrecisionRecallDisplay.from_predictions(
                    y_true, scores, ax=ax, name="Scaffold split"
                )
                display.line_.set_alpha(0.35)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend([handles[0]], ["Individual scaffold splits"], loc="best")
        ax.set_title("BACE: repeated scaffold-group holdouts")
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/raw/bace.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/repeated_metrics.json"))
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result, predictions = run_repeated(pd.read_csv(args.data), args.repeats, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    save_curves(predictions, args.output.parent)
    print(json.dumps({"n_repeats": result["n_repeats"], "summary": result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
