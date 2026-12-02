"""Paired Random Forest and CatBoost evaluation on BACE scaffold holdouts."""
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
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train import prepare_dataset, scaffolds, select_scaffold_split, to_fingerprints


MODELS = ("random_forest", "catboost")
METRICS = ("roc_auc", "average_precision")


def summarize(values: list[float]) -> dict:
    """Descriptive statistics across holdouts; not confidence intervals."""
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def compare_models(
    frame: pd.DataFrame,
    repeats: int = 10,
    seed: int = 42,
    n_estimators: int = 300,
    cat_iterations: int = 300,
) -> dict:
    """Fit both algorithms on the exact same predefined scaffold splits."""
    if repeats < 1 or n_estimators < 1 or cat_iterations < 1:
        raise ValueError("Repeats and iteration counts must be positive")
    cleaned = prepare_dataset(frame)
    fingerprints = to_fingerprints(cleaned["smiles"])
    labels = cleaned["label"].to_numpy(dtype=np.int64)
    groups = np.asarray(scaffolds(cleaned["smiles"]))
    records = []

    for i in range(repeats):
        train, test, split_seed = select_scaffold_split(
            labels, groups.tolist(), seed + 100 * i
        )
        assert set(groups[train]).isdisjoint(set(groups[test]))
        assert set(labels[train]) == set(labels[test]) == {0, 1}

        rf = RandomForestClassifier(
            n_estimators=n_estimators,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        )
        cat = CatBoostClassifier(
            iterations=cat_iterations,
            depth=5,
            learning_rate=0.05,
            l2_leaf_reg=3.0,
            loss_function="Logloss",
            random_seed=seed,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
        )
        rf.fit(fingerprints[train], labels[train])
        cat.fit(fingerprints[train], labels[train])

        scores = {
            "random_forest": rf.predict_proba(fingerprints[test])[:, 1],
            "catboost": cat.predict_proba(fingerprints[test])[:, 1],
        }
        values = {
            name: {
                "roc_auc": float(roc_auc_score(labels[test], probabilities)),
                "average_precision": float(
                    average_precision_score(labels[test], probabilities)
                ),
            }
            for name, probabilities in scores.items()
        }
        records.append({
            "repeat": i + 1,
            "split_seed": int(split_seed),
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "test_positive_prevalence": float(labels[test].mean()),
            **values,
        })

    summary = {
        model: {
            metric: summarize([record[model][metric] for record in records])
            for metric in METRICS
        }
        for model in MODELS
    }
    differences = {
        metric: summarize([
            record["catboost"][metric] - record["random_forest"][metric]
            for record in records
        ])
        for metric in METRICS
    }
    return {
        "dataset": "MoleculeNet BACE (classification)",
        "evaluation": "Paired scaffold-group holdouts, fixed hyperparameters, no tuning",
        "representation": "Morgan fingerprints, radius 2, 2048 bits",
        "n_unique_molecules": int(len(cleaned)),
        "repeats": repeats,
        "seed": seed,
        "model_configuration": {
            "random_forest": {
                "n_estimators": n_estimators, "min_samples_leaf": 2,
                "random_state": seed,
            },
            "catboost": {
                "iterations": cat_iterations, "depth": 5,
                "learning_rate": 0.05, "l2_leaf_reg": 3.0,
                "loss_function": "Logloss", "random_seed": seed,
            },
        },
        "summary": summary,
        "paired_difference_catboost_minus_rf": differences,
        "splits": records,
    }


def save_comparison_figures(result: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    x = np.arange(1, result["repeats"] + 1)
    for metric, label, filename in (
        ("roc_auc", "ROC-AUC", "comparison_roc_auc.png"),
        ("average_precision", "Average precision", "comparison_average_precision.png"),
    ):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for model, name in (("random_forest", "Random Forest"), ("catboost", "CatBoost")):
            y = [record[model][metric] for record in result["splits"]]
            ax.plot(x, y, marker="o", linewidth=1.5, markersize=5, label=name)
        ax.set(xlabel="Scaffold split", ylabel=label, title=f"BACE: paired {label} comparison")
        ax.set_xticks(x)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=160)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/raw/bace.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/model_comparison.json"))
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = compare_models(pd.read_csv(args.data), repeats=args.repeats, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    save_comparison_figures(result, args.output.parent)
    print(json.dumps({
        "repeats": result["repeats"],
        "summary": result["summary"],
        "paired_difference_catboost_minus_rf": result["paired_difference_catboost_minus_rf"],
    }, indent=2))


if __name__ == "__main__":
    main()
