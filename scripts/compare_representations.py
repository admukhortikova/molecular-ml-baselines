"""Compare Morgan fingerprints and RDKit 2D descriptors on BACE scaffold holdouts."""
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
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train import prepare_dataset, scaffolds, select_scaffold_split, to_fingerprints


# Fixed, interpretable 2D descriptors. No experimental 3D conformations are used.
DESCRIPTOR_NAMES = (
    "MolWt", "MolLogP", "TPSA", "NumHAcceptors", "NumHDonors",
    "NumRotatableBonds", "RingCount", "NumAromaticRings",
    "NumAliphaticRings", "NumSaturatedRings", "FractionCSP3",
    "HeavyAtomCount", "NumHeteroatoms", "NumValenceElectrons",
    "LabuteASA", "BertzCT", "BalabanJ",
)
REPRESENTATIONS = ("morgan", "descriptors")
MODELS = ("random_forest", "catboost")
METRICS = ("roc_auc", "average_precision")


def to_descriptors(smiles: pd.Series | list[str]) -> np.ndarray:
    """Compute 17 fixed RDKit descriptors in a reproducible column order."""
    functions = [getattr(Descriptors, name) for name in DESCRIPTOR_NAMES]
    values = np.empty((len(smiles), len(functions)), dtype=float)
    for row, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES at index {row}")
        values[row] = [float(func(mol)) for func in functions]
    # Rare nonfinite descriptor values are imputed using TRAINING data only.
    values[~np.isfinite(values)] = np.nan
    return values


def summary_statistics(values: list[float]) -> dict:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def make_model(name: str, seed: int, rf_trees: int, cat_iterations: int):
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=rf_trees, min_samples_leaf=2,
            random_state=seed, n_jobs=-1,
        )
    if name == "catboost":
        return CatBoostClassifier(
            iterations=cat_iterations, depth=5, learning_rate=0.05,
            l2_leaf_reg=3.0, loss_function="Logloss", random_seed=seed,
            thread_count=2, verbose=False, allow_writing_files=False,
        )
    raise ValueError(f"Unknown model: {name}")


def compare_representations(
    data: pd.DataFrame,
    repeats: int = 10,
    seed: int = 42,
    rf_trees: int = 300,
    cat_iterations: int = 300,
) -> dict:
    """Compare four combinations on exactly matched scaffold holdouts."""
    if min(repeats, rf_trees, cat_iterations) < 1:
        raise ValueError("Repeats and model iteration counts must be positive")

    cleaned = prepare_dataset(data)
    y = cleaned["label"].to_numpy(dtype=np.int64)
    groups = np.asarray(scaffolds(cleaned["smiles"]))
    features = {
        "morgan": to_fingerprints(cleaned["smiles"]),
        "descriptors": to_descriptors(cleaned["smiles"]),
    }
    rows = []
    for i in range(repeats):
        train, test, split_seed = select_scaffold_split(
            y, groups.tolist(), seed + 100 * i
        )
        assert set(groups[train]).isdisjoint(set(groups[test]))
        row = {
            "repeat": i + 1,
            "split_seed": int(split_seed),
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "test_positive_prevalence": float(y[test].mean()),
        }

        for representation in REPRESENTATIONS:
            x = features[representation]
            x_train, x_test = x[train], x[test]
            if representation == "descriptors":
                imputer = SimpleImputer(strategy="median")
                x_train = imputer.fit_transform(x_train)
                x_test = imputer.transform(x_test)

            row[representation] = {}
            for model_name in MODELS:
                model = make_model(model_name, seed, rf_trees, cat_iterations)
                model.fit(x_train, y[train])
                scores = model.predict_proba(x_test)[:, 1]
                row[representation][model_name] = {
                    "roc_auc": float(roc_auc_score(y[test], scores)),
                    "average_precision": float(
                        average_precision_score(y[test], scores)
                    ),
                }
        rows.append(row)

    summaries = {
        representation: {
            model_name: {
                metric: summary_statistics([
                    row[representation][model_name][metric] for row in rows
                ])
                for metric in METRICS
            }
            for model_name in MODELS
        }
        for representation in REPRESENTATIONS
    }
    paired_delta = {
        model_name: {
            metric: summary_statistics([
                row["descriptors"][model_name][metric]
                - row["morgan"][model_name][metric]
                for row in rows
            ])
            for metric in METRICS
        }
        for model_name in MODELS
    }
    return {
        "dataset": "MoleculeNet BACE (classification)",
        "method": "Identical scaffold-group holdouts across both representations and models",
        "n_unique_molecules": int(len(cleaned)),
        "n_repeats": repeats, "base_seed": seed,
        "representations": {
            "morgan": "RDKit Morgan fingerprint, radius 2, 2048 binary bits",
            "descriptors": list(DESCRIPTOR_NAMES),
        },
        "missing_data_policy": "Median imputation of descriptor values fitted on the training partition only",
        "model_settings": {
            "random_forest": {"n_estimators": rf_trees, "min_samples_leaf": 2, "seed": seed},
            "catboost": {
                "iterations": cat_iterations, "depth": 5,
                "learning_rate": 0.05, "l2_leaf_reg": 3.0, "seed": seed,
            },
        },
        "summary": summaries,
        "paired_descriptor_minus_morgan": paired_delta,
        "splits": rows,
    }


def save_plots(result: dict, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    x = np.arange(1, result["n_repeats"] + 1)
    for metric, label, filename in (
        ("roc_auc", "ROC-AUC", "representation_roc_auc.png"),
        ("average_precision", "Average precision", "representation_average_precision.png"),
    ):
        fig, ax = plt.subplots(figsize=(8, 5))
        for representation, model_name, legend in (
            ("morgan", "random_forest", "RF · Morgan"),
            ("descriptors", "random_forest", "RF · descriptors"),
            ("morgan", "catboost", "CatBoost · Morgan"),
            ("descriptors", "catboost", "CatBoost · descriptors"),
        ):
            values = [
                row[representation][model_name][metric]
                for row in result["splits"]
            ]
            ax.plot(x, values, marker="o", markersize=4, linewidth=1.5,
                    label=legend)
        ax.set_xlabel("Scaffold split")
        ax.set_ylabel(label)
        ax.set_xticks(x)
        ax.set_title("BACE: paired molecular representation comparison")
        ax.grid(alpha=0.2)
        ax.legend(ncol=2)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=160)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/raw/bace.csv"))
    parser.add_argument("--output", type=Path,
                        default=Path("results/representation_comparison.json"))
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = compare_representations(
        pd.read_csv(args.data), repeats=args.repeats, seed=args.seed
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    save_plots(result, args.output.parent)
    print(json.dumps({
        "n_repeats": result["n_repeats"],
        "summary": result["summary"],
        "paired_descriptor_minus_morgan": result["paired_descriptor_minus_morgan"],
    }, indent=2))


if __name__ == "__main__":
    main()
