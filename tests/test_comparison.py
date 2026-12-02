"""Tests for the paired model comparison on a small synthetic molecular set."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_models import compare_models, save_comparison_figures


def test_models_use_paired_scaffold_splits(tmp_path):
    smiles = [
        "c1ccccc1", "Cc1ccccc1", "CCO", "CCN", "C1CCCCC1", "CC1CCCCC1",
        "c1ccncc1", "Cc1ccncc1", "c1ccoc1", "Cc1ccoc1",
        "C1CCNCC1", "CC1CCNCC1", "c1ccsc1", "Cc1ccsc1",
    ]
    labels = [i % 2 for i in range(len(smiles))]
    report = compare_models(
        pd.DataFrame({"mol": smiles, "Class": labels}),
        repeats=2, seed=2, n_estimators=15, cat_iterations=12,
    )

    assert report["repeats"] == len(report["splits"]) == 2
    assert report["splits"][0]["split_seed"] != report["splits"][1]["split_seed"]
    for record in report["splits"]:
        assert 0 <= record["random_forest"]["roc_auc"] <= 1
        assert 0 <= record["catboost"]["average_precision"] <= 1
        assert record["n_train"] + record["n_test"] == report["n_unique_molecules"]
    for metric in ("roc_auc", "average_precision"):
        assert report["summary"]["catboost"][metric]["std"] is not None
        assert report["paired_difference_catboost_minus_rf"][metric]["mean"] is not None

    save_comparison_figures(report, tmp_path)
    assert (tmp_path / "comparison_roc_auc.png").is_file()
    assert (tmp_path / "comparison_average_precision.png").is_file()
