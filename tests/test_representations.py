"""Regression tests for RDKit descriptor versus Morgan feature comparisons."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_representations import (
    DESCRIPTOR_NAMES, to_descriptors, compare_representations, save_plots,
)

SMILES = [
    "c1ccccc1", "Cc1ccccc1", "CCO", "CCN", "C1CCCCC1", "CC1CCCCC1",
    "c1ccncc1", "Cc1ccncc1", "c1ccoc1", "Cc1ccoc1",
    "C1CCNCC1", "CC1CCNCC1", "c1ccsc1", "Cc1ccsc1",
]


def test_descriptor_values_and_order():
    x = to_descriptors(["CCO", "c1ccccc1"])
    assert x.shape == (2, len(DESCRIPTOR_NAMES))
    assert np.isfinite(x).all()
    assert x[0, DESCRIPTOR_NAMES.index("MolWt")] > 0
    assert x[0, DESCRIPTOR_NAMES.index("RingCount")] == 0
    assert x[1, DESCRIPTOR_NAMES.index("RingCount")] == 1


def test_invalid_smiles_is_rejected():
    with pytest.raises(ValueError):
        to_descriptors(["not-a-smiles"])


def test_paired_feature_comparison_and_figures(tmp_path):
    data = pd.DataFrame({"mol": SMILES, "Class": [i % 2 for i in range(len(SMILES))]})
    result = compare_representations(
        data, repeats=2, seed=2, rf_trees=15, cat_iterations=12
    )
    assert len(result["splits"]) == 2
    assert result["splits"][0]["split_seed"] != result["splits"][1]["split_seed"]
    for row in result["splits"]:
        for feature in ("morgan", "descriptors"):
            for name in ("random_forest", "catboost"):
                assert 0 <= row[feature][name]["roc_auc"] <= 1
        assert row["n_train"] + row["n_test"] == result["n_unique_molecules"]
    assert "mean" in result["paired_descriptor_minus_morgan"]["random_forest"]["roc_auc"]
    save_plots(result, tmp_path)
    assert (tmp_path / "representation_roc_auc.png").is_file()
    assert (tmp_path / "representation_average_precision.png").is_file()
