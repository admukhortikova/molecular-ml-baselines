from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from train import prepare_dataset, scaffolds, select_scaffold_split, to_fingerprints


def test_preparation_removes_duplicates_and_conflicts():
    frame = pd.DataFrame(
        {
            "mol": ["CCO", "CCO", "CCN", "CCN", "c1ccccc1", "CCCl", "bad"],
            "Class": [1, 1, 0, 1, 0, 1, 0],
        }
    )
    cleaned = prepare_dataset(frame)
    assert cleaned["smiles"].nunique() == len(cleaned)
    assert "CCN" not in cleaned["smiles"].tolist()
    assert len(cleaned) == 3


def test_fingerprints_and_scaffolds():
    smiles = ["CCO", "c1ccccc1"]
    fingerprints = to_fingerprints(smiles)
    assert fingerprints.shape == (2, 2048)
    assert set(np.unique(fingerprints)).issubset({0, 1})
    assert scaffolds(smiles)[1] == "c1ccccc1"


def test_scaffold_groups_do_not_overlap():
    groups = ["a", "a", "b", "b", "c", "c", "d", "d", "e", "e", "f", "f"]
    labels = np.array([0, 1] * 6)
    train_idx, test_idx, _ = select_scaffold_split(labels, groups, seed=42)
    train_groups = {groups[i] for i in train_idx}
    test_groups = {groups[i] for i in test_idx}
    assert train_groups.isdisjoint(test_groups)
    assert sorted(np.r_[train_idx, test_idx].tolist()) == list(range(len(labels)))
