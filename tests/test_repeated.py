from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_repeated import run_repeated, save_curves


def test_repeated_split_summary(tmp_path):
    # Valid small molecules with both labels distributed among several scaffolds.
    smiles = [
        "c1ccccc1", "Cc1ccccc1", "CCO", "CCN", "C1CCCCC1", "CC1CCCCC1",
        "c1ccncc1", "Cc1ccncc1", "c1ccoc1", "Cc1ccoc1",
        "C1CCNCC1", "CC1CCNCC1", "c1ccsc1", "Cc1ccsc1",
    ]
    # The scaffold groups can be used as both train/test when the groups contain both classes.
    labels = [i % 2 for i in range(len(smiles))]
    result, preds = run_repeated(pd.DataFrame({"mol": smiles, "Class": labels}), n_splits=2, seed=2)
    assert result["n_repeats"] == len(result["splits"]) == len(preds) == 2
    assert result["summary"]["rf_roc_auc"]["std"] is not None
    assert result["splits"][0]["split_seed"] != result["splits"][1]["split_seed"]
    save_curves(preds, tmp_path)
    assert (tmp_path / "roc_curves.png").exists()
    assert (tmp_path / "precision_recall_curves.png").exists()
