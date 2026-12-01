# Molecular activity classification: BACE baseline

A small, reproducible benchmark for binary molecular activity prediction using the public [MoleculeNet BACE dataset](https://deepchem.readthedocs.io/en/latest/api_reference/moleculenet.html). The goal is to establish a straightforward fingerprint-based baseline and document how the evaluation split affects interpretation.

## Method

- Parse and canonicalize SMILES with RDKit; remove exact duplicates and structures with conflicting labels.
- Compute 2,048-bit Morgan fingerprints (radius 2).
- Split by Bemis–Murcko scaffold groups rather than random molecules.
- Train a Random Forest and compare it with a constant class-prior baseline.
- Report ROC-AUC, average precision, positive-class prevalence and split sizes in JSON.

The test set is kept separate from model fitting. This implementation uses one scaffold-group holdout; it is **not** a repeated cross-validation benchmark or a hyperparameter search. `GroupShuffleSplit(test_size=0.2)` assigns approximately 20% of *scaffold groups* to the test partition, so the fraction of molecules may differ from 20%.

## Requirements

Python 3.10 or later. The project uses RDKit, NumPy, pandas, scikit-learn and pytest.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`.

## Run

```bash
python scripts/download_bace.py
python src/train.py --data data/raw/bace.csv --output results/metrics.json --seed 42
python -m pytest -q
```

The download script obtains `bace.csv` from the [dataset source used by DeepChem](https://github.com/deepchem/deepchem/blob/master/deepchem/molnet/load_function/bace_datasets.py). Dataset files and generated metrics are deliberately excluded from version control. The training script writes the metrics and the split seed to `results/metrics.json`.

## Interpreting the results

Average precision depends on positive-class prevalence, so it should be considered alongside the prevalence reported for the test set. A scaffold split is a useful check against close chemical-series overlap but does not establish performance on arbitrary new chemistry. The first group split containing both classes is selected without looking at model scores.

Further work could include repeated prespecified scaffold splits, uncertainty estimates, validation-only hyperparameter tuning, and descriptor-based or graph-based models.

This is an independent benchmark on public data; it does not contain the original code or results of my master's thesis on DNA-encoded libraries.

## Reference

Wu, Z. et al. (2018). *MoleculeNet: A Benchmark for Molecular Machine Learning*. **Chemical Science**, 9, 513–530. https://doi.org/10.1039/C7SC02664A
