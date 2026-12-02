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

Python 3.10 or later. The project uses RDKit, NumPy, pandas, scikit-learn, matplotlib and pytest.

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
python scripts/evaluate_repeated.py --data data/raw/bace.csv --output results/repeated_metrics.json --repeats 10 --seed 42
python -m pytest -q
```

The download script obtains `bace.csv` from the [dataset source used by DeepChem](https://github.com/deepchem/deepchem/blob/master/deepchem/molnet/load_function/bace_datasets.py). Dataset files and generated metrics are deliberately excluded from version control. The single-split script writes metrics and its split seed to `results/metrics.json`. The repeated evaluation script writes per-split metrics and summary statistics to `results/repeated_metrics.json`, and produces `results/roc_curves.png` and `results/precision_recall_curves.png`. GitHub Actions archives all results and figures as run artifacts.

## Results

The first [GitHub Actions run](https://github.com/admukhortikova/molecular-ml-baselines/actions/runs/46751363149) completed successfully on 1 December 2026 (Python 3.11, seed 42; the run artifact contains the full JSON metrics). All three tests passed.

| Model | ROC-AUC | Average precision |
| --- | ---: | ---: |
| Random Forest | 0.879 | 0.875 |
| Class-prior baseline | 0.500 | 0.497 |

After canonicalization and filtering, the dataset contained 1,513 unique molecules: 1,225 in training and 288 in testing. The split had 536 training scaffolds and 135 test scaffolds, with no scaffolds shared between the two partitions. Test positive-class prevalence was 49.65%.

These are results from **one scaffold-group holdout** (split seed 42), not mean cross-validation scores. They should not be treated as a general estimate of uncertainty, a comparison with published benchmarks, or a guarantee of performance on unseen chemical series.

## Repeated scaffold-group evaluation

The extended benchmark runs ten independent scaffold-group holdouts with a fixed Random Forest configuration, using disjoint groups within each train/test split. It reports the mean, sample standard deviation, minimum and maximum across holdouts and generates ROC and precision–recall curves for each split. These repetitions probe sensitivity to split composition; because test sets can overlap across repetitions, their standard deviation is **not** a confidence interval. No hyperparameters are selected using test data.

The [successful repeated evaluation (2 December 2026)](https://github.com/admukhortikova/molecular-ml-baselines/actions/runs/46889456958) produced the following results (mean ± sample standard deviation over 10 splits):

| Model | ROC-AUC | Average precision |
| --- | ---: | ---: |
| Random Forest | **0.881 ± 0.017** | **0.837 ± 0.033** |
| Class-prior baseline | 0.500 ± 0.000 | 0.437 ± 0.067 |

Random Forest ROC-AUC ranged from 0.854 to 0.902; average precision ranged from 0.777 to 0.883. The splits differ in class prevalence, so average precision is not directly interchangeable across test sets.

[Download the full per-split results and ROC/precision–recall figures](https://github.com/admukhortikova/molecular-ml-baselines/actions/runs/46889456958/artifacts/15607708262) (GitHub Actions artifact: `repeated_metrics.json`, `roc_curves.png`, `precision_recall_curves.png`). GitHub may require signing in and retains workflow artifacts for a limited time.

The original single-split results above are retained for reference. The repeated splits share molecules across different test sets, so the standard deviations measure split-to-split variation rather than a confidence interval for future datasets.

## Interpreting the results

Average precision depends on positive-class prevalence, so it should be considered alongside the prevalence reported for the test set. A scaffold split is a useful check against close chemical-series overlap but does not establish performance on arbitrary new chemistry. The first group split containing both classes is selected without looking at model scores.

Further work could include repeated prespecified scaffold splits, uncertainty estimates, validation-only hyperparameter tuning, and descriptor-based or graph-based models.

This is an independent benchmark on public data; it does not contain the original code or results of my master's thesis on DNA-encoded libraries.

## Reference

Wu, Z. et al. (2018). *MoleculeNet: A Benchmark for Molecular Machine Learning*. **Chemical Science**, 9, 513–530. https://doi.org/10.1039/C7SC02664A
