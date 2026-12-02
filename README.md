# Molecular activity classification: BACE benchmark

A reproducible benchmark for binary molecular activity prediction using the public [MoleculeNet BACE dataset](https://deepchem.readthedocs.io/en/latest/api_reference/moleculenet.html). It compares a fingerprint-based Random Forest baseline with CatBoost on the same scaffold-group holdouts, with explicit evaluation limitations.

## Method

- Parse and canonicalize SMILES with RDKit; remove exact duplicates and structures with conflicting labels.
- Compute 2,048-bit Morgan fingerprints (radius 2).
- Split by Bemis–Murcko scaffold groups rather than random molecules.
- Train Random Forest and CatBoost on the same train/test scaffold splits; retain a constant class-prior baseline for context.
- Report ROC-AUC, average precision, positive-class prevalence and split sizes in JSON.

The test set is kept separate from model fitting. This implementation uses one scaffold-group holdout; it is **not** a repeated cross-validation benchmark or a hyperparameter search. `GroupShuffleSplit(test_size=0.2)` assigns approximately 20% of *scaffold groups* to the test partition, so the fraction of molecules may differ from 20%.

## Requirements

Python 3.10 or later. The project uses RDKit, NumPy, pandas, scikit-learn, CatBoost, matplotlib and pytest.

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
python scripts/compare_models.py --data data/raw/bace.csv --output results/model_comparison.json --repeats 10 --seed 42
python -m pytest -q
```

The download script obtains `bace.csv` from the [dataset source used by DeepChem](https://github.com/deepchem/deepchem/blob/master/deepchem/molnet/load_function/bace_datasets.py). Dataset files and generated metrics are deliberately excluded from version control. The single-split script writes metrics and its split seed to `results/metrics.json`. The repeated evaluation script writes per-split metrics and summary statistics to `results/repeated_metrics.json`, and produces `results/roc_curves.png` and `results/precision_recall_curves.png`. The paired comparison script writes `results/model_comparison.json` and two additional comparison figures. GitHub Actions archives results and publishes the figures in `figures/`.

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

### Diagnostic figures

Each line represents one of the ten scaffold-group holdouts; these are not pooled or averaged curves.

![ROC curves across 10 scaffold-group holdouts](figures/roc_curves.png)

![Precision–recall curves across 10 scaffold-group holdouts](figures/precision_recall_curves.png)

The figure files are checked into this repository and are regenerated by the [GitHub Actions benchmark workflow](.github/workflows/baseline.yml) from the public dataset. They therefore remain visible without downloading a temporary artifact.

[Download the full per-split metrics and workflow artifact](https://github.com/admukhortikova/molecular-ml-baselines/actions/runs/46889456958/artifacts/15607708262) (`repeated_metrics.json`, plus original figures). GitHub may require signing in and retains workflow artifacts for a limited time.

The original single-split results above are retained for reference. The repeated splits share molecules across different test sets, so the standard deviations measure split-to-split variation rather than a confidence interval for future datasets.

## Paired model comparison: Random Forest vs CatBoost

[GitHub Actions run (2 December 2026)](https://github.com/admukhortikova/molecular-ml-baselines/actions/runs/46893664052) successfully evaluated both algorithms on **the same ten predefined scaffold-group holdouts** (base seed 42, successive split seeds 42 + 100i). Each model uses the same 2,048-bit Morgan fingerprints and the same train/test molecules in every repeat. Hyperparameters are fixed in advance; there is no hyperparameter selection or early stopping on the test partitions.

- **Random Forest:** 300 trees, `min_samples_leaf=2`, random seed 42.
- **CatBoost:** 300 boosting iterations, depth 5, learning rate 0.05, L2 regularization 3.0, Logloss objective, random seed 42.

| Model | Mean ROC-AUC ± SD | Mean Average Precision ± SD |
| --- | ---: | ---: |
| **Random Forest** | **0.881 ± 0.017** | **0.837 ± 0.033** |
| CatBoost | 0.873 ± 0.021 | 0.832 ± 0.029 |

Mean paired **CatBoost minus Random Forest** differences were **−0.0075 ROC-AUC** and **−0.0044 average precision**. Random Forest performed slightly better *on average under these fixed configurations*, but these differences should not be interpreted as statistically significant or as a general ranking of the model families. Test sets overlap between repetitions, and average precision is sensitive to the varying positive-class prevalence.

### Side-by-side figures

Each point is a test-set score for one scaffold split. The lines connect split indices for readability, not a learning trajectory.

![Paired ROC-AUC for Random Forest and CatBoost on ten scaffold splits](figures/comparison_roc_auc.png)

![Paired Average Precision for Random Forest and CatBoost on ten scaffold splits](figures/comparison_average_precision.png)

The complete per-split scores, sample counts, paired differences and fixed model settings are stored in [`model_comparison.json` (run artifact)](https://github.com/admukhortikova/molecular-ml-baselines/actions/runs/46893664052/artifacts/15609527332). The checked-in figures remain available after temporary workflow artifacts expire.

## Interpreting the results

Average precision depends on positive-class prevalence, so it should be considered alongside the prevalence reported for the test set. A scaffold split is a useful check against close chemical-series overlap but does not establish performance on arbitrary new chemistry. The first group split containing both classes is selected without looking at model scores.

Further work could include repeated prespecified scaffold splits, uncertainty estimates, validation-only hyperparameter tuning, and descriptor-based or graph-based models.

This is an independent benchmark on public data; it does not contain the original code or results of my master's thesis on DNA-encoded libraries.

## Reference

Wu, Z. et al. (2018). *MoleculeNet: A Benchmark for Molecular Machine Learning*. **Chemical Science**, 9, 513–530. https://doi.org/10.1039/C7SC02664A
