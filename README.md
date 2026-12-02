# Molecular activity classification: BACE benchmark

A reproducible benchmark for binary molecular activity prediction using the public [MoleculeNet BACE dataset](https://deepchem.readthedocs.io/en/latest/api_reference/moleculenet.html). It compares Random Forest and CatBoost using Morgan fingerprints and a fixed set of 17 RDKit 2D descriptors on matched scaffold-group holdouts, with explicit evaluation limitations.

## Method

- Parse and canonicalize SMILES with RDKit; remove exact duplicates and structures with conflicting labels.
- Compute 2,048-bit Morgan fingerprints (radius 2).
- Split by Bemis–Murcko scaffold groups rather than random molecules.
- Compare Random Forest and CatBoost on the same scaffold splits using both 2,048-bit Morgan fingerprints and 17 RDKit 2D descriptors; retain a class-prior baseline for context.
- Report ROC-AUC, average precision, positive-class prevalence and split sizes in JSON.

The test set is kept separate from model fitting. The initial baseline uses one scaffold-group holdout, while the extended analyses use ten predetermined holdouts; neither is nested cross-validation or a hyperparameter search. `GroupShuffleSplit(test_size=0.2)` assigns approximately 20% of *scaffold groups* to the test partition, so the fraction of molecules may differ from 20%.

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
python scripts/compare_representations.py --data data/raw/bace.csv --output results/representation_comparison.json --repeats 10 --seed 42
python -m pytest -q
```

The download script obtains `bace.csv` from the [dataset source used by DeepChem](https://github.com/deepchem/deepchem/blob/master/deepchem/molnet/load_function/bace_datasets.py). Dataset files and generated metrics are deliberately excluded from version control. The single-split script writes metrics and its split seed to `results/metrics.json`. The repeated evaluation script writes per-split metrics and summary statistics to `results/repeated_metrics.json`, and produces `results/roc_curves.png` and `results/precision_recall_curves.png`. The model comparison script writes `results/model_comparison.json`, while the representation comparison script writes `results/representation_comparison.json` and two additional representation figures. GitHub Actions archives results and publishes the figures in `figures/`.

## Results

The first [GitHub Actions run](https://github.com/admukhortikova/molecular-ml-baselines/actions/runs/46751363149) completed successfully on 1 December 2026 (Python 3.11, seed 42; the run artifact contains the full JSON metrics). All three tests passed.

| Model | ROC-AUC | Average precision |
| --- | ---: | ---: |
| Random Forest | 0.879 | 0.875 |
| Class-prior baseline | 0.500 | 0.497 |

After canonicalization and filtering, the dataset contained 1,513 unique molecules: 1,225 in training and 288 in testing. The split had 536 training scaffolds and 135 test scaffolds, with no scaffolds shared between the two partitions. Test positive-class prevalence was 49.65%.

These are results from **one scaffold-group holdout** (split seed 42), not mean cross-validation scores. They should not be treated as a general estimate of uncertainty, a comparison with published benchmarks, or a guarantee of performance on unseen chemical series.

## Repeated scaffold-group evaluation

The extended benchmark runs ten seeded scaffold-group holdouts with a fixed Random Forest configuration, using disjoint groups within each train/test split. It reports the mean, sample standard deviation, minimum and maximum across holdouts and generates ROC and precision–recall curves for each split. These repetitions probe sensitivity to split composition; because test sets can overlap across repetitions, their standard deviation is **not** a confidence interval. No hyperparameters are selected using test data.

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

## Molecular representations: Morgan fingerprints vs RDKit 2D descriptors

[Automated run, 2 December 2026](https://github.com/admukhortikova/molecular-ml-baselines/actions/runs/46894353780) evaluated **four model–representation combinations on the same ten scaffold-group train/test splits**. Every combination was trained on identical molecular labels and split indices, with fixed model hyperparameters and no test-set tuning.

- **Morgan:** 2,048-bit binary Morgan fingerprints (radius 2).
- **RDKit descriptors:** 17 prespecified 2D physicochemical/topological descriptors (including molecular weight, logP, TPSA, H-bond counts, ring counts, fraction sp3, and shape/topology measures). The exact ordered descriptor list is in [`scripts/compare_representations.py`](scripts/compare_representations.py).
- **Missing values:** any nonfinite descriptor values are converted to missing values; the median imputer is *fitted on the training partition only* for each split.

| Model | Representation | ROC-AUC, mean ± SD | Average precision, mean ± SD |
| --- | --- | ---: | ---: |
| Random Forest | **Morgan** | **0.881 ± 0.017** | **0.837 ± 0.033** |
| Random Forest | RDKit 2D descriptors | 0.816 ± 0.026 | 0.752 ± 0.043 |
| CatBoost | **Morgan** | **0.873 ± 0.021** | **0.832 ± 0.029** |
| CatBoost | RDKit 2D descriptors | 0.809 ± 0.027 | 0.745 ± 0.043 |

Mean paired **descriptor-minus-Morgan** differences were −0.0647 ROC-AUC / −0.0842 average precision for Random Forest, and −0.0639 ROC-AUC / −0.0876 average precision for CatBoost. For these fixed configurations and this small descriptor set, Morgan fingerprints achieved higher mean scores on both measures. This does **not** establish that fingerprints are generally superior to all RDKit descriptor sets, nor that the differences are statistically significant. Test sets overlap between repeats; these standard deviations describe variation between splits, not confidence intervals.

### Comparison figures

Each point corresponds to one matched scaffold split, not a training iteration.

![ROC-AUC for Random Forest and CatBoost on Morgan fingerprints and 2D RDKit descriptors](figures/representation_roc_auc.png)

![Average precision for Random Forest and CatBoost on Morgan fingerprints and 2D RDKit descriptors](figures/representation_average_precision.png)

[Full per-split metrics, model settings, and figures (GitHub Actions artifact)](https://github.com/admukhortikova/molecular-ml-baselines/actions/runs/46894353780/artifacts/15610387972). The PNGs above are checked into the repository so they remain visible when the temporary artifact expires.

## Interpretation and limitations

A detailed discussion of the observed differences, evaluation design, possible explanations, and remaining uncertainties is available in [**Interpretation and methodological limitations**](docs/interpretation.md). The complete ten-split comparison is also preserved as a [machine-readable CSV](reports/representation_per_split.csv).

Across the ten matched splits, Morgan fingerprints outperformed the selected 17 RDKit descriptors for both algorithms on both metrics. This is **specific to this dataset, limited descriptor panel, and fixed model settings**. It does not establish a universal ranking of representations.

The test partitions use disjoint scaffold groups *within* each split, but test molecules can reappear across repeats; the reported standard deviations are not confidence intervals. Test prevalence varied from 33.1% to 50.7%, which matters for the interpretation of average precision. A scaffold holdout does not guarantee high chemical dissimilarity or performance on external assays.

This is an independent benchmark on public data; it does not contain the original code or results of my master's thesis on DNA-encoded libraries.

## Reference

Wu, Z. et al. (2018). *MoleculeNet: A Benchmark for Molecular Machine Learning*. **Chemical Science**, 9, 513–530. https://doi.org/10.1039/C7SC02664A
