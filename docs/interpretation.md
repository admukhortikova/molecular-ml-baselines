# Interpretation and methodological limitations

This note discusses the exploratory MoleculeNet BACE classification benchmark in this repository. It separates observations measured in the runs from possible explanations and from questions the present experiments cannot answer.

## Research question

How sensitive is molecular activity prediction to the choice of **representation** (2,048-bit Morgan fingerprints or 17 RDKit 2D descriptors) and **algorithm** (Random Forest or CatBoost), when all combinations are evaluated on the same scaffold-group holdouts?

The underlying dataset contains **1,513 unique molecules after canonicalization, deduplication and label-conflict filtering**. Ten deterministic holdouts use Bemis–Murcko scaffold groups and are scored using ROC-AUC and average precision. This is an exploratory comparison with fixed model settings, not nested cross-validation, hyperparameter optimization, or an external test.

## Results

All figures are mean ± sample standard deviation over ten matched holdouts.

| Model | Molecular representation | ROC-AUC | Average precision |
| --- | --- | ---: | ---: |
| Random Forest | Morgan fingerprints | **0.881 ± 0.017** | **0.837 ± 0.033** |
| Random Forest | 17 RDKit 2D descriptors | 0.816 ± 0.026 | 0.752 ± 0.043 |
| CatBoost | Morgan fingerprints | **0.873 ± 0.021** | **0.832 ± 0.029** |
| CatBoost | 17 RDKit 2D descriptors | 0.809 ± 0.027 | 0.745 ± 0.043 |

The mean *descriptor minus Morgan* difference was −0.0647 ROC-AUC and −0.0842 average precision for Random Forest, and −0.0639 ROC-AUC and −0.0876 average precision for CatBoost.

- **Observed:** Morgan fingerprints scored higher than the 17-descriptor representation in **all 10 matched holdouts** for **both models** and **both metrics**.
- **Observed:** On Morgan fingerprints, Random Forest scored above CatBoost in **7/10** ROC-AUC comparisons and **6/10** average-precision comparisons. The average differences were small: +0.0075 ROC-AUC and +0.0044 average precision in favor of Random Forest.
- **Not established:** that Morgan fingerprints are universally superior, that Random Forest is inherently better than CatBoost, or that these differences have a particular statistical significance. The models were not exhaustively tuned, and the representation comparison pits 2,048 bits against a limited 17-feature descriptor panel.

The full **per-split metrics** are preserved in [`reports/representation_per_split.csv`](../reports/representation_per_split.csv), with eight-decimal rounding. The [successful GitHub Actions run](https://github.com/admukhortikova/molecular-ml-baselines/actions/runs/46894353780) contains full-precision JSON and generated figures.

## What might explain the representation result?

**Hypothesis, not a mechanism demonstrated by these experiments:** Morgan fingerprints encode local atomic neighborhoods that the selected global physicochemical and topological descriptors do not explicitly represent. This may be useful for activity classification when local substructures matter.

However, the comparison also changes feature dimensionality, encoding, sparsity, and information content. The descriptor set was deliberately small, and no descriptor subset search, combination of fingerprint and descriptor features, or systematic model-specific optimization was performed. Therefore the observed difference **cannot be attributed uniquely to one chemical property** or generalized to all descriptor-based approaches.

## Evaluation details that affect interpretation

### Scaffold splits are useful but not a guarantee of chemical novelty

The split is constructed by grouping molecules by Bemis–Murcko scaffolds; scaffold groups do not overlap *within* a train/test pair. This is more stringent than a naïve random molecule split for certain analog series. Nevertheless, two molecules with different scaffolds can still be chemically similar, and the current benchmark does not measure train–test Tanimoto similarity or evaluate prospective chemical series.

The code uses `GroupShuffleSplit(test_size=0.20)`, which assigns approximately 20% of **scaffold groups**, not 20% of molecules, to the test partition. Across the ten observed splits, test sizes ranged from **233 to 418 molecules**. Split selection also requires both activity classes in each partition, so the seeds reflect an explicit class-support constraint.

### Repeated splits are not ten independent external experiments

Within a given split, training and test scaffold groups are disjoint. Across splits, **the same molecules can reappear** in different train and test sets. The reported sample standard deviations describe sensitivity to the selected split; they are **not** confidence intervals and should not be used as ten independent replicates for a significance test.

The benchmark uses a fixed set of ten split seeds (42, 142, ..., 942) and fixed algorithm parameters. It was built iteratively as an exploratory portfolio study; it was not preregistered. The held-out labels were not used for model fitting or hyperparameter optimization, but these results should not be presented as an unbiased estimate of performance after a broad model-selection campaign.

### Average precision changes with class prevalence

The positive-class fraction ranged from **0.331 to 0.507** in the ten test partitions. Average precision depends strongly on this prevalence; comparing AP across different splits without that context can be misleading. The same split indices are used across all four model–representation combinations, so **within-split paired comparisons** are more interpretable than comparisons of raw AP values between different partitions.

ROC-AUC measures ranking discrimination, not probability calibration. Neither metric here establishes clinical, biochemical, or screening usefulness at a chosen decision threshold.

### Dataset and label limitations

The BACE labels represent the benchmark's activity classification, not a new wet-lab experiment performed for this repository. Canonicalization, duplicate removal, and removal of contradictory labels define the analyzed sample. The present work does not assess experimental uncertainty, batch effects, assay transfer, systematic label errors, or potential overlap with external molecular libraries.

The study uses only a single public benchmark and no out-of-domain experimental validation. It does not include the original results or source code of the author's separate MSc thesis on DNA-encoded libraries.

## What to test next

1. **Internal validation for model selection.** Tune parameters on training-only scaffold folds, then evaluate once on held-out scaffold groups. Record an untouched test protocol.
2. **Representation sensitivity.** Compare more extensive RDKit descriptor sets, different Morgan radii and lengths, and combined fingerprints plus descriptors. Keep the same split indices when comparing alternatives.
3. **Distribution-shift assessment.** Quantify train–test fingerprint similarity and scaffold frequencies; consider additional chemical series or external datasets.
4. **Additional evaluation.** Examine calibration, score distributions, uncertainty, and precision/recall at decision thresholds justified by the application.
5. **Reproducibility.** Pin a tested dependency environment and retain machine-readable results and dataset provenance.

## Takeaway

Under the fixed conditions used here, **Morgan fingerprints provided more predictive information than the selected 17-feature RDKit descriptor panel** for both Random Forest and CatBoost. The algorithm comparison was much closer. The evidence supports this *specific exploratory result*, not a universal conclusion about molecular representations or model families.

**Source files:** [representation comparison](../scripts/compare_representations.py), [original model comparison](../scripts/compare_models.py), [per-split score table](../reports/representation_per_split.csv), [ROC-AUC plot](../figures/representation_roc_auc.png), and [average-precision plot](../figures/representation_average_precision.png).
