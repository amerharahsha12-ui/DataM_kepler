# Stage 4: KNN & Gaussian Naive Bayes

Same train/test rows and the same two settings (`with_flags`, `no_flags`) as Stage 3.

| Step | Notebook | Script | Output files |
|---|---|---|---|
| 1. Baseline (StandardScaler) | `kepler-knn-nb-baseline.ipynb` | `model_knn_nb_baseline.py` | `stage4_baseline_*` |
| 2. **Adopted models** (quantile transform) | `kepler-knn-nb.ipynb` | `model_knn_nb.py` | `stage4_*` without `baseline` |

**Stage 5 should use the adopted models.** The baseline shows the problem that step 2 solves.

## Results of the adopted models

| Setting | Model | Selected configuration | CV Macro-F1 | Nested CV | Test accuracy | Test Macro-F1 | Test weighted F1 |
|---|---|---|---|---|---|---|---|
| with_flags | KNN | Euclidean, k = 11, distance weights | 0.8198 ± 0.0082 | 0.815 | 0.8437 | 0.7976 | 0.843 |
| with_flags | Gaussian NB | no `*_err2`, var_smoothing = 1e-2 | 0.8290 ± 0.0136 | 0.828 | 0.8687 | 0.8249 | 0.868 |
| no_flags | KNN | Manhattan, k = 9, uniform weights | 0.7031 ± 0.0071 | 0.700 | 0.7501 | 0.7041 | 0.748 |
| no_flags | Gaussian NB | no `*_err2`, var_smoothing = 1e-9 | 0.6414 ± 0.0113 | 0.643 | 0.6427 | 0.6293 | 0.653 |

Baseline test Macro-F1, same order: 0.7809, 0.6438, 0.6440, 0.3778.

- Every choice was made by cross-validation on TRAIN. Nested CV confirms the CV scores.
- With shuffled labels, Macro-F1 falls to chance (at most 0.33), so the pipeline does not leak.
- With flags, KNN and Naive Bayes are close: their CV difference is within the fold variation.
- The test set was scored twice, once for the baseline and once for the adopted models. No choice was
  based on it; please do not tune further against it.

## Reproduce

```
cd Data-Mining-Project
pip install -r requirements_stage4.txt
cd notebook
python model_knn_nb_baseline.py
python model_knn_nb.py
```

Or run the two notebooks in the same order. They take about 1.5 and 3.5 minutes. Seed: 42, Python 3.13.
From a terminal, each figure opens in a window; close it to continue, or set `MPLBACKEND=Agg`.

## Files for Stage 5 (`results/`)

| File | Content |
|---|---|
| `stage4_summary.csv` | Same columns as `stage3_summary.csv`; the two can be concatenated |
| `stage4_metrics.csv` | All metrics, CV and nested CV, fit and prediction time |
| `stage4_classification_reports.csv` | Precision, recall, F1 and support per class |
| `stage4_test_predictions.csv` | True/predicted label and class probabilities per test row |
| `stage4_cv_results.csv` | Every tested configuration |
| `stage4_model_settings.json` | Selected hyperparameters and feature lists |
| `stage4_final_models.joblib` | `{"<setting>__<model>": {"model", "features"}}`, as in Stage 3 |
| `stage4_*.png` | K vs. CV, confusion matrices, class-level performance |

Quick start:

```python
import joblib, pandas as pd
summary = pd.concat([pd.read_csv("../results/stage3_summary.csv"),
                     pd.read_csv("../results/stage4_summary.csv")])
X_test = pd.read_csv("../data/kepler_test_raw.csv").drop(columns="target")
models = {**joblib.load("../results/stage3_final_models.joblib"),
          **joblib.load("../results/stage4_final_models.joblib")}
for name, m in models.items():
    y_pred = m["model"].predict(X_test[m["features"]])
```

All models take **raw** features (`kepler_test_raw.csv`), not the scaled file. Classes:
0 = CANDIDATE, 1 = CONFIRMED, 2 = FALSE POSITIVE.

## Points to know before comparing

1. **Leakage:** the `koi_fpflag_*` columns come from the vetting process that also assigns the
   label. In TRAIN, 98 % of the rows with a raised flag are FALSE POSITIVE. Report both settings.
2. **Stage 3 results:** this branch contains the updated Stage 3 files of 25 December 2026.
   `stage3_summary.csv`, the saved models and `kepler-dt-rf.ipynb` now agree (Decision Tree with
   flags: test Macro-F1 0.8431). Stage 5 results computed before this update must be rerun.
3. **CV scores are only approximately comparable with Stage 3**, because the folds can differ
   between scikit-learn versions. Test scores are directly comparable.
4. **Class imbalance:** no resampling. Macro-F1 is optimized, and equal class priors were tested for
   Naive Bayes (not selected).
5. **Imputation:** the shared raw files were imputed with medians of all of TRAIN. Refitting the
   medians inside each fold changed Macro-F1 by at most 0.0004.
6. **Cleaned file:** the split files contain the 9,198 rows of `kepler_cleaned_final.csv` from branch
   `data_claening_by_malek_fixed`. The copy in this branch is the older one with 9,200 rows.
   This does not affect the models.
