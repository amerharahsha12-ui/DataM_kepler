# Kepler Exoplanet Classification Using Machine Learning

Data Mining course project (902432), Al al-Bayt University. Supervisor: Dr. AlaaDdin Al-Shidaifat.

The project classifies signals found by NASA's Kepler telescope into three classes:

- **CONFIRMED**: a verified planet
- **CANDIDATE**: a possible planet that is not verified yet
- **FALSE POSITIVE**: a signal that is not a planet

## Results

Four models were compared on the same 1,881 test rows. Macro-F1 is the main score, because the classes are imbalanced.

| Model | Accuracy, with flags | Macro-F1, with flags | Accuracy, without flags | Macro-F1, without flags |
|---|---|---|---|---|
| **Random Forest** | **0.891** | **0.854** | **0.762** | **0.725** |
| Decision Tree | 0.882 | 0.843 | 0.716 | 0.673 |
| Gaussian Naive Bayes | 0.869 | 0.825 | 0.643 | 0.629 |
| KNN | 0.844 | 0.798 | 0.750 | 0.704 |

The *flags* are four columns (`koi_fpflag_*`) set by NASA during the vetting that also decides the class. They reveal part of the answer, so both settings are reported.

![Model comparison](Data-Mining-Project/results/stage5_model_comparison.png)

## Stages

All notebooks are in `Data-Mining-Project/notebook/`.

| Stage | Notebook | Details |
|---|---|---|
| 1. Data cleaning | `data-cleaning-fixed.ipynb` | [README](Data-Mining-Project/notebook/README.md) |
| 2. EDA and preprocessing | `EDA_and_Preprocessing_Fixed.ipynb` | [README](Data-Mining-Project/notebook/README_stage2_eda.md) |
| 3. Decision Tree and Random Forest | `kepler-dt-rf.ipynb` | [README](Data-Mining-Project/notebook/README_stage3_dt_rf.md) |
| 4. KNN and Naive Bayes | `kepler-knn-nb.ipynb` (baseline: `kepler-knn-nb-baseline.ipynb`) | [README](Data-Mining-Project/notebook/README_stage4_knn_nb.md) |
| 5. Evaluation and comparison | `kepler-evaluation.ipynb` | Explained inside the notebook |

## Folders

```
Data-Mining-Project/
  data/       raw, cleaned, train and test files
  notebook/   notebooks and scripts (old/ holds earlier versions)
  results/    scores, figures and trained models
```

## Run

```
git clone https://github.com/amerharahsha12-ui/DataM_kepler.git
cd DataM_kepler/Data-Mining-Project
pip install -r requirements_stage4.txt seaborn notebook
jupyter notebook
```

Open the notebooks in the order of the stages. The trained models are already in `results/`, so the Stage 5 notebook can be run directly. Stage 3 was trained on Kaggle with scikit-learn 1.6.1; to retrain it locally, use `model_dt_rf.py`.

## Data

Kepler Objects of Interest (cumulative table), NASA Exoplanet Archive: 9,564 rows and 50 columns. After cleaning: 9,198 rows.
