# Stage 2: EDA and Preprocessing

Main notebook: `EDA_and_Preprocessing_Fixed.ipynb`

## Output files (in `../data`)

| File | Use |
|---|---|
| `kepler_train_raw.csv`, `kepler_test_raw.csv` | Filled, not scaled. Used for training in Stages 3 and 4 |
| `kepler_train_scaled.csv`, `kepler_test_scaled.csv` | Standard-scaled, for distance-based models. Stage 4 does its own scaling inside each fold |
| `kepler_train_groups.csv`, `kepler_test_groups.csv` | Star ID (`kepid`) of each row, for grouped cross-validation |
| `preprocessing_objects.joblib` | Fitted imputer, scaler and label encoder |

Classes: 0 = CANDIDATE, 1 = CONFIRMED, 2 = FALSE POSITIVE.

## Main points

- Split by star: 7,317 training rows and 1,881 test rows, with no star in both.
- Imputation and scaling are fitted on the training data only.
- Outliers are kept, because they carry information about the class.
- The notebook reuses the saved split when it exists, because different scikit-learn versions can create a different split from the same seed.

## Old files, do not use

- `old/`: earlier versions of the cleaning and EDA notebooks, kept for reference.
- `../data/kepler_train_processed.csv` and `../data/kepler_test_processed.csv`, if present: made by the earlier version, which filled missing values before the split.
