# Stage 1: Data Cleaning

This stage turns the raw NASA Kepler table into a clean dataset for the next stages.

## Files

| File | Description |
|---|---|
| `../data/raw data.csv` | Original dataset (9,564 rows, 50 columns) |
| `../data/kepler_cleaned_final.csv` | Cleaned dataset (9,198 rows, 43 columns) |
| `data-cleaning-fixed.ipynb` | Cleaning notebook with explanations and output |
| `data_cleaning.py` | The same cleaning code as a script |

## Steps

1. Drop 7 columns, including `koi_score`, `koi_pdisposition` and `kepler_name`, which leak the answer.
2. Check duplicates without the unique ID columns (0 found).
3. Remove 2 rows with invalid values.
4. Remove 364 rows with missing core values.
5. Save, reopen and validate the file.

The 1,529 missing values left in the error-margin columns are filled in Stage 2, after the train/test split, to prevent data leakage.

## Limitation

The removed rows are not spread evenly: 5.99% of FALSE POSITIVE, 2.85% of CANDIDATE and 0.04% of CONFIRMED.

## Run

From this folder:

```
python data_cleaning.py
```

Tools: Python, pandas.
