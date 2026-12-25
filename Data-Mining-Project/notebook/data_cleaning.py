"""
Data Cleaning (Kepler KOI)

Changes vs. the previous version:
  1. NO imputation here. Missing values in the 20 error-margin columns are left
     as NaN and imputed in Stage 2 AFTER the train/test split (prevents leakage).
  2. Duplicate check ignores the unique ID columns (rowid, kepoi_name),
     otherwise it always returns 0.
  3. The input-file search ignores a previous output file and, in the fallback
     search, requires the raw-only columns (koi_score, koi_pdisposition, ...).
  4. Class distribution is printed before/after dropping rows with missing
     core values (to document a possible bias, as a limitation in the report).
"""
from pathlib import Path
import pandas as pd


FILE_NAME = "cumulative.csv"
OUTPUT_NAME = "kepler_cleaned_final.csv"

# Columns that exist only in the RAW file (removed during cleaning)
RAW_ONLY_COLUMNS = {"koi_score", "koi_pdisposition", "kepler_name"}


def find_input_file():
    search_roots = [
        Path.cwd(),
        Path.cwd().parent / "data",
        Path("/kaggle/input"),
        Path("/kaggle/working"),
        Path("/mnt/data"),
        Path("/content"),
    ]

    csv_files = []
    seen_paths = set()

    for root in search_roots:
        if root.is_dir():
            try:
                for path in root.rglob("*.csv"):
                    if path.is_file():
                        resolved_path = path.resolve()
                        if resolved_path not in seen_paths:
                            seen_paths.add(resolved_path)
                            csv_files.append(path)
            except (PermissionError, OSError):
                continue

    # Never re-clean our own output
    csv_files = [p for p in csv_files if p.name.lower() != OUTPUT_NAME.lower()]

    for path in csv_files:
        if path.name.lower() == FILE_NAME.lower():
            return path

    required_columns = set(FINAL_COLUMNS) | RAW_ONLY_COLUMNS
    for path in csv_files:
        try:
            columns = set(pd.read_csv(path, nrows=0).columns)
            if required_columns.issubset(columns):
                return path
        except Exception:
            continue

    available_files = "\n".join(str(path) for path in csv_files[:20])
    if not available_files:
        available_files = "No CSV files were found in the searched folders."

    raise FileNotFoundError(
        "The raw Kepler dataset could not be found. Put the original CSV "
        "(cumulative.csv) in the working folder and run again.\n\n"
        "CSV files found:\n" + available_files
    )


FINAL_COLUMNS = [
    "rowid", "kepid", "kepoi_name", "koi_disposition",
    "koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec",
    "koi_period", "koi_period_err1", "koi_period_err2",
    "koi_time0bk", "koi_time0bk_err1", "koi_time0bk_err2",
    "koi_impact", "koi_impact_err1", "koi_impact_err2",
    "koi_duration", "koi_duration_err1", "koi_duration_err2",
    "koi_depth", "koi_depth_err1", "koi_depth_err2",
    "koi_prad", "koi_prad_err1", "koi_prad_err2",
    "koi_teq",
    "koi_insol", "koi_insol_err1", "koi_insol_err2",
    "koi_model_snr",
    "koi_steff", "koi_steff_err1", "koi_steff_err2",
    "koi_slogg", "koi_slogg_err1", "koi_slogg_err2",
    "koi_srad", "koi_srad_err1", "koi_srad_err2",
    "ra", "dec", "koi_kepmag",
]

ID_COLUMNS = ["rowid", "kepid", "kepoi_name"]
TARGET_COLUMN = "koi_disposition"

ERROR_COLUMNS = [
    "koi_period_err1", "koi_period_err2",
    "koi_time0bk_err1", "koi_time0bk_err2",
    "koi_impact_err1", "koi_impact_err2",
    "koi_duration_err1", "koi_duration_err2",
    "koi_depth_err1", "koi_depth_err2",
    "koi_prad_err1", "koi_prad_err2",
    "koi_insol_err1", "koi_insol_err2",
    "koi_steff_err1", "koi_steff_err2",
    "koi_slogg_err1", "koi_slogg_err2",
    "koi_srad_err1", "koi_srad_err2",
]

CORE_REQUIRED_COLUMNS = [
    "rowid", "kepid", "kepoi_name", "koi_disposition",
    "koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec",
    "koi_period", "koi_time0bk", "koi_impact", "koi_duration",
    "koi_depth", "koi_prad", "koi_teq", "koi_insol", "koi_model_snr",
    "koi_steff", "koi_slogg", "koi_srad", "ra", "dec", "koi_kepmag",
]

NUMERIC_COLUMNS = [
    col for col in FINAL_COLUMNS
    if col not in ID_COLUMNS + [TARGET_COLUMN]
]

# Columns used for the duplicate check (IDs are unique per row by design)
DUPLICATE_SUBSET = [c for c in FINAL_COLUMNS if c not in ("rowid", "kepoi_name")]


def find_invalid_rows(data):
    invalid = pd.Series(False, index=data.index)

    positive_columns = [
        "koi_period", "koi_duration", "koi_prad", "koi_teq",
        "koi_steff", "koi_srad", "koi_model_snr",
    ]
    for column in positive_columns:
        invalid |= data[column].notna() & (data[column] <= 0)

    for column in ["koi_depth", "koi_insol"]:
        invalid |= data[column].notna() & (data[column] < 0)

    flag_columns = [
        "koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec"
    ]
    for column in flag_columns:
        invalid |= data[column].notna() & ~data[column].isin([0, 1])

    invalid |= data["ra"].notna() & ((data["ra"] < 0) | (data["ra"] > 360))
    invalid |= data["dec"].notna() & ((data["dec"] < -90) | (data["dec"] > 90))

    valid_labels = {"CONFIRMED", "CANDIDATE", "FALSE POSITIVE"}
    invalid |= data[TARGET_COLUMN].notna() & ~data[TARGET_COLUMN].isin(valid_labels)

    return invalid


def class_table(series):
    counts = series.value_counts()
    return pd.DataFrame({
        "Count": counts,
        "Percent": (counts / counts.sum() * 100).round(2),
    })


def main():
    input_path = find_input_file()
    if Path("/kaggle/working").exists():
        output_path = Path("/kaggle/working") / OUTPUT_NAME
    elif Path("/mnt/data").exists():
        output_path = Path("/mnt/data") / OUTPUT_NAME
    elif (Path.cwd().parent / "data").exists():
        output_path = Path.cwd().parent / "data" / OUTPUT_NAME
    else:
        output_path = Path.cwd() / OUTPUT_NAME

    print("Data file found:", input_path.name)
    data = pd.read_csv(input_path, low_memory=False)

    rows_before = len(data)
    columns_before = len(data.columns)
    original_columns = list(data.columns)

    print("\n========== Before Cleaning ==========")
    print(f"Number of records: {rows_before:,}")
    print(f"Number of columns: {columns_before:,}")

    missing_required = [col for col in FINAL_COLUMNS if col not in data.columns]
    if missing_required:
        raise ValueError(
            "The file is missing the following required columns: "
            + ", ".join(missing_required)
        )

    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # Keep only the final columns, THEN check duplicates (ignoring unique IDs)
    columns_removed = [col for col in original_columns if col not in FINAL_COLUMNS]
    data = data[FINAL_COLUMNS].copy()

    duplicates_removed = int(data.duplicated(subset=DUPLICATE_SUBSET).sum())
    data = data.drop_duplicates(subset=DUPLICATE_SUBSET).copy()

    invalid_mask = find_invalid_rows(data)
    invalid_rows_removed = int(invalid_mask.sum())
    data = data.loc[~invalid_mask].copy()

    # Drop rows with missing values in the core columns
    dist_before_drop = class_table(data[TARGET_COLUMN])
    rows_before_missing = len(data)
    data = data.dropna(subset=CORE_REQUIRED_COLUMNS).copy()
    missing_core_rows_removed = rows_before_missing - len(data)
    dist_after_drop = class_table(data[TARGET_COLUMN])

    # NOTE: NO imputation here. Error-margin columns keep their NaN values;
    # Stage 2 imputes them with medians computed on the TRAIN split only.
    missing_error_values = int(data[ERROR_COLUMNS].isna().sum().sum())

    data = data[FINAL_COLUMNS].reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False, encoding="utf-8")

    saved_data = pd.read_csv(output_path, low_memory=False)

    # ---- Validation ----
    non_error_columns = [c for c in FINAL_COLUMNS if c not in ERROR_COLUMNS]
    assert saved_data.shape == data.shape, "The saved file dimensions do not match!"
    assert saved_data[non_error_columns].isna().sum().sum() == 0, \
        "Missing values exist outside the error-margin columns!"
    assert int(saved_data[ERROR_COLUMNS].isna().sum().sum()) == missing_error_values, \
        "Unexpected change in missing values of error columns!"
    assert not saved_data.duplicated(subset=DUPLICATE_SUBSET).any(), \
        "Duplicate records still exist!"
    assert all(col in saved_data.columns for col in ID_COLUMNS), "An ID column is missing!"
    assert TARGET_COLUMN in saved_data.columns, "The target column is missing!"
    assert saved_data["rowid"].is_unique, "Duplicate rowid values exist!"
    assert all(col in saved_data.columns for col in ERROR_COLUMNS)

    rows_after = len(saved_data)
    columns_after = len(saved_data.columns)
    total_rows_removed = rows_before - rows_after

    print("\n========== Cleaning Report ==========")
    print(f"Duplicate records removed (ignoring rowid/kepoi_name): {duplicates_removed:,}")
    print(f"Rows removed due to invalid values: {invalid_rows_removed:,}")
    print(f"Rows removed due to missing values in required columns: {missing_core_rows_removed:,}")
    print(f"Total rows removed: {total_rows_removed:,}")

    print(f"\nNumber of columns before cleaning: {columns_before:,}")
    print(f"Number of columns after cleaning: {columns_after:,}")
    print(f"Number of columns removed: {len(columns_removed):,}")
    print("Removed column names:")
    for column in columns_removed:
        print(" -", column)

    print(f"\nError-margin columns retained: {len(ERROR_COLUMNS)}")
    print(f"Missing values left as NaN in error columns: {missing_error_values:,}")
    print("  (to be imputed in Stage 2 AFTER the train/test split)")
    print(f"Missing values outside error columns: "
          f"{int(saved_data[non_error_columns].isna().sum().sum()):,}")

    print("\nClass distribution BEFORE dropping rows with missing core values:")
    print(dist_before_drop.to_string())
    print("\nClass distribution AFTER dropping rows with missing core values:")
    print(dist_after_drop.to_string())

    print("\n========== After Cleaning ==========")
    print(f"Final dataset size: {rows_after:,} records × {columns_after:,} columns")
    print("Retained ID columns:", ", ".join(ID_COLUMNS))
    print("Retained target column:", TARGET_COLUMN)
    print("Final file saved to:", output_path.name)
    print("\nThe file was reopened and all validation checks passed.")
    return output_path


if __name__ == "__main__":
    main()