
from pathlib import Path
import pandas as pd


FILE_NAME = "cumulative.csv"


def find_input_file():
    search_roots = [
        Path.cwd(),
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
                for path in root.rglob("*"):
                    if path.is_file() and path.suffix.lower() == ".csv":
                        resolved_path = path.resolve()
                        if resolved_path not in seen_paths:
                            seen_paths.add(resolved_path)
                            csv_files.append(path)
            except (PermissionError, OSError):
                continue

    for path in csv_files:
        if path.name.lower() == FILE_NAME.lower():
            return path

    required_columns = set(FINAL_COLUMNS)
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
        "The Kepler dataset could not be found. Attach or upload the original "
        "CSV dataset, then run the code again. The file can have any name, but "
        "it must contain the required Kepler columns.\n\n"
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


def find_invalid_rows(data):
    invalid = pd.Series(False, index=data.index)

    positive_columns = [
        "koi_period", "koi_duration", "koi_prad", "koi_teq",
        "koi_steff", "koi_srad",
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

    return invalid.fillna(False)


def main():
    input_path = find_input_file()
    if Path("/kaggle/working").exists():
        output_path = Path("/kaggle/working/kepler_cleaned_final.csv")
    elif Path("/mnt/data").exists():
        output_path = Path("/mnt/data/kepler_cleaned_final.csv")
    else:
        output_path = Path.cwd() / "kepler_cleaned_final.csv"

    print("Data file found:", input_path)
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

    duplicates_removed = int(data.duplicated().sum())
    data = data.drop_duplicates().copy()

    columns_removed = [col for col in original_columns if col not in FINAL_COLUMNS]
    data = data[FINAL_COLUMNS].copy()

    invalid_mask = find_invalid_rows(data)
    invalid_rows_removed = int(invalid_mask.sum())
    data = data.loc[~invalid_mask].copy()

    rows_before_missing = len(data)
    data = data.dropna(subset=CORE_REQUIRED_COLUMNS).copy()
    missing_core_rows_removed = rows_before_missing - len(data)

    missing_error_values_before = int(data[ERROR_COLUMNS].isna().sum().sum())
    medians_used = {}

    for column in ERROR_COLUMNS:
        median_value = data[column].median()
        if pd.isna(median_value):
            raise ValueError(
                f"Cannot calculate the median for column {column} because it is entirely empty."
            )
        medians_used[column] = median_value
        data[column] = data[column].fillna(median_value)

    data = data[FINAL_COLUMNS].reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False, encoding="utf-8")

    saved_data = pd.read_csv(output_path, low_memory=False)

    assert saved_data.shape == data.shape, "The saved file dimensions do not match!"
    assert saved_data.isna().sum().sum() == 0, "Missing values still exist!"
    assert not saved_data.duplicated().any(), "Duplicate records still exist!"
    assert all(col in saved_data.columns for col in ID_COLUMNS), "An ID column is missing!"
    assert TARGET_COLUMN in saved_data.columns, "The target column is missing!"
    assert saved_data["rowid"].is_unique, "Duplicate rowid values exist!"
    assert len(ERROR_COLUMNS) == 20, "The number of error-margin columns is incorrect!"
    assert all(col in saved_data.columns for col in ERROR_COLUMNS)

    rows_after = len(saved_data)
    columns_after = len(saved_data.columns)
    total_rows_removed = rows_before - rows_after

    print("\n========== Cleaning Report ==========")
    print(f"Duplicate records removed: {duplicates_removed:,}")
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
    print(f"Missing values imputed with the median: {missing_error_values_before:,}")
    print(f"Missing values after cleaning: {int(saved_data.isna().sum().sum()):,}")

    print("\nTarget class distribution:")
    print(saved_data[TARGET_COLUMN].value_counts().to_string())

    print("\n========== After Cleaning ==========")
    print(f"Final dataset size: {rows_after:,} records × {columns_after:,} columns")
    print("Retained ID columns:", ", ".join(ID_COLUMNS))
    print("Retained target column:", TARGET_COLUMN)
    print("Final file saved to:", output_path.resolve())
    print("\nThe file was reopened and all validation checks passed.")


if __name__ == "__main__":
    main()