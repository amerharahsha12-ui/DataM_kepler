# %% [markdown]
# # Stage 2: EDA & Preprocessing (Kepler KOI)
#
# Changes vs. the previous version:
# 1. Train/test split is grouped by `kepid` (StratifiedGroupKFold) so planets of the
#    same star never appear in both sets.
# 2. Median imputation of the error columns is done here, fit on TRAIN only.
# 3. Two versions are saved: RAW (imputed, unscaled -> trees) and SCALED (-> KNN/SVM/LR).
# 4. `kepid` groups, imputer, scaler and label encoder are saved.
# 5. Target column in the saved files is named `target` (0/1/2).
# 6. EDA fixes: heatmap without IDs, per-class boxplots, top correlated pairs.

# %%
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

SEED = 42
print("Libraries imported successfully!")


# %%
def find_cleaned_file(name="kepler_cleaned_final.csv"):
    for folder in [Path.cwd(), Path("/content"), Path("/kaggle/working"), Path("/mnt/data")]:
        candidate = folder / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{name} not found. Run Stage 1 first.")


df = pd.read_csv(find_cleaned_file())
print("Dataset Shape:", df.shape)
df.head()

# %% [markdown]
# ## 1. Dataset overview

# %%
df.info()

# Missing values: only the error-margin columns are expected to have NaN
# (they are imputed AFTER the split, see section 3)
missing = df.isnull().sum()
print("\nColumns with missing values:")
print(missing[missing > 0].to_string())
print("Total missing:", int(missing.sum()))

# Duplicates ignoring the unique ID columns
dup_cols = [c for c in df.columns if c not in ("rowid", "kepoi_name")]
print("\nDuplicate rows (ignoring rowid/kepoi_name):", int(df.duplicated(subset=dup_cols).sum()))

# %%
df.describe().T

# %% [markdown]
# ## 2. EDA

# %%
# Class distribution
print(df["koi_disposition"].value_counts())
print((df["koi_disposition"].value_counts(normalize=True) * 100).round(2))

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="koi_disposition")
plt.title("Distribution of Planet Dispositions")
plt.xlabel("Disposition")
plt.ylabel("Count")
plt.show()

# %%
# Distributions of selected numerical features
features = ["koi_period", "koi_prad", "koi_teq", "koi_steff"]

plt.figure(figsize=(14, 10))
for i, col in enumerate(features, 1):
    plt.subplot(2, 2, i)
    sns.histplot(df[col], kde=True, bins=30)
    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# %%
# Boxplots PER CLASS (shows which features separate the classes)
plt.figure(figsize=(14, 10))
for i, col in enumerate(features, 1):
    ax = plt.subplot(2, 2, i)
    sns.boxplot(data=df, x="koi_disposition", y=col, ax=ax)
    if col in ("koi_period", "koi_prad"):
        ax.set_yscale("log")  # long right tails
    ax.set_title(f"{col} by disposition")
    ax.set_xlabel("")
plt.tight_layout()
plt.show()

# %%
# Correlation heatmap (IDs removed) + top correlated pairs
corr = df.drop(columns=["rowid", "kepid"]).select_dtypes(include=np.number).corr()

plt.figure(figsize=(14, 10))
sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1, annot=False)
plt.title("Correlation Heatmap")
plt.show()

upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
top_pairs = upper.stack().abs().sort_values(ascending=False).head(10)
print("Top 10 absolute correlations:")
print(top_pairs.to_string())

# %%
# Outlier counts (IQR). Outliers are NOT removed: they are real physical values
# and tree-based models are robust to them.
for col in features:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower, upper_b = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    n_out = int(((df[col] < lower) | (df[col] > upper_b)).sum())
    print(f"{col}: {n_out} outliers")

# %% [markdown]
# ## 3. Preprocessing

# %%
# Features and target
ID_COLS = ["kepoi_name", "rowid", "kepid"]
TARGET = "koi_disposition"

X = df.drop(columns=ID_COLS + [TARGET])
groups = df["kepid"]

le = LabelEncoder()
y = le.fit_transform(df[TARGET])

print("Features:", X.shape)
print("Class mapping:", dict(zip(le.classes_, le.transform(le.classes_))))
print("Stars (groups):", groups.nunique(), "| rows:", len(df))

# %%
# Group-aware stratified split (~80/20). All planets of one star stay together.
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
train_idx, test_idx = next(sgkf.split(X, y, groups=groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
g_train, g_test = groups.iloc[train_idx], groups.iloc[test_idx]

# Integrity checks
assert set(g_train).isdisjoint(set(g_test)), "Star overlap between train and test!"
print("Train:", X_train.shape, "| Test:", X_test.shape,
      f"| test share = {len(X_test) / len(X):.1%}")

balance = pd.DataFrame({
    "class": le.classes_,
    "train_%": (pd.Series(y_train).value_counts(normalize=True).sort_index().values * 100).round(2),
    "test_%": (pd.Series(y_test).value_counts(normalize=True).sort_index().values * 100).round(2),
})
print(balance.to_string(index=False))

# %%
# Imputation (median) fit on TRAIN only, then applied to both
imputer = SimpleImputer(strategy="median")
X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=X.columns, index=X_train.index)
X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=X.columns, index=X_test.index)

assert X_train_imp.isna().sum().sum() == 0 and X_test_imp.isna().sum().sum() == 0
print("Missing values after imputation: 0")

# Scaling fit on TRAIN only
scaler = StandardScaler()
X_train_sc = pd.DataFrame(scaler.fit_transform(X_train_imp), columns=X.columns, index=X_train.index)
X_test_sc = pd.DataFrame(scaler.transform(X_test_imp), columns=X.columns, index=X_test.index)

# %%
# Save: RAW (trees) + SCALED (KNN / SVM / LogReg) + groups + fitted objects
datasets = {
    "train_raw": (X_train_imp, y_train),
    "test_raw": (X_test_imp, y_test),
    "train_scaled": (X_train_sc, y_train),
    "test_scaled": (X_test_sc, y_test),
}
for name, (Xd, yd) in datasets.items():
    Xd.assign(target=yd).to_csv(f"kepler_{name}.csv", index=False)

pd.DataFrame({"kepid": g_train.values}).to_csv("kepler_train_groups.csv", index=False)
pd.DataFrame({"kepid": g_test.values}).to_csv("kepler_test_groups.csv", index=False)

joblib.dump(
    {"imputer": imputer, "scaler": scaler, "label_encoder": le},
    "preprocessing_objects.joblib",
)

# Verify files
for f in ["kepler_train_raw.csv", "kepler_test_raw.csv",
          "kepler_train_scaled.csv", "kepler_test_scaled.csv",
          "kepler_train_groups.csv", "kepler_test_groups.csv",
          "preprocessing_objects.joblib"]:
    print(f"{f:<30} exists={Path(f).exists()}  size={Path(f).stat().st_size:,} bytes")

# Colab: download the files (ignored when running locally)
try:
    from google.colab import files
    for f in ["kepler_train_raw.csv", "kepler_test_raw.csv",
              "kepler_train_scaled.csv", "kepler_test_scaled.csv",
              "kepler_train_groups.csv", "kepler_test_groups.csv",
              "preprocessing_objects.joblib"]:
        files.download(f)
except ImportError:
    pass