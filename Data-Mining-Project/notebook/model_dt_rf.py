"""
Stage 3: Decision Tree & Random Forest (Kepler KOI classification)

Inputs (produced by the corrected Stage 2):
    kepler_train_raw.csv      (unscaled features + 'target' column, 0/1/2)
    kepler_test_raw.csv
    kepler_train_groups.csv   (kepid for each training row, same order)

Rules followed:
    - Tuning uses StratifiedGroupKFold on TRAIN only (grouped by kepid).
    - The test set is evaluated ONCE per final model.
    - Two settings are compared: with_flags / no_flags.
"""
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
)

warnings.filterwarnings("ignore")
SEED = 42

# ---------------------------------------------------------
# Paths: the script looks for the Stage 2 files in ../data, ./data, next to
# the script, or in the current folder. Results go to ../results
# ---------------------------------------------------------
try:
    HERE = Path(__file__).resolve().parent
except NameError:            # e.g. interactive window
    HERE = Path.cwd()

DATA_DIR = next(
    (d for d in [HERE.parent / "data", HERE / "data", HERE, Path.cwd(), Path.cwd() / "data"]
     if (d / "kepler_train_raw.csv").exists()),
    None,
)
if DATA_DIR is None:
    raise FileNotFoundError(
        "kepler_train_raw.csv not found. Run Stage 2 first or copy the Stage 2 "
        "files into the 'data' folder."
    )
OUT_DIR = HERE.parent / "results" if (HERE.parent / "data").exists() else HERE / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
print("Reading data from:", DATA_DIR)
print("Saving results to:", OUT_DIR)

# ---------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------
train_df = pd.read_csv(DATA_DIR / "kepler_train_raw.csv")
test_df = pd.read_csv(DATA_DIR / "kepler_test_raw.csv")
groups_train = pd.read_csv(DATA_DIR / "kepler_train_groups.csv")["kepid"]

X_train_full = train_df.drop(columns=["target"])
y_train = train_df["target"]
X_test_full = test_df.drop(columns=["target"])
y_test = test_df["target"]

# Sanity checks
assert set(y_train.unique()) <= {0, 1, 2}, "Target must be numeric 0/1/2"
assert len(groups_train) == len(X_train_full), "Groups/train length mismatch"
assert list(X_train_full.columns) == list(X_test_full.columns), "Column mismatch"

# LabelEncoder alphabetical order
target_names = ["CANDIDATE", "CONFIRMED", "FALSE POSITIVE"]

print("Train:", X_train_full.shape, "| Test:", X_test_full.shape)
print("Train class %:\n", (y_train.value_counts(normalize=True).sort_index() * 100).round(2))
print("Test class %:\n", (y_test.value_counts(normalize=True).sort_index() * 100).round(2))

# ---------------------------------------------------------
# 2. Settings (with / without fpflag columns)
# ---------------------------------------------------------
FLAGS = ["koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec"]
SETTINGS = {
    "with_flags": list(X_train_full.columns),
    "no_flags": [c for c in X_train_full.columns if c not in FLAGS],
}

# ---------------------------------------------------------
# 3. Search grids and CV
# ---------------------------------------------------------
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

dt_grid = {
    "criterion": ["gini", "entropy"],
    "max_depth": [3, 5, 7, 10, 15, None],   # None = maximum depth
    "min_samples_leaf": [1, 5, 10, 20],
    "class_weight": [None, "balanced"],
}

rf_grid = {
    "criterion": ["gini", "entropy"],
    "max_features": ["sqrt", 0.5],
    "min_samples_leaf": [1, 5],
    "class_weight": [None, "balanced"],
}


def tune(estimator, grid, X, y, groups):
    """Grid search on TRAIN only with group-aware stratified CV."""
    gs = GridSearchCV(
        estimator, grid, cv=cv, scoring="f1_macro", n_jobs=-1, refit=True
    )
    gs.fit(X, y, groups=groups)
    return gs


def criterion_summary(gs, label):
    """Best CV score (mean +- std) for each criterion, to judge gini vs entropy."""
    res = pd.DataFrame(gs.cv_results_)
    best = res.loc[res.groupby("param_criterion")["mean_test_score"].idxmax()]
    print(f"\n[{label}] Best CV Macro-F1 per criterion:")
    for _, r in best.iterrows():
        print(f"  {r['param_criterion']:<8} {r['mean_test_score']:.4f} +- {r['std_test_score']:.4f}")
    diff = abs(best["mean_test_score"].max() - best["mean_test_score"].min())
    max_std = best["std_test_score"].max()
    verdict = "NOT significant (within noise)" if diff <= max_std else "possibly meaningful"
    print(f"  Difference = {diff:.4f} -> {verdict}")


def cv_mean_std(gs):
    i = gs.best_index_
    return gs.cv_results_["mean_test_score"][i], gs.cv_results_["std_test_score"][i]


# ---------------------------------------------------------
# 4. Run both settings
# ---------------------------------------------------------
summary_rows = []
final_models = {}
fig_cm, axes_cm = plt.subplots(len(SETTINGS), 2, figsize=(13, 5.5 * len(SETTINGS)))

for row_idx, (setting, cols) in enumerate(SETTINGS.items()):
    print("\n" + "=" * 70)
    print(f"SETTING: {setting}  ({len(cols)} features)")
    print("=" * 70)

    X_tr, X_te = X_train_full[cols], X_test_full[cols]

    # --- Baseline (majority class) ---
    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_train)
    y_dummy = dummy.predict(X_te)
    summary_rows.append({
        "Setting": setting, "Model": "Baseline (majority)", "Best params": "-",
        "CV F1 (mean +- std)": "-",
        "Test Acc": round(accuracy_score(y_test, y_dummy), 4),
        "Test Macro-F1": round(f1_score(y_test, y_dummy, average="macro"), 4),
    })

    # --- Decision Tree ---
    gs_dt = tune(DecisionTreeClassifier(random_state=SEED), dt_grid, X_tr, y_train, groups_train)
    criterion_summary(gs_dt, f"{setting} | DT")
    # --- Random Forest ---
    gs_rf = tune(
        RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1),
        rf_grid, X_tr, y_train, groups_train
    )
    criterion_summary(gs_rf, f"{setting} | RF")

    for col_idx, (name, gs) in enumerate([("Decision Tree", gs_dt), ("Random Forest", gs_rf)]):
        model = gs.best_estimator_            # already refit on full TRAIN
        mean, std = cv_mean_std(gs)

        # --- Test set used ONCE for the final model ---
        y_pred = model.predict(X_te)
        acc = accuracy_score(y_test, y_pred)
        mf1 = f1_score(y_test, y_pred, average="macro")

        print(f"\n--- {setting} | {name} ---")
        print("Best params:", gs.best_params_)
        print(f"CV Macro-F1: {mean:.4f} +- {std:.4f}")
        print(classification_report(y_test, y_pred, target_names=target_names, digits=3))

        summary_rows.append({
            "Setting": setting, "Model": name, "Best params": str(gs.best_params_),
            "CV F1 (mean +- std)": f"{mean:.4f} +- {std:.4f}",
            "Test Acc": round(acc, 4), "Test Macro-F1": round(mf1, 4),
        })

        ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred, display_labels=target_names, normalize="true",
            cmap="Blues" if name == "Decision Tree" else "Greens",
            values_format=".2f", ax=axes_cm[row_idx, col_idx], colorbar=False
        )
        axes_cm[row_idx, col_idx].set_title(f"{name} | {setting} (row-normalized)")
        final_models[(setting, name)] = (model, cols)

    # --- Feature importance for the RF: MDI vs permutation (on test) ---
    rf_best, _ = final_models[(setting, "Random Forest")]
    mdi = pd.Series(rf_best.feature_importances_, index=cols).sort_values(ascending=False).head(15)
    pi = permutation_importance(
        rf_best, X_te, y_test, n_repeats=10, scoring="f1_macro",
        random_state=SEED, n_jobs=-1
    )
    perm = pd.Series(pi.importances_mean, index=cols).sort_values(ascending=False).head(15)

    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    sns.barplot(x=mdi.values, y=mdi.index, ax=ax[0])
    ax[0].set_title(f"RF Impurity importance (MDI) | {setting}")
    sns.barplot(x=perm.values, y=perm.index, ax=ax[1])
    ax[1].set_title(f"RF Permutation importance (test) | {setting}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"feature_importance_{setting}.png", dpi=150)
    plt.show()

fig_cm.tight_layout()
fig_cm.savefig(OUT_DIR / "confusion_matrices.png", dpi=150)
plt.show()

# ---------------------------------------------------------
# 5. Final summary table
# ---------------------------------------------------------
summary = pd.DataFrame(summary_rows)
pd.set_option("display.max_colwidth", 80, "display.width", 200)
print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)
print(summary.to_string(index=False))
summary.to_csv(OUT_DIR / "stage3_summary.csv", index=False)

# ---------------------------------------------------------
# 6. Save final models
# ---------------------------------------------------------
joblib.dump(
    {f"{s}__{m}": {"model": mdl, "features": cols}
     for (s, m), (mdl, cols) in final_models.items()},
    OUT_DIR / "stage3_final_models.joblib",
)
print(f"\nSaved in {OUT_DIR}: stage3_summary.csv, stage3_final_models.joblib, "
      "confusion_matrices.png, feature_importance_*.png")