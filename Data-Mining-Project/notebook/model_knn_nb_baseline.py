import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy.spatial.distance import cdist

from sklearn.compose import make_column_transformer
from sklearn.decomposition import PCA
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import (
    GridSearchCV, StratifiedGroupKFold, cross_val_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler

SEED = 42
N_JOBS = -1

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()

DATA_DIR = next(
    (d for d in [HERE.parent / "data", HERE / "data", HERE]
     if (d / "kepler_train_raw.csv").exists()),
    None,
)
if DATA_DIR is None:
    raise FileNotFoundError("kepler_train_raw.csv not found. Run Stage 2 first.")
OUT_DIR = DATA_DIR.parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
print("scikit-learn", sklearn.__version__)

train_df = pd.read_csv(DATA_DIR / "kepler_train_raw.csv")
test_df = pd.read_csv(DATA_DIR / "kepler_test_raw.csv")
groups_train = pd.read_csv(DATA_DIR / "kepler_train_groups.csv")["kepid"]
groups_test = pd.read_csv(DATA_DIR / "kepler_test_groups.csv")["kepid"]

X_train, y_train = train_df.drop(columns="target"), train_df["target"]
X_test, y_test = test_df.drop(columns="target"), test_df["target"]
CLASSES = ["CANDIDATE", "CONFIRMED", "FALSE POSITIVE"]

FLAGS = ["koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec"]
SETTINGS = {
    "with_flags": list(X_train.columns),
    "no_flags": [c for c in X_train.columns if c not in FLAGS],
}

FORBIDDEN = {"koi_disposition", "koi_pdisposition", "koi_score",
             "rowid", "kepid", "kepoi_name", "kepler_name"}
assert not FORBIDDEN & set(X_train.columns), "Leaking/ID column among the features!"
assert list(X_train.columns) == list(X_test.columns)
assert len(groups_train) == len(X_train) and len(groups_test) == len(X_test)
assert set(groups_train).isdisjoint(groups_test), "Same star in train and test!"
assert X_train.notna().all().all() and X_test.notna().all().all()

team_scaled = pd.read_csv(DATA_DIR / "kepler_test_scaled.csv").drop(columns="target")
assert np.allclose(StandardScaler().fit(X_train).transform(X_test), team_scaled)
print("Train:", X_train.shape, "| Test:", X_test.shape, "| all checks passed")

any_flag = (X_train[FLAGS] > 0).any(axis=1).map({True: "flag raised", False: "no flag"})
print("\nVetting flags vs. class (TRAIN):")
print(pd.crosstab(any_flag, y_train.map(dict(enumerate(CLASSES)))).to_string())

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)


def finish(fig, name):
    fig.savefig(OUT_DIR / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.show()


METRIC_COLORS = {
    "Manhattan (p=1)": "#257de0", "Minkowski (p=1.5)": "#f47230",
    "Euclidean (p=2)": "#00b894", "Minkowski (p=3)": "#f2a600",
    "Mahalanobis": "#ee7fac",
}
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "axes.edgecolor": "#999999", "text.color": "#191919", "axes.labelcolor": "#666666",
})

def whitener():
    return PCA(n_components=0.999999, whiten=True, svd_solver="full")


Z = StandardScaler().fit_transform(X_train)
pca = whitener().fit(Z)
cov = np.cov(Z, rowvar=False)
rank = np.linalg.matrix_rank(cov, hermitian=True)
sample, W = Z[:200], pca.transform(Z[:200])
direct = cdist(sample, sample, "mahalanobis", VI=np.linalg.pinv(cov, hermitian=True))
assert pca.n_components_ == rank and np.allclose(cdist(W, W), direct, atol=1e-6)
print(f"Covariance rank {rank} of {Z.shape[1]} -> singular; whitening matches Mahalanobis")

K_VALUES = [1, 3, 5, 7, 9, 11, 15, 21]
DISTANCES = {
    "Manhattan (p=1)": (1, False), "Minkowski (p=1.5)": (1.5, False),
    "Euclidean (p=2)": (2, False), "Minkowski (p=3)": (3, False),
    "Mahalanobis": (2, True),
}


def knn_pipeline(distance, k=max(K_VALUES), weights="uniform"):
    p, whiten = DISTANCES[distance]
    return Pipeline([
        ("scaler", StandardScaler()),
        ("whiten", whitener() if whiten else "passthrough"),
        ("knn", KNeighborsClassifier(n_neighbors=k, p=p, weights=weights)),
    ])


def vote(neighbor_labels, neighbor_dist, weights):
    w = np.ones_like(neighbor_dist) if weights == "uniform" else 1 / np.maximum(neighbor_dist, 1e-12)
    votes = np.stack([(w * (neighbor_labels == c)).sum(axis=1) for c in range(3)], axis=1)
    return votes.argmax(axis=1)


def tune_knn(X):
    y, rows = y_train.to_numpy(), []
    for fold, (fit_idx, val_idx) in enumerate(cv.split(X, y, groups_train)):
        for distance in DISTANCES:
            pipe = knn_pipeline(distance).fit(X.iloc[fit_idx], y[fit_idx])
            dist, idx = pipe[-1].kneighbors(pipe[:-1].transform(X.iloc[val_idx]))
            labels = y[fit_idx][idx]
            for k in K_VALUES:
                for weights in ["uniform", "distance"]:
                    pred = vote(labels[:, :k], dist[:, :k], weights)
                    rows.append((distance, k, weights, f1_score(y[val_idx], pred, average="macro"),
                                 accuracy_score(y[val_idx], pred)))
    scores = pd.DataFrame(rows, columns=["Distance", "k", "Weights", "CV Macro-F1", "CV Accuracy"])
    table = scores.groupby(["Distance", "k", "Weights"]).agg(["mean", lambda s: s.std(ddof=0)])
    table.columns = [f"{m} {stat}" for m in ["CV Macro-F1", "CV Accuracy"] for stat in ["mean", "std"]]
    return table.reset_index()


tuned, knn_tables = {}, {}
for setting, cols in SETTINGS.items():
    table = tune_knn(X_train[cols])
    table.insert(0, "Setting", setting)
    knn_tables[setting] = table
    best = table.loc[table["CV Macro-F1 mean"].idxmax()]
    params = {"distance": best["Distance"], "n_neighbors": int(best["k"]), "weights": best["Weights"]}
    model = knn_pipeline(best["Distance"], int(best["k"]), best["Weights"])
    start = time.perf_counter()
    model.fit(X_train[cols], y_train)
    tuned[setting, "KNN"] = {"model": model, "params": params, "cv": best,
                             "fit_time": time.perf_counter() - start}

    print(f"\n[{setting}] best configuration of each distance:")
    per_distance = table.loc[table.groupby("Distance")["CV Macro-F1 mean"].idxmax()]
    print(per_distance.sort_values("CV Macro-F1 mean", ascending=False)
          .drop(columns="Setting").round(4).to_string(index=False))
    print("best per weighting:",
          table.groupby("Weights")["CV Macro-F1 mean"].max().round(4).to_dict())

knn_cv = pd.concat(knn_tables.values(), ignore_index=True)
knn_cv.to_csv(OUT_DIR / "stage4_baseline_knn_cv_results.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, (setting, table) in zip(axes, knn_tables.items()):
    chosen_w = tuned[setting, "KNN"]["params"]["weights"]
    for name, color in METRIC_COLORS.items():
        line = table[(table["Distance"] == name) & (table["Weights"] == chosen_w)]
        ax.plot(line["k"], line["CV Macro-F1 mean"], "o-", color=color, lw=2, ms=6, label=name)
    ax.set(title=f"{setting} (weights = {chosen_w})", xlabel="k (number of neighbors)",
           ylabel="CV Macro-F1", xticks=K_VALUES)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.07))
fig.suptitle("KNN: number of neighbors vs. cross-validation performance")
fig.tight_layout()
finish(fig, "stage4_baseline_knn_k_vs_cv.png")

fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
for ax, (setting, table) in zip(axes, knn_tables.items()):
    best = table.loc[table.groupby("Distance")["CV Macro-F1 mean"].idxmax()].set_index("Distance")
    for pos, name in enumerate(reversed(METRIC_COLORS)):
        row = best.loc[name]
        ax.errorbar(row["CV Macro-F1 mean"], pos, xerr=row["CV Macro-F1 std"], fmt="o",
                    ms=9, lw=2, capsize=4, color="#257de0")
        ax.annotate(f"{row['CV Macro-F1 mean']:.3f} (k={row['k']})",
                    (row["CV Macro-F1 mean"], pos), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=9)
    ax.set_yticks(range(len(METRIC_COLORS)), list(reversed(METRIC_COLORS)))
    ax.set_ylim(-0.5, len(METRIC_COLORS) - 0.3)
    ax.set(title=setting, xlabel="Best CV Macro-F1 (mean and std over 5 folds)")
fig.suptitle("KNN: comparison of distance measures")
fig.tight_layout()
finish(fig, "stage4_baseline_knn_distance_comparison.png")

SMOOTHING = np.logspace(-12, 0, 13)
nb_pipeline = Pipeline([("scaler", StandardScaler()), ("nb", GaussianNB())])
nb_grid = {"nb__var_smoothing": SMOOTHING, "nb__priors": [None, [1 / 3] * 3]}

nb_tables = {}
for setting, cols in SETTINGS.items():
    gs = GridSearchCV(nb_pipeline, nb_grid, cv=cv, scoring=["f1_macro", "accuracy"],
                      refit="f1_macro", n_jobs=N_JOBS)
    gs.fit(X_train[cols], y_train, groups=groups_train)
    r = gs.cv_results_
    nb_tables[setting] = pd.DataFrame({
        "Setting": setting,
        "Priors": ["empirical" if p["nb__priors"] is None else "equal" for p in r["params"]],
        "var_smoothing": [p["nb__var_smoothing"] for p in r["params"]],
        "CV Macro-F1 mean": r["mean_test_f1_macro"],
        "CV Macro-F1 std": r["std_test_f1_macro"],
        "CV Accuracy mean": r["mean_test_accuracy"],
        "CV Accuracy std": r["std_test_accuracy"],
    })
    best = nb_tables[setting].loc[gs.best_index_]
    tuned[setting, "Gaussian NB"] = {
        "model": gs.best_estimator_, "cv": best, "fit_time": gs.refit_time_,
        "params": {"var_smoothing": float(best["var_smoothing"]), "priors": best["Priors"]},
    }
    print(f"\n[{setting}] top 5 configurations:")
    print(nb_tables[setting].drop(columns="Setting")
          .sort_values("CV Macro-F1 mean", ascending=False).head(5).to_string(index=False))

pd.concat(nb_tables.values(), ignore_index=True).to_csv(
    OUT_DIR / "stage4_baseline_nb_cv_results.csv", index=False)

print("\nClass priors P(C) estimated from TRAIN:")
print(y_train.value_counts(normalize=True).sort_index().set_axis(CLASSES).round(4).to_string())

fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
for ax, (setting, table) in zip(axes, nb_tables.items()):
    for priors, color in [("empirical", "#257de0"), ("equal", "#f47230")]:
        line = table[table["Priors"] == priors]
        ax.plot(line["var_smoothing"], line["CV Macro-F1 mean"], "o-", color=color,
                lw=2, ms=6, label=f"{priors} priors")
    ax.set(xscale="log", title=setting, xlabel="var_smoothing", ylabel="CV Macro-F1")
    ax.legend(frameon=False)
fig.suptitle("Gaussian Naive Bayes: tuning of var_smoothing and priors")
fig.tight_layout()
finish(fig, "stage4_baseline_nb_tuning.png")

MODELS = ["KNN", "Gaussian NB"]
summary, metrics, reports, predictions, settings_out, final_models = [], [], [], [], {}, {}

for setting, cols in SETTINGS.items():
    for name in MODELS:
        model, params = tuned[setting, name]["model"], tuned[setting, name]["params"]
        cv_scores = tuned[setting, name]["cv"]

        start = time.perf_counter()
        proba = model.predict_proba(X_test[cols])
        predict_time = time.perf_counter() - start
        y_pred = model.classes_[proba.argmax(axis=1)]
        assert (y_pred == model.predict(X_test[cols])).all() and np.allclose(proba.sum(axis=1), 1)

        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro")
        summary.append({
            "Setting": setting, "Model": name, "Best params": str(params),
            "CV F1 (mean +- std)": (f"{cv_scores['CV Macro-F1 mean']:.4f} +- "
                                   f"{cv_scores['CV Macro-F1 std']:.4f}"),
            "Test Acc": round(acc, 4), "Test Macro-F1": round(macro_f1, 4),
        })
        metrics.append({
            "Setting": setting, "Model": name, "Accuracy": acc,
            "Macro Precision": precision_score(y_test, y_pred, average="macro"),
            "Macro Recall": recall_score(y_test, y_pred, average="macro"),
            "Macro F1": macro_f1,
            "Weighted Precision": precision_score(y_test, y_pred, average="weighted"),
            "Weighted Recall": recall_score(y_test, y_pred, average="weighted"),
            "Weighted F1": f1_score(y_test, y_pred, average="weighted"),
            **{c: cv_scores[c] for c in ["CV Macro-F1 mean", "CV Macro-F1 std",
                                         "CV Accuracy mean", "CV Accuracy std"]},
            "Fit time (s)": tuned[setting, name]["fit_time"], "Test prediction time (s)": predict_time,
        })
        report = classification_report(y_test, y_pred, target_names=CLASSES, output_dict=True)
        reports += [{"Setting": setting, "Model": name, "Class": c, **report[c]} for c in CLASSES]
        predictions.append(pd.DataFrame({
            "Setting": setting, "Model": name, "test_row": range(len(y_test)),
            "kepid": groups_test, "y_true": y_test, "y_pred": y_pred,
            "true_label": [CLASSES[c] for c in y_test], "pred_label": [CLASSES[c] for c in y_pred],
            **{f"proba_{c}": proba[:, j] for j, c in enumerate(CLASSES)},
        }))
        settings_out[f"{setting}__{name}"] = {"params": params, "features": cols}
        final_models[f"{setting}__{name}"] = {"model": model, "features": cols}

        print(f"\n--- {setting} | {name} | {params} ---")
        print(classification_report(y_test, y_pred, target_names=CLASSES, digits=3))

summary, metrics = pd.DataFrame(summary), pd.DataFrame(metrics)
reports, predictions = pd.DataFrame(reports), pd.concat(predictions, ignore_index=True)
print(summary.to_string(index=False))

for name, cmap, file in [("KNN", "Blues", "stage4_baseline_knn_confusion_matrix.png"),
                         ("Gaussian NB", "Greens", "stage4_baseline_nb_confusion_matrix.png")]:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3))
    for ax, setting in zip(axes, SETTINGS):
        d = predictions[(predictions["Setting"] == setting) & (predictions["Model"] == name)]
        ConfusionMatrixDisplay.from_predictions(
            d["y_true"], d["y_pred"], display_labels=CLASSES, normalize="true",
            cmap=cmap, values_format=".2f", ax=ax, colorbar=False, im_kw={"vmin": 0, "vmax": 1})
        ax.grid(False)
        ax.set_title(f"{name} | {setting} (row-normalized)")
    fig.tight_layout()
    finish(fig, file)

fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=True)
for row, name in zip(axes, MODELS):
    for ax, setting in zip(row, SETTINGS):
        d = reports[(reports["Setting"] == setting) & (reports["Model"] == name)]
        for j, (m, color) in enumerate([("precision", "#257de0"), ("recall", "#f47230"),
                                        ("f1-score", "#00b894")]):
            bars = ax.bar(np.arange(3) + (j - 1) * 0.27, d[m], 0.25, color=color, label=m)
            ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=2)
        ax.set_xticks(range(3), CLASSES)
        ax.grid(axis="x", visible=False)
        ax.set(title=f"{name} | {setting}", ylim=(0, 1.08), ylabel="Test score")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.suptitle("Class-level performance on the test set")
fig.tight_layout()
finish(fig, "stage4_baseline_class_performance.png")

rows = []
for c, label in enumerate(CLASSES):
    corr = X_train.loc[y_train == c, SETTINGS["no_flags"]].corr().abs()
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().dropna()
    rows.append({"Class": label, "pairs": len(pairs), "|r| > 0.5": int((pairs > 0.5).sum()),
                 "|r| > 0.9": int((pairs > 0.9).sum())})
print("Correlated attribute pairs within each class (TRAIN):")
print(pd.DataFrame(rows).to_string(index=False))
print("\nMost skewed attributes (a Gaussian has skewness 0):")
print(X_train.skew().abs().sort_values(ascending=False).head(5).round(1).to_string())

proba_cols = [f"proba_{c}" for c in CLASSES]
conf = predictions.assign(confidence=predictions[proba_cols].max(axis=1),
                          correct=predictions["y_true"] == predictions["y_pred"])
print("\nMean confidence vs. actual accuracy on the test set:")
print(conf.groupby(["Setting", "Model"], sort=False)[["confidence", "correct"]].mean()
      .round(3).to_string())

corr = X_train.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
redundant = [c for c in upper.columns if (upper[c] > 0.9).any()]
print("Dropped as redundant:", redundant)


def with_power_transform(model, cols):
    continuous = [c for c in cols if c not in FLAGS]
    flags = [c for c in cols if c in FLAGS]
    scaler = make_column_transformer(
        (PowerTransformer(method="yeo-johnson"), continuous), (StandardScaler(), flags))
    return sklearn.clone(model).set_params(scaler=scaler)


rows = []
for setting, cols in SETTINGS.items():
    reduced = [c for c in cols if c not in redundant]
    for name in MODELS:
        model = tuned[setting, name]["model"]
        variants = {
            "baseline (StandardScaler)": (model, cols),
            "without redundant attributes": (model, reduced),
            "power transform": (with_power_transform(model, cols), cols),
        }
        for variant, (estimator, use) in variants.items():
            s = cross_val_score(sklearn.clone(estimator), X_train[use], y_train,
                                groups=groups_train, cv=cv, scoring="f1_macro", n_jobs=N_JOBS)
            rows.append({"Setting": setting, "Model": name, "Variant": variant,
                         "CV Macro-F1 mean": s.mean(), "CV Macro-F1 std": s.std()})
supplementary = pd.DataFrame(rows)
print(supplementary.round(4).to_string(index=False))

summary.to_csv(OUT_DIR / "stage4_baseline_summary.csv", index=False)
metrics.to_csv(OUT_DIR / "stage4_baseline_metrics.csv", index=False)
reports.to_csv(OUT_DIR / "stage4_baseline_classification_reports.csv", index=False)
predictions.to_csv(OUT_DIR / "stage4_baseline_test_predictions.csv", index=False)
supplementary.to_csv(OUT_DIR / "stage4_baseline_supplementary_cv.csv", index=False)
with open(OUT_DIR / "stage4_baseline_model_settings.json", "w", encoding="utf-8") as f:
    json.dump({"seed": SEED, "sklearn": sklearn.__version__, "classes": CLASSES,
               "models": settings_out}, f, indent=2)
joblib.dump(final_models, OUT_DIR / "stage4_baseline_final_models.joblib", compress=3)
print("Saved in results/:", *sorted(p.name for p in OUT_DIR.glob("stage4_baseline_*")), sep="\n  ")
