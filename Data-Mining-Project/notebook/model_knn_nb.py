import json
import time
from itertools import product
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import make_column_transformer
from sklearn.decomposition import PCA
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer, QuantileTransformer, StandardScaler

SEED = 42
try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()
DATA_DIR, OUT_DIR = HERE.parent / "data", HERE.parent / "results"

train_df = pd.read_csv(DATA_DIR / "kepler_train_raw.csv")
test_df = pd.read_csv(DATA_DIR / "kepler_test_raw.csv")
groups_train = pd.read_csv(DATA_DIR / "kepler_train_groups.csv")["kepid"]
groups_test = pd.read_csv(DATA_DIR / "kepler_test_groups.csv")["kepid"]
X_train, y_train = train_df.drop(columns="target"), train_df["target"]
X_test, y_test = test_df.drop(columns="target"), test_df["target"]
assert set(groups_train).isdisjoint(groups_test), "Same star in train and test!"

CLASSES = ["CANDIDATE", "CONFIRMED", "FALSE POSITIVE"]
FLAGS = [c for c in X_train if c.startswith("koi_fpflag_")]
SETTINGS = {"with_flags": list(X_train.columns),
            "no_flags": [c for c in X_train if c not in FLAGS]}

def preprocess(cols, kind, drop_err2=False):
    continuous = [c for c in cols if c not in FLAGS and not (drop_err2 and c.endswith("_err2"))]
    transform = (PowerTransformer() if kind == "yeo-johnson" else
                 QuantileTransformer(output_distribution="normal", random_state=SEED))
    return make_column_transformer((transform, continuous),
                                   (StandardScaler(), [c for c in cols if c in FLAGS]))


def candidates(name, cols):
    kinds = ["yeo-johnson", "quantile"]
    if name == "KNN":
        transforms = [({"transform": k}, preprocess(cols, k)) for k in kinds]
        classifiers = []
        for distance, k, weights in product(["Manhattan", "Euclidean", "Mahalanobis"],
                                            [5, 9, 11, 15, 21, 31], ["uniform", "distance"]):
            knn = KNeighborsClassifier(n_neighbors=k, weights=weights,
                                       p=1 if distance == "Manhattan" else 2)
            if distance == "Mahalanobis":
                knn = make_pipeline(PCA(n_components=0.999999, whiten=True, svd_solver="full"), knn)
            classifiers.append(({"distance": distance, "n_neighbors": k, "weights": weights}, knn))
        return transforms, classifiers
    transforms = [({"transform": k, "drop_err2": d}, preprocess(cols, k, d))
                  for k, d in product(kinds, [False, True])]
    classifiers = [({"var_smoothing": float(v), "priors": prior_name},
                    GaussianNB(var_smoothing=v, priors=priors))
                   for v in np.logspace(-9, 0, 10)
                   for prior_name, priors in [("empirical", None), ("equal", [1 / 3] * 3)]]
    return transforms, classifiers


def score_fold(transform, classifiers, X, y, fit, val):
    transform = clone(transform).fit(X.iloc[fit])
    X_fit, X_val = transform.transform(X.iloc[fit]), transform.transform(X.iloc[val])
    return [f1_score(y.iloc[val], clone(c).fit(X_fit, y.iloc[fit]).predict(X_val), average="macro")
            for _, c in classifiers]


def search(name, cols, rows):
    X, y = X_train[cols].iloc[rows], y_train.iloc[rows]
    inner = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    folds = list(inner.split(X, y, groups_train.iloc[rows]))
    transforms, classifiers = candidates(name, cols)
    scores = Parallel(n_jobs=-1)(delayed(score_fold)(t, classifiers, X, y, fit, val)
                                 for _, t in transforms for fit, val in folds)
    scores = np.array(scores).reshape(len(transforms), len(folds), len(classifiers))
    mean, std = scores.mean(axis=1), scores.std(axis=1)
    t, c = np.unravel_index(mean.argmax(), mean.shape)
    table = pd.DataFrame([{**td, **cd, "CV Macro-F1 mean": mean[a, b], "CV Macro-F1 std": std[a, b]}
                          for a, (td, _) in enumerate(transforms)
                          for b, (cd, _) in enumerate(classifiers)])
    start = time.perf_counter()
    model = make_pipeline(clone(transforms[t][1]), clone(classifiers[c][1])).fit(X, y)
    return {"model": model, "params": {**transforms[t][0], **classifiers[c][0]},
            "mean": mean[t, c], "std": std[t, c], "table": table,
            "fit_time": time.perf_counter() - start}

outer = StratifiedGroupKFold(5, shuffle=True, random_state=SEED + 1)
all_rows = np.arange(len(X_train))
shuffled = pd.Series(np.random.default_rng(SEED).permutation(y_train))
metrics, reports, predictions, tables, models, model_settings = [], [], [], [], {}, {}

for setting, cols in SETTINGS.items():
    for name in ["KNN", "Gaussian NB"]:
        nested = []
        for fit_idx, val_idx in outer.split(X_train, y_train, groups_train):
            inner_model = search(name, cols, fit_idx)["model"]
            nested.append(f1_score(y_train.iloc[val_idx],
                                   inner_model.predict(X_train[cols].iloc[val_idx]),
                                   average="macro"))

        best = search(name, cols, all_rows)
        model, params = best["model"], best["params"]
        chance = cross_val_score(model, X_train[cols], shuffled, groups=groups_train,
                                 cv=outer, scoring="f1_macro", n_jobs=-1).mean()

        start = time.perf_counter()
        proba = model.predict_proba(X_test[cols])
        predict_time = time.perf_counter() - start
        pred = proba.argmax(axis=1)

        metrics.append({
            "Setting": setting, "Model": name, "Accuracy": accuracy_score(y_test, pred),
            "Macro Precision": precision_score(y_test, pred, average="macro"),
            "Macro Recall": recall_score(y_test, pred, average="macro"),
            "Macro F1": f1_score(y_test, pred, average="macro"),
            "Weighted Precision": precision_score(y_test, pred, average="weighted"),
            "Weighted Recall": recall_score(y_test, pred, average="weighted"),
            "Weighted F1": f1_score(y_test, pred, average="weighted"),
            "CV Macro-F1 mean": best["mean"], "CV Macro-F1 std": best["std"],
            "Nested CV Macro-F1 mean": np.mean(nested), "Nested CV Macro-F1 std": np.std(nested),
            "Train Macro-F1": f1_score(y_train, model.predict(X_train[cols]), average="macro"),
            "Shuffled-label CV Macro-F1": chance, "Mean confidence": proba.max(axis=1).mean(),
            "Fit time (s)": best["fit_time"], "Test prediction time (s)": predict_time,
        })
        report = classification_report(y_test, pred, target_names=CLASSES, output_dict=True)
        reports += [{"Setting": setting, "Model": name, "Class": c, **report[c]} for c in CLASSES]
        predictions.append(pd.DataFrame({
            "Setting": setting, "Model": name, "test_row": range(len(y_test)),
            "kepid": groups_test, "y_true": y_test, "y_pred": pred,
            "true_label": [CLASSES[c] for c in y_test], "pred_label": [CLASSES[c] for c in pred],
            **{f"proba_{c}": proba[:, j] for j, c in enumerate(CLASSES)}}))
        best["table"].insert(0, "Model", name)
        best["table"].insert(0, "Setting", setting)
        tables.append(best["table"])
        models[f"{setting}__{name}"] = {"model": model, "features": cols}
        model_settings[f"{setting}__{name}"] = {"params": params, "features": cols}
        print(f"\n--- {setting} | {name} | {params} ---")
        print(classification_report(y_test, pred, target_names=CLASSES, digits=3), flush=True)

metrics, reports = pd.DataFrame(metrics), pd.DataFrame(reports)
predictions, tables = pd.concat(predictions, ignore_index=True), pd.concat(tables, ignore_index=True)

print("Overfitting and leakage checks:")
print(metrics[["Setting", "Model", "Train Macro-F1", "CV Macro-F1 mean", "Nested CV Macro-F1 mean",
               "Macro F1", "Shuffled-label CV Macro-F1"]].round(3).to_string(index=False))
assert (metrics["Shuffled-label CV Macro-F1"] < 0.36).all()

baseline = pd.read_csv(OUT_DIR / "stage4_baseline_metrics.csv")
print("\nBaseline vs. adopted (test set):")
print(baseline[["Setting", "Model", "Accuracy", "Macro F1"]].merge(
    metrics[["Setting", "Model", "Accuracy", "Macro F1"]], on=["Setting", "Model"],
    suffixes=(" baseline", " adopted")).round(3).to_string(index=False))

COLORS = ["#257de0", "#f47230", "#00b894"]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, setting in zip(axes, SETTINGS):
    chosen = model_settings[f"{setting}__KNN"]["params"]
    table = tables[(tables["Setting"] == setting) & (tables["Model"] == "KNN")
                   & (tables["transform"] == chosen["transform"])
                   & (tables["weights"] == chosen["weights"])]
    for distance, color in zip(["Manhattan", "Euclidean", "Mahalanobis"], COLORS):
        line = table[table["distance"] == distance]
        ax.plot(line["n_neighbors"], line["CV Macro-F1 mean"], "o-", color=color, lw=2, label=distance)
    ax.set(title=f"{setting} ({chosen['transform']} transform, weights = {chosen['weights']})",
           xlabel="k (number of neighbors)", ylabel="CV Macro-F1",
           xticks=sorted(line["n_neighbors"]))
    ax.grid(color="#e6e6e6")
    ax.legend(frameon=False)
fig.suptitle("KNN: number of neighbors and distance vs. cross-validation performance")
fig.tight_layout()
fig.savefig(OUT_DIR / "stage4_knn_k_vs_cv.png", dpi=150)
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(13, 10.5))
for ax, ((setting, name), d) in zip(axes.flat, predictions.groupby(["Setting", "Model"], sort=False)):
    ConfusionMatrixDisplay.from_predictions(
        d["y_true"], d["y_pred"], display_labels=CLASSES, normalize="true", values_format=".2f",
        cmap="Blues" if name == "KNN" else "Greens", ax=ax, colorbar=False,
        im_kw={"vmin": 0, "vmax": 1})
    ax.set_title(f"{name} | {setting} (row-normalized)")
fig.tight_layout()
fig.savefig(OUT_DIR / "stage4_confusion_matrices.png", dpi=150)
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=True)
for ax, ((setting, name), d) in zip(axes.flat, reports.groupby(["Setting", "Model"], sort=False)):
    for j, (metric, color) in enumerate(zip(["precision", "recall", "f1-score"], COLORS)):
        bars = ax.bar(np.arange(3) + (j - 1) * 0.27, d[metric], 0.25, color=color, label=metric)
        ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=2)
    ax.set_xticks(range(3), CLASSES)
    ax.set(title=f"{name} | {setting}", ylim=(0, 1.1), ylabel="Test score")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT_DIR / "stage4_class_performance.png", dpi=150)
plt.show()

summary = pd.DataFrame({
    "Setting": metrics["Setting"], "Model": metrics["Model"],
    "Best params": [str(m["params"]) for m in model_settings.values()],
    "CV F1 (mean +- std)": [f"{m:.4f} +- {s:.4f}" for m, s in
                            zip(metrics["CV Macro-F1 mean"], metrics["CV Macro-F1 std"])],
    "Test Acc": metrics["Accuracy"].round(4), "Test Macro-F1": metrics["Macro F1"].round(4),
})
summary.to_csv(OUT_DIR / "stage4_summary.csv", index=False)
metrics.to_csv(OUT_DIR / "stage4_metrics.csv", index=False)
reports.to_csv(OUT_DIR / "stage4_classification_reports.csv", index=False)
predictions.to_csv(OUT_DIR / "stage4_test_predictions.csv", index=False)
tables.to_csv(OUT_DIR / "stage4_cv_results.csv", index=False)
with open(OUT_DIR / "stage4_model_settings.json", "w", encoding="utf-8") as f:
    json.dump({"seed": SEED, "sklearn": sklearn.__version__, "classes": CLASSES,
               "models": model_settings}, f, indent=2)
joblib.dump(models, OUT_DIR / "stage4_final_models.joblib", compress=3)
print(summary.to_string(index=False))
