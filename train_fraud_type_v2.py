# -*- coding: utf-8 -*-
"""Four-class fraud typing, 60/20/20 protocol, no five-class variant.

Cleaning and splitting are delegated to ``data_pipeline`` so that the binary
and typing models see exactly the same canonicalisation rules.
"""
from __future__ import annotations

import json
import os
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from data_pipeline import build_all

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.join(BASE_DIR, "reports", "fraud_type_v2")
MODEL_PATH = os.path.join(BASE_DIR, "models", "fraud_type_clf_v2.joblib")
CLASSES = [
    "Impersonating Police",
    "Loan Scam",
    "Impersonating Customer Service",
    "Impersonating Acquaintance",
]
C_GRID = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
SEED = 42


def build_pipeline(c_value: float) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 4),
                    min_df=2,
                    max_features=300000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    C=c_value,
                    class_weight="balanced",
                    random_state=SEED,
                ),
            ),
        ]
    )


def metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
    }


def plot_class_distribution(y_train, y_val, y_test, path):
    labels = CLASSES
    train = [y_train.count(c) for c in labels]
    val = [y_val.count(c) for c in labels]
    test = [y_test.count(c) for c in labels]
    x = np.arange(len(labels))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(x - width, train, width, label="Train")
    ax.bar(x, val, width, label="Validation")
    ax.bar(x + width, test, width, label="Test")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("Impersonating ", "Imp. ") for c in labels], rotation=12)
    ax.set_ylabel("Messages")
    ax.set_title("Class distribution under the 60/20/20 split")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_metrics(rows, path):
    names = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    splits = [r["split"] for r in rows]
    x = np.arange(len(names))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, split in enumerate(splits):
        values = [rows[i][n] for n in names]
        ax.bar(x + (i - 1) * width, values, width, label=split.capitalize())
    ax.set_xticks(x)
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "Macro F1"])
    ax.set_ylim(0.9, 1.01)
    ax.set_ylabel("Score")
    ax.set_title("Four-class metrics on train / validation / test")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_per_class(report, path):
    classes = [c for c in CLASSES if c in report]
    x = np.arange(len(classes))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, key in enumerate(["precision", "recall", "f1-score"]):
        ax.bar(x + (i - 1) * width, [report[c][key] for c in classes], width, label=key.capitalize())
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("Impersonating ", "Imp. ") for c in classes], rotation=12)
    ax.set_ylim(0.9, 1.01)
    ax.set_title("Per-class metrics on the held-out test set")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_confusion(cm, path):
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels([c.replace("Impersonating ", "Imp. ") for c in CLASSES], rotation=25, ha="right")
    ax.set_yticklabels([c.replace("Impersonating ", "Imp. ") for c in CLASSES])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_validation_curve(search, path):
    cs = [r["C"] for r in search]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(cs, [r["train_f1_macro"] for r in search], marker="o", label="Train")
    ax.plot(cs, [r["val_f1_macro"] for r in search], marker="s", label="Validation")
    ax.set_xscale("log")
    ax.set_xlabel("Regularisation strength C (log scale)")
    ax.set_ylabel("Macro F1")
    ax.set_ylim(0.9, 1.01)
    ax.set_title("Validation curve (model selection)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    os.makedirs(REPORT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    t0 = time.time()
    print("[1/6] loading and cleaning corpus ...")
    bundle = build_all()
    four = bundle["four_class"]
    x_train, y_train = four["splits"]["train"]
    x_val, y_val = four["splits"]["val"]
    x_test, y_test = four["splits"]["test"]
    print(f"  train={len(x_train)} val={len(x_val)} test={len(x_test)}")

    print("[2/6] selecting C on the validation partition ...")
    search = []
    for c in C_GRID:
        model = build_pipeline(c)
        model.fit(x_train, y_train)
        train_m = metrics(y_train, model.predict(x_train))
        val_m = metrics(y_val, model.predict(x_val))
        row = {"C": c, "train_f1_macro": train_m["f1_macro"], "val_f1_macro": val_m["f1_macro"],
               "gap_f1": round(train_m["f1_macro"] - val_m["f1_macro"], 4)}
        search.append(row)
        print(f"  C={c:<4} train={row['train_f1_macro']:.4f} val={row['val_f1_macro']:.4f}")
    best = max(search, key=lambda r: r["val_f1_macro"])
    best_c = best["C"]

    print(f"[3/6] fitting final model with C={best_c} ...")
    model = build_pipeline(best_c)
    model.fit(x_train, y_train)
    train_m = metrics(y_train, model.predict(x_train))
    val_m = metrics(y_val, model.predict(x_val))
    test_pred = model.predict(x_test)
    test_m = metrics(y_test, test_pred)
    report = classification_report(y_test, test_pred, labels=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, test_pred, labels=CLASSES)

    print("[4/6] five-fold cross-validation (train+val only) ...")
    x_cv = list(x_train) + list(x_val)
    y_cv = list(y_train) + list(y_val)
    cv_scores = cross_val_score(build_pipeline(best_c), x_cv, y_cv, cv=5, scoring="f1_macro")
    cv_mean, cv_std = float(cv_scores.mean()), float(cv_scores.std())

    print("[5/6] learning curve ...")
    sizes, train_scores, val_scores = learning_curve(
        build_pipeline(best_c), x_train, y_train,
        train_sizes=np.linspace(0.1, 1.0, 6), cv=5, scoring="f1_macro", n_jobs=1,
    )
    lc = {
        "sizes": [int(s) for s in sizes],
        "train_f1": [round(float(v), 4) for v in train_scores.mean(axis=1)],
        "val_f1": [round(float(v), 4) for v in val_scores.mean(axis=1)],
    }

    print("[6/6] writing artefacts ...")
    pd.DataFrame(search).to_csv(os.path.join(REPORT_DIR, "hyperparameter_search.csv"), index=False)
    pd.DataFrame([
        {"split": "train", **train_m},
        {"split": "val", **val_m},
        {"split": "test", **test_m},
    ]).to_csv(os.path.join(REPORT_DIR, "metrics_train_val_test.csv"), index=False)
    pd.DataFrame(
        [{"class": c, "precision": round(report[c]["precision"], 4),
          "recall": round(report[c]["recall"], 4), "f1": round(report[c]["f1-score"], 4),
          "support": int(report[c]["support"])} for c in CLASSES]
    ).to_csv(os.path.join(REPORT_DIR, "per_class_metrics_test.csv"), index=False)
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(os.path.join(REPORT_DIR, "confusion_matrix.csv"))
    pd.DataFrame([{"size": s, "train_f1": tr, "val_f1": va}
                  for s, tr, va in zip(lc["sizes"], lc["train_f1"], lc["val_f1"])]
                 ).to_csv(os.path.join(REPORT_DIR, "learning_curve.csv"), index=False)
    pd.DataFrame([{"fold": i + 1, "f1_macro": round(float(v), 4)} for i, v in enumerate(cv_scores)]
                 ).to_csv(os.path.join(REPORT_DIR, "cv_results.csv"), index=False)

    plot_class_distribution(y_train, y_val, y_test, os.path.join(REPORT_DIR, "fig1_class_distribution.png"))
    plot_metrics([{"split": "train", **train_m}, {"split": "val", **val_m}, {"split": "test", **test_m}],
                 os.path.join(REPORT_DIR, "fig2_metrics.png"))
    plot_per_class(report, os.path.join(REPORT_DIR, "fig3_per_class.png"))
    plot_confusion(cm, os.path.join(REPORT_DIR, "fig4_confusion.png"))
    plot_validation_curve(search, os.path.join(REPORT_DIR, "fig5_validation_curve.png"))

    joblib.dump({
        "model": model,
        "classes": list(model.classes_),
        "version": 3,
        "best_C": best_c,
        "split": {"train": len(x_train), "val": len(x_val), "test": len(x_test)},
        "metrics": {"train": train_m, "val": val_m, "test": test_m},
        "cv_f1_macro": round(cv_mean, 4),
    }, MODEL_PATH)

    out = {
        "cleaning": bundle["summary"]["cleaning"],
        "dataset": bundle["summary"]["four_class"],
        "best_C": best_c,
        "metrics": {"train": train_m, "val": val_m, "test": test_m},
        "overfitting": {
            "gap_val": round(train_m["f1_macro"] - val_m["f1_macro"], 4),
            "gap_test": round(train_m["f1_macro"] - test_m["f1_macro"], 4),
            "max_gap": round(max(train_m["f1_macro"] - val_m["f1_macro"],
                                 train_m["f1_macro"] - test_m["f1_macro"]), 4),
        },
        "cv_f1_macro_mean": round(cv_mean, 4),
        "cv_f1_macro_std": round(cv_std, 4),
        "learning_curve": lc,
        "hyperparameter_search": search,
        "per_class_test": [
            {"class": c, "precision": round(report[c]["precision"], 4),
             "recall": round(report[c]["recall"], 4), "f1": round(report[c]["f1-score"], 4),
             "support": int(report[c]["support"])} for c in CLASSES
        ],
        "confusion_matrix": cm.tolist(),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(REPORT_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(json.dumps({"best_C": best_c, "test": test_m, "cv": [round(cv_mean, 4), round(cv_std, 4)],
                      "elapsed": out["elapsed_seconds"]}, ensure_ascii=False, indent=2))
    print("model:", MODEL_PATH)
    print("reports:", REPORT_DIR)


if __name__ == "__main__":
    main()