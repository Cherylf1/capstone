# -*- coding: utf-8 -*-
"""Binary BERT retraining under a 60/20/20 protocol with early stopping.

Differences from the original single-split training script:

* data comes from :mod:`data_pipeline`, so cleaning and canonicalisation are
  identical to the typing model and to inference;
* the split is stratified 60/20/20 (train / validation / test) with seed 42;
* the validation partition is evaluated at the end of every epoch and the
  checkpoint with the best validation macro F1 is kept;
* training stops when validation macro F1 has not improved for ``PATIENCE``
  epochs;
* the test partition is touched exactly once, after the best checkpoint is
  reloaded;
* the deployment thresholds (0.95 / 0.05) are measured on the validation
  probabilities so the thesis can report where they sit.

Outputs
-------
models/bert-sms-fraud-v2/            best checkpoint + tokenizer
reports/bert_v2/training_log.csv     one row per epoch
reports/bert_v2/metrics.json         split sizes, cleaning stats, metrics,
                                     thresholds, early-stopping record
reports/bert_v2/per_class_test.csv
reports/bert_v2/confusion_matrix.csv
reports/bert_v2/fig1_loss.png
reports/bert_v2/fig2_val_f1.png
"""
from __future__ import annotations

import json
import os
import random
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data_pipeline import build_all

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = "bert-base-chinese"
OUTPUT_DIR = os.path.join(BASE_DIR, "models", "bert-sms-fraud-v2")
REPORT_DIR = os.path.join(BASE_DIR, "reports", "bert_v2")

MAX_LENGTH = 64
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
MAX_EPOCHS = 6
PATIENCE = 2
MIN_DELTA = 5e-4
GRAD_CLIP = 1.0
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SMSDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        encoding = self.tokenizer(
            str(self.texts[idx]),
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(int(self.labels[idx]), dtype=torch.long),
        }


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_sum, batches = 0.0, 0
    probs: list[float] = []
    gold: list[int] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss_sum += float(outputs.loss.item())
        batches += 1
        p = torch.softmax(outputs.logits, dim=1)[:, 1]
        probs.extend(p.detach().cpu().tolist())
        gold.extend(labels.detach().cpu().tolist())
    probs_arr = np.asarray(probs)
    gold_arr = np.asarray(gold)
    pred = (probs_arr >= 0.5).astype(int)
    return {
        "loss": loss_sum / max(batches, 1),
        "accuracy": float(accuracy_score(gold_arr, pred)),
        "f1_macro": float(f1_score(gold_arr, pred, average="macro")),
        "f1_fraud": float(f1_score(gold_arr, pred, average="binary")),
        "precision_macro": float(precision_score(gold_arr, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(gold_arr, pred, average="macro", zero_division=0)),
    }, probs_arr, gold_arr


def build_scheduler(optimizer, total_steps: int):
    warmup = int(total_steps * WARMUP_RATIO)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return step / max(warmup, 1)
        return max(0.0, (total_steps - step) / max(total_steps - warmup, 1))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def select_band(probs: np.ndarray, gold: np.ndarray, target: float = 0.999) -> dict:
    """Choose the deployment band by precision, not by a degenerate F1.

    ``high`` is the lowest threshold whose fraud decisions reach *target*
    precision; ``low`` is the highest threshold whose normal decisions reach
    the same purity.  At least 50 decisions of each kind are required, so the
    estimate is not driven by a handful of messages.
    """
    high = 0.95
    for t in np.round(np.arange(0.50, 1.0, 0.01), 2):
        decided = probs >= t
        if decided.sum() >= 50 and float(gold[decided].mean()) >= target:
            high = float(t)
            break

    low = 0.05
    for t in np.round(np.arange(0.50, 0.0, -0.01), 2):
        decided = probs <= t
        if decided.sum() >= 50 and float((gold[decided] == 0).mean()) >= target:
            low = float(t)
            break

    return {"low": low, "high": high, "target_precision": target}


def deploy_band_metrics(probs, gold, low=0.05, high=0.95) -> dict:
    """Statistics of the two deployment thresholds actually used at inference."""
    total = len(gold)
    fraud = probs >= high
    normal = probs <= low
    grey = ~(fraud | normal)
    return {
        "threshold_low": low,
        "threshold_high": high,
        "fraud_side": int(fraud.sum()),
        "normal_side": int(normal.sum()),
        "grey_zone": int(grey.sum()),
        "fraud_side_precision": round(float(gold[fraud].mean()), 4) if fraud.any() else None,
        "normal_side_purity": round(float((gold[normal] == 0).mean()), 4) if normal.any() else None,
        "fraud_side_share": round(float(fraud.sum() / total), 4),
        "normal_side_share": round(float(normal.sum() / total), 4),
        "grey_share": round(float(grey.sum() / total), 4),
    }


def plot_curves(log: list[dict], report_dir: str) -> None:
    epochs = [r["epoch"] for r in log]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, [r["train_loss"] for r in log], marker="o", label="Train")
    ax.plot(epochs, [r["val_loss"] for r in log], marker="s", label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Binary BERT training and validation loss")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(report_dir, "fig1_loss.png"), dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, [r["val_f1_macro"] for r in log], marker="o", label="Validation macro F1")
    ax.plot(epochs, [r["val_f1_fraud"] for r in log], marker="s", label="Validation fraud-class F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("F1")
    ax.set_ylim(0.9, 1.01)
    ax.set_title("Validation scores per epoch")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(report_dir, "fig2_val_f1.png"), dpi=180)
    plt.close(fig)


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    set_seed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    if torch.cuda.is_available():
        print(f"gpu: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True

    t0 = time.time()
    print("[1/5] loading and cleaning corpus ...")
    bundle = build_all()
    split = bundle["binary"]["splits"]
    x_train, y_train = split["train"]
    x_val, y_val = split["val"]
    x_test, y_test = split["test"]
    print(f"  train={len(x_train)} val={len(x_val)} test={len(x_test)}")

    print("[2/5] tokenising ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_loader = DataLoader(SMSDataset(x_train, y_train, tokenizer), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SMSDataset(x_val, y_val, tokenizer), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(SMSDataset(x_test, y_test, tokenizer), batch_size=BATCH_SIZE, shuffle=False)

    print("[3/5] training with per-epoch validation and early stopping ...")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(device)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * MAX_EPOCHS
    scheduler = build_scheduler(optimizer, total_steps)

    log: list[dict] = []
    best_f1, best_epoch, best_loss = -1.0, 0, float("inf")
    stale = 0
    stop_reason = "max_epochs"

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running, steps = 0.0, 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            outputs.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            scheduler.step()
            running += float(outputs.loss.item())
            steps += 1

        train_loss = running / max(steps, 1)
        val_metrics, _, _ = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": round(train_loss, 4),
               "val_loss": round(val_metrics["loss"], 4),
               "val_accuracy": round(val_metrics["accuracy"], 4),
               "val_precision_macro": round(val_metrics["precision_macro"], 4),
               "val_recall_macro": round(val_metrics["recall_macro"], 4),
               "val_f1_macro": round(val_metrics["f1_macro"], 4),
               "val_f1_fraud": round(val_metrics["f1_fraud"], 4)}
        log.append(row)
        print(f"  epoch {epoch}: train_loss={train_loss:.4f} val_loss={row['val_loss']:.4f} "
              f"val_acc={row['val_accuracy']:.4f} val_f1={row['val_f1_macro']:.4f}")

        improved = row["val_f1_macro"] > best_f1 + MIN_DELTA
        if improved or (abs(row["val_f1_macro"] - best_f1) <= MIN_DELTA and row["val_loss"] < best_loss):
            best_f1, best_epoch, best_loss = row["val_f1_macro"], epoch, row["val_loss"]
            model.save_pretrained(OUTPUT_DIR)
            tokenizer.save_pretrained(OUTPUT_DIR)
            stale = 0
            print(f"    new best checkpoint (val_f1={best_f1:.4f})")
        else:
            stale += 1
            if stale >= PATIENCE:
                stop_reason = f"early_stopping (no improvement for {PATIENCE} epochs)"
                print(f"    early stop at epoch {epoch}")
                break

    print(f"[4/5] reloading best checkpoint from epoch {best_epoch} ...")
    model = AutoModelForSequenceClassification.from_pretrained(OUTPUT_DIR).to(device)

    val_metrics, val_probs, val_gold = evaluate(model, val_loader, device)
    band = select_band(val_probs, val_gold)
    deploy = deploy_band_metrics(val_probs, val_gold, 0.05, 0.95)

    print("[5/5] single evaluation on the held-out test partition ...")
    test_metrics, test_probs, test_gold = evaluate(model, test_loader, device)
    test_pred = (test_probs >= 0.5).astype(int)
    report = classification_report(
        test_gold, test_pred, labels=[0, 1], target_names=["Normal", "Fraud"], output_dict=True, zero_division=0
    )
    cm = confusion_matrix(test_gold, test_pred, labels=[0, 1])
    test_deploy = deploy_band_metrics(test_probs, test_gold, 0.05, 0.95)

    test_at_band = deploy_band_metrics(test_probs, test_gold, band["low"], band["high"])
    decided = (test_probs >= band["high"]) | (test_probs <= band["low"])
    if decided.any():
        band_pred = np.where(test_probs >= band["high"], 1, 0)
        test_at_band["accuracy_on_decided"] = round(float(accuracy_score(test_gold[decided], band_pred[decided])), 4)
        test_at_band["f1_macro_on_decided"] = round(
            float(f1_score(test_gold[decided], band_pred[decided], average="macro", labels=[0, 1])), 4
        )

    pd.DataFrame(log).to_csv(os.path.join(REPORT_DIR, "training_log.csv"), index=False)
    pd.DataFrame([
        {"class": name, "precision": round(report[name]["precision"], 4),
         "recall": round(report[name]["recall"], 4), "f1": round(report[name]["f1-score"], 4),
         "support": int(report[name]["support"])} for name in ("Normal", "Fraud")
    ]).to_csv(os.path.join(REPORT_DIR, "per_class_test.csv"), index=False)
    pd.DataFrame(cm, index=["Normal", "Fraud"], columns=["Normal", "Fraud"]).to_csv(
        os.path.join(REPORT_DIR, "confusion_matrix.csv")
    )
    plot_curves(log, REPORT_DIR)

    out = {
        "cleaning": bundle["summary"]["cleaning"],
        "dataset": bundle["summary"]["binary"],
        "protocol": {
            "split": "stratified 60/20/20, seed 42",
            "model": MODEL_NAME,
            "max_length": MAX_LENGTH,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "warmup_ratio": WARMUP_RATIO,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "min_delta": MIN_DELTA,
            "model_selection": "best validation macro F1 (tie-break: lower validation loss)",
        },
        "epochs_run": len(log),
        "best_epoch": best_epoch,
        "stop_reason": stop_reason,
        "validation": {k: round(v, 4) for k, v in val_metrics.items()},
        "test": {k: round(v, 4) for k, v in test_metrics.items()},
        "deploy_band_validation": deploy,
        "deploy_band_test": test_deploy,
        "selected_band_validation": band,
        "test_at_selected_band": test_at_band,
        "per_class_test": [
            {"class": name, "precision": round(report[name]["precision"], 4),
             "recall": round(report[name]["recall"], 4), "f1": round(report[name]["f1-score"], 4),
             "support": int(report[name]["support"])} for name in ("Normal", "Fraud")
        ],
        "confusion_matrix": cm.tolist(),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(REPORT_DIR, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(out, handle, ensure_ascii=False, indent=2)

    print(json.dumps({
        "best_epoch": best_epoch,
        "stop_reason": stop_reason,
        "val": out["validation"],
        "test": out["test"],
        "deploy_band_test": test_deploy,
        "elapsed": out["elapsed_seconds"],
    }, ensure_ascii=False, indent=2))
    print("model:", OUTPUT_DIR)
    print("reports:", REPORT_DIR)


if __name__ == "__main__":
    main()