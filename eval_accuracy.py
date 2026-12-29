#!/usr/bin/env python3
"""
RSNA Knee Abnormality Detection - Model Accuracy & Macro AUC Evaluator
========================================================================
Calculates per-class ROC AUC and overall Macro-Averaged AUC ROC against ground truth targets.

Usage:
  python3 eval_accuracy.py                       # Evaluates test set (submission.csv vs true_targets.csv)
  python3 eval_accuracy.py --oof                 # Evaluates out-of-fold (oof_predictions.csv vs oof_true_targets.csv)
  python3 eval_accuracy.py --true T.csv --pred P.csv  # Custom CSV paths
"""

import sys
import os
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

TARGETS = [
    "ACL",
    "MCL",
    "Medial Meniscus",
    "Lateral Meniscus",
    "Medial OA",
    "Lateral OA",
    "PF OA",
    "Effusion",
    "Synovitis",
    "Baker's",
    "Contusion",
    "Fracture",
]


def evaluate_accuracy(true_csv_path="true_targets.csv", pred_csv_path="submission.csv"):
    if not os.path.exists(true_csv_path):
        print(f"Notice: Ground truth file '{true_csv_path}' not found.")
        if os.path.exists(pred_csv_path):
            pred_df = pd.read_csv(pred_csv_path)
            template_df = pred_df[["StudyInstanceUID"]].copy()
            for col in TARGETS:
                template_df[col] = 0  # Fill placeholder 0s
            template_df.to_csv(true_csv_path, index=False)
            print(f"Generated template '{true_csv_path}'. Fill in true 0/1 labels to compute exact Macro AUC ROC.")
        return None

    if not os.path.exists(pred_csv_path):
        print(f"Error: Predictions file '{pred_csv_path}' not found.")
        return None

    df_true = pd.read_csv(true_csv_path).sort_values("StudyInstanceUID").reset_index(drop=True)
    df_pred = pd.read_csv(pred_csv_path).sort_values("StudyInstanceUID").reset_index(drop=True)

    common_studies = set(df_true["StudyInstanceUID"]).intersection(set(df_pred["StudyInstanceUID"]))
    if len(common_studies) == 0:
        print("Error: No matching StudyInstanceUIDs between ground truth and predictions.")
        return None

    df_true = df_true[df_true["StudyInstanceUID"].isin(common_studies)].sort_values("StudyInstanceUID").reset_index(drop=True)
    df_pred = df_pred[df_pred["StudyInstanceUID"].isin(common_studies)].sort_values("StudyInstanceUID").reset_index(drop=True)

    per_class_auc = {}
    skipped_classes = []

    for col in TARGETS:
        if col not in df_true.columns or col not in df_pred.columns:
            continue
        y_true = df_true[col].values
        y_pred = df_pred[col].values

        valid_mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
        y_true, y_pred = y_true[valid_mask], y_pred[valid_mask]

        if len(np.unique(y_true)) > 1:
            auc = roc_auc_score(y_true, y_pred)
            per_class_auc[col] = auc
        else:
            skipped_classes.append(col)

    print("\n" + "=" * 58)
    print(f"  RSNA KNEE ABNORMALITY DETECTION - ACCURACY EVALUATOR")
    print("=" * 58)
    print(f"Evaluated Studies : {len(df_pred)}")
    print(f"Ground Truth File : {true_csv_path}")
    print(f"Predictions File  : {pred_csv_path}")
    print("-" * 58)
    print(f"{'Target Abnormality':<22} | {'AUC ROC Score':<12} | Status")
    print("-" * 58)

    for col in TARGETS:
        if col in per_class_auc:
            auc_val = per_class_auc[col]
            status = "EXCELLENT (>=0.90)" if auc_val >= 0.90 else ("GOOD (>=0.80)" if auc_val >= 0.80 else "NEEDS IMP")
            print(f"{col:<22} | {auc_val:<12.4f} | {status}")
        elif col in skipped_classes:
            print(f"{col:<22} | {'N/A (1 class)':<12} | Single Class in GT")
        else:
            print(f"{col:<22} | {'Missing':<12} | Column Missing")

    print("-" * 58)
    if per_class_auc:
        macro_auc = np.mean(list(per_class_auc.values()))
        print(f"Overall Macro AUC ROC  : {macro_auc:.4f}")
        if macro_auc >= 0.90:
            print("Target Goal Achieved! (Macro AUC >= 0.900)")
        else:
            print(f"Gap to Goal (0.900)    : +{0.900 - macro_auc:.4f}")
    else:
        print("Overall Macro AUC ROC  : N/A (Ground truth file has placeholder 0s for all targets)")
    print("=" * 58 + "\n")

    return per_class_auc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Macro AUC Accuracy Evaluator")
    parser.add_argument("--oof", action="store_true", help="Evaluate Out-Of-Fold predictions (oof_true_targets.csv vs oof_predictions.csv)")
    parser.add_argument("--true", default=None, help="Path to ground truth CSV")
    parser.add_argument("--pred", default=None, help="Path to predictions CSV")
    args = parser.parse_args(sys.argv[1:])

    if args.oof:
        true_path = args.true or "oof_true_targets.csv"
        pred_path = args.pred or "oof_predictions.csv"
    else:
        true_path = args.true or "true_targets.csv"
        pred_path = args.pred or "submission.csv"

    evaluate_accuracy(true_path, pred_path)
