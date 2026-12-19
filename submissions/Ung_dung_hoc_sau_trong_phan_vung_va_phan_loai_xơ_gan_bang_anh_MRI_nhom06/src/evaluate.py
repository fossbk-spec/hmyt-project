"""Tính lại chỉ số từ results/predictions.csv. Cách chạy: python src/evaluate.py"""
import sys
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, confusion_matrix, roc_auc_score

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "results/predictions.csv")

def report(name, y, p):
    print(f"== {name} ==")
    print("QWK", round(cohen_kappa_score(y, p, weights="quadratic"), 4))
    print("Accuracy", round(accuracy_score(y, p), 4))
    print(classification_report(y, p, digits=4))
    print(confusion_matrix(y, p))

report("Lát ảnh", df.y_true, df.y_pred)
probs = df[[f"prob_F{i}" for i in range(4)]].to_numpy()
probs = probs / probs.sum(1, keepdims=True)
print("Macro AUC", round(roc_auc_score(df.y_true, probs, multi_class="ovr"), 4))
g = df.groupby("patient_id")
mode = lambda s: s.mode().iloc[0]
report("Bệnh nhân (bỏ phiếu đa số)", g.y_true.agg(mode), g.y_pred.agg(mode))
