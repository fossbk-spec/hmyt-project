"""
Milestone 3 – Module: Experiment Tracking with TensorBoard and Local W&B
========================================================================
Quản lý ghi log huấn luyện, siêu tham số, chỉ số đánh giá y tế:
- TensorBoard: Ghi log scalars (loss, f1_macro, auc, sensitivity), text metrics, run events.
- W&B Local/Offline: Lưu runs dưới dạng JSON/CSV có cấu trúc cho báo cáo tuần & dashboard.
"""

import os
import json
import time
try:
    from tensorboardX import SummaryWriter
except ImportError:
    SummaryWriter = None
import pandas as pd
import numpy as np

class ExperimentTracker:
    def __init__(self, log_dir="artifacts/tensorboard_logs", exp_name="m3_experiment"):
        self.log_dir = log_dir
        self.exp_name = exp_name
        self.run_dir = os.path.join(log_dir, f"{exp_name}_{int(time.time())}")
        os.makedirs(self.run_dir, exist_ok=True)
        self.writer = SummaryWriter(self.run_dir) if SummaryWriter is not None else None
        if self.writer is None:
            print("⚠ tensorboardX chưa cài — chuyển sang ghi log cục bộ JSON/CSV.")
        self.history = []

    def log_metrics(self, step_name, metrics, step=0):
        """Ghi nhận dict metrics vào TensorBoard (nếu có) và history."""
        record = {"step_name": step_name, "step": step, "timestamp": time.time()}
        for k, v in metrics.items():
            if isinstance(v, (int, float, np.floating, np.integer)):
                if self.writer:
                    self.writer.add_scalar(f"{step_name}/{k}", float(v), step)
                record[k] = float(v)
            elif isinstance(v, dict):
                for sub_k, sub_v in v.items():
                    if isinstance(sub_v, (int, float, np.floating, np.integer)):
                        if self.writer:
                            self.writer.add_scalar(f"{step_name}/{k}_{sub_k}", float(sub_v), step)
                        record[f"{k}_{sub_k}"] = float(sub_v)
        self.history.append(record)
        if self.writer:
            self.writer.flush()

    def log_hyperparams(self, params, metrics):
        """Log hparams dict và kết quả tương ứng."""
        hparams_str = json.dumps(params, indent=2, ensure_ascii=False)
        if self.writer:
            self.writer.add_text("Hyperparameters", hparams_str, 0)
        
        flat_metrics = {}
        for k, v in metrics.items():
            if isinstance(v, (int, float, np.floating, np.integer)):
                flat_metrics[k] = float(v)
            elif isinstance(v, dict):
                for sub_k, sub_v in v.items():
                    if isinstance(sub_v, (int, float, np.floating, np.integer)):
                        flat_metrics[f"{k}_{sub_k}"] = float(sub_v)
        if self.writer:
            self.writer.add_text("Final_Metrics", json.dumps(flat_metrics, indent=2), 0)

    def close(self):
        """Đóng SummaryWriter và xuất file summary CSV."""
        if self.writer:
            self.writer.close()
        df = pd.DataFrame(self.history)
        summary_path = os.path.join(self.run_dir, "run_summary.csv")
        df.to_csv(summary_path, index=False)
        print(f"✓ Tracking logs saved to: {self.run_dir}")
        if self.writer:
            print(f"  (Chạy lệnh xem: tensorboard --logdir={self.log_dir})")
        return summary_path
