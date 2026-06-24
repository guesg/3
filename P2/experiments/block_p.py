\
\
\
   
from __future__ import annotations

import os
import time
from typing import Dict

import numpy as np
import pandas as pd

from Env.config import EnvConfig
from P2.link_quality.probe_collector import collect_probes
from P2.link_quality.rf_estimator import LinkQualityEstimator, LINK_CLASSES
from utils.result_saver import save_block_results

N_PROBE_PER_CLASS = 20_000
N_STEPS = 600


def run_block_p(log_dir: str = "P2/logs",
                n_probe: int = N_PROBE_PER_CLASS,
                n_steps: int = N_STEPS,
                seed: int = 0) -> Dict:
    os.makedirs(log_dir, exist_ok=True)
    print("  [Block P] Collecting probe samples ...")
    cfg = EnvConfig(N_total=20, eta_ch=1.0, print_diagnostics=False)
    df_probes = collect_probes(cfg, n_steps=n_steps,
                               n_probe_per_class=n_probe, seed=seed)
    print(f"  [Block P] Collected {len(df_probes)} samples")

    estimator = LinkQualityEstimator(n_estimators=100, max_depth=12,
                                     random_state=seed)
    val_metrics = estimator.train(df_probes)

    raw_records, summary_records = [], []
    for lc in LINK_CLASSES:
        m = val_metrics.get(lc, {})
        summary_records.append({
            "link_class": lc, "R2": m.get("R2", 0.0),
            "MAE": m.get("MAE", 1.0), "n_samples": m.get("n_samples", 0),
        })
        pred, true = m.get("pred"), m.get("true")
        if pred is not None and true is not None:
            for p_val, t_val in zip(pred, true):
                raw_records.append({"link_class": lc, "prr_pred": float(p_val),
                                    "prr_true": float(t_val)})

    df_raw = pd.DataFrame(raw_records)
    df_summary = pd.DataFrame(summary_records)
    save_block_results("P2", "P", raw_df=df_raw, summary_df=df_summary, log_dir=log_dir)

    model_path = os.path.join(log_dir, "rf_estimator.pkl")
    estimator.save(model_path)
    print(f"  [Block P] Model saved to {model_path}")
    return {"estimator": estimator, "summary": df_summary,
            "raw": df_raw, "model_path": model_path}


if __name__ == "__main__":
    t0 = time.time()
    result = run_block_p()
    print(f"\nBlock P completed in {time.time() - t0:.1f}s")
