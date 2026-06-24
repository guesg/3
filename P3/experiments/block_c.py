\
\
\
   
from __future__ import annotations

import os
import time

import pandas as pd

from P3.experiments.block_b import run_block_bc


def run_block_c(log_dir: str = "P3/logs", **kwargs) -> pd.DataFrame:
    c_path = os.path.join(log_dir, "block_c_summary.csv")
    if os.path.exists(c_path):
        return pd.read_csv(c_path)
    _, sum_c = run_block_bc(log_dir=log_dir, **kwargs)
    return sum_c


if __name__ == "__main__":
    t0 = time.time()
    s = run_block_c()
    print(s.to_string(index=False))
    print(f"\nBlock C completed in {time.time() - t0:.1f}s")
