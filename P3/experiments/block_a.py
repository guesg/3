\
\
\
\
\
   
from __future__ import annotations

import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from Env.config import EnvConfig
from Env.core_env import MarineIoTEnv
from P3.algorithms.improved_matd3 import ImprovedMATD3
from utils.progress import poll_progress
from utils.result_saver import save_block_results

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

LR_PAIRS = [
    (1e-1, 3e-1),
    (1e-2, 3e-2),
    (1e-3, 3e-3),
    (1e-4, 3e-4),
    (1e-5, 3e-5),
]
BEST_LR_P3 = (3e-4, 1e-3)
N_SEEDS = 5
N_EPISODES = 1500
N_WINDOWS = 50


def _worker(args: Tuple) -> List[Dict[str, Any]]:
    lr_pair, seed, n_episodes, n_windows, device, counter = args
    actor_lr, critic_lr = lr_pair
    import torch
    torch.set_num_threads(1)
    cfg = EnvConfig(N_total=20, print_diagnostics=False)
    env = MarineIoTEnv(cfg, mode="resource_mgmt", max_steps=n_windows * 20 + 50)
    rng = np.random.default_rng(seed)

    agent = ImprovedMATD3(min(cfg.N_src, cfg.node_counts["buoy"]), cfg,
                          actor_lr=actor_lr, critic_lr=critic_lr,
                          n_episodes=n_episodes, device=device)
    records: List[Dict[str, Any]] = []
    for ep in range(n_episodes):
        info = agent.train_episode(env, n_windows=n_windows, rng=rng)
        records.append({
            "experiment": "A",
            "lr_label": f"a{actor_lr:.0e}_c{critic_lr:.0e}",
            "actor_lr": actor_lr, "critic_lr": critic_lr,
            "seed": seed, "episode": ep,
            "mean_reward": info["mean_reward"],
            "mean_T_total": info["mean_T_total"],
            "mean_E_total": info["mean_E_total"],
            "mean_Gamma": info["mean_Gamma"],
            "policy_loss": info.get("policy_loss", 0),
            "value_loss": info.get("value_loss", 0),
        })
        if counter is not None:
            counter.value += 1
    env.close()
    return records


def run_block_a(log_dir: str = "P3/logs", n_seeds: int = N_SEEDS,
                n_episodes: int = N_EPISODES, n_windows: int = N_WINDOWS,
                n_workers: int | None = None, device: str = "cpu") -> pd.DataFrame:
    os.makedirs(log_dir, exist_ok=True)
    if n_workers is None:
        n_workers = min(os.cpu_count() or 1, 48)

    manager = multiprocessing.Manager()
    counter = manager.Value('i', 0)
    work = [(lp, s, n_episodes, n_windows, device, counter)
            for lp in LR_PAIRS for s in range(n_seeds)]

    with ProcessPoolExecutor(max_workers=n_workers,
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(_worker, w) for w in work]
        records = poll_progress(futures, counter, len(work) * n_episodes,
                                f"Block A ({len(work)} LR pairs x {n_episodes} ep)", unit="ep")

    df = pd.DataFrame(records)
    summary = (
        df.groupby(["lr_label", "episode"])["mean_reward"]
        .mean()
        .reset_index(name="mean_reward")
    )
    wide = summary.pivot_table(index="episode", columns="lr_label",
                               values="mean_reward").reset_index()
    save_block_results("P3", "A", raw_df=df, summary_df=wide, log_dir=log_dir)
    return wide


if __name__ == "__main__":
    t0 = time.time()
    run_block_a()
    print(f"\nBlock A completed in {time.time() - t0:.1f}s")
