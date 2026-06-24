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
from typing import List, Dict, Any

import numpy as np
import pandas as pd

from Env.config import EnvConfig
from Env.core_env import MarineIoTEnv
from P2.link_quality.rf_estimator import LinkQualityEstimator
from P2.algorithms.gmappo import GMAPPO
from utils.progress import poll_progress
from utils.result_saver import save_block_results

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

LR_PAIRS = [
    (1e-4, 1e-4),
    (1e-4, 3e-4),
    (3e-4, 3e-4),
    (3e-4, 1e-3),
    (5e-4, 1e-3),
]
BEST_LR_P2 = (3e-4, 1e-3)
N_SEEDS = 5
N_EPISODES = 1500
N_WINDOWS_PER_EP = 50


def _worker(args):
    import torch
    torch.set_num_threads(1)
    actor_lr, critic_lr, seed, estimator_path, n_episodes, n_windows, device, counter = args
    lr_label = f"a{actor_lr}_c{critic_lr}"

    cfg = EnvConfig(N_total=15, eta_ch=1.25, print_diagnostics=False)
    env = MarineIoTEnv(cfg, mode="link_selection", max_steps=n_windows * 20 + 50)
    rng = np.random.default_rng(seed)

    estimator = LinkQualityEstimator()
    if estimator_path and os.path.exists(estimator_path):
        estimator.load(estimator_path)

    env.reset()
    agent = GMAPPO(len(env.nodes), cfg, estimator, actor_lr=actor_lr,
                   critic_lr=critic_lr, lr_t_max=n_episodes, device=device)

    records: List[Dict[str, Any]] = []
    for ep in range(n_episodes):
        info = agent.train_episode(env, n_windows=n_windows, rng=rng)
        records.append({
            "experiment": "A", "lr_label": lr_label,
            "actor_lr": actor_lr, "critic_lr": critic_lr,
            "seed": seed, "episode": ep,
            "mean_reward": info["mean_reward"], "mean_LA": info["mean_LA"],
            "policy_loss": info.get("policy_loss", 0),
            "value_loss": info.get("value_loss", 0),
        })
        if counter is not None:
            counter.value += 1
    env.close()
    return records


def run_block_a(log_dir: str = "P2/logs",
                estimator: LinkQualityEstimator | None = None,
                estimator_path: str | None = None,
                n_seeds: int = N_SEEDS, n_episodes: int = N_EPISODES,
                n_windows: int = N_WINDOWS_PER_EP,
                n_workers: int | None = None, device: str = "cpu") -> pd.DataFrame:
    os.makedirs(log_dir, exist_ok=True)
    if n_workers is None:
        n_workers = min(os.cpu_count() or 1, 48)
    if estimator_path is None:
        dp = os.path.join(log_dir, "rf_estimator.pkl")
        if estimator is not None and hasattr(estimator, "save"):
            estimator_path = os.path.join(log_dir, "_estimator_shared.pkl")
            estimator.save(estimator_path)
        elif os.path.exists(dp):
            estimator_path = dp

    manager = multiprocessing.Manager()
    counter = manager.Value('i', 0)
    work = [(a, c, s, estimator_path, n_episodes, n_windows, device, counter)
            for a, c in LR_PAIRS for s in range(n_seeds)]

    with ProcessPoolExecutor(max_workers=n_workers,
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(_worker, w) for w in work]
        records = poll_progress(futures, counter, len(work) * n_episodes,
                                f"Block A ({len(work)} cfgs x {n_episodes} ep)", unit="ep")

    df = pd.DataFrame(records)
    summary = (
        df.groupby(["lr_label", "episode"])["mean_reward"]
        .mean()
        .reset_index(name="mean_reward")
    )
    save_block_results("P2", "A", raw_df=df, summary_df=summary, log_dir=log_dir)
    return summary


if __name__ == "__main__":
    t0 = time.time()
    run_block_a()
    print(f"\nBlock A completed in {time.time() - t0:.1f}s")
