\
\
\
\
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
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from Env.config import EnvConfig
from Env.core_env import MarineIoTEnv
from P3.algorithms.improved_matd3 import ImprovedMATD3
from P3.algorithms.matd3 import MATD3
from P3.algorithms.greedy import GreedyAllocator
from P3.algorithms.aco import ACOAllocator
from P3.algorithms.ga import GAAllocator
from P3.experiments.block_a import BEST_LR_P3
from utils.progress import poll_progress
from utils.result_saver import save_block_results

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

M_TOT_VALUES = [20e6, 40e6, 60e6, 80e6, 100e6]
N_SEEDS = 5
N_TRAIN = 1500
N_EVAL = 200
ALGO_NAMES = ["Improved_MATD3", "MATD3", "Greedy", "ACO", "GA"]
RL_ALGOS = {"Improved_MATD3", "MATD3"}


def _train_eval_rl(agent, env, n_train, n_eval, rng, n_win=5, counter=None):
    for _ in range(n_train):
        agent.train_episode(env, n_windows=n_win, rng=rng)
        if counter is not None:
            counter.value += 1
    env.reset()
    T_v, E_v, G_v = [], [], []
    for _ in range(n_eval):
        m = agent.eval_window(env, rng=rng)
        T_v.append(m["mean_T_total"]); E_v.append(m["mean_E_total"]); G_v.append(m["mean_Gamma"])
        if counter is not None:
            counter.value += 1
    return float(np.mean(T_v)), float(np.mean(E_v)), float(np.mean(G_v))


def _worker(args):
    m_tot, seed, algo, n_train, n_eval, n_win, device, counter = args
    import torch
    torch.set_num_threads(1)
    cfg = EnvConfig(N_total=20, M_tot=m_tot, print_diagnostics=False)
    env = MarineIoTEnv(cfg, mode="resource_mgmt", max_steps=n_eval * 20 + 100)
    rng = np.random.default_rng(seed)
    n = min(cfg.N_src, cfg.node_counts["buoy"])
    a_lr, c_lr = BEST_LR_P3

    if algo == "Improved_MATD3":
        ag = ImprovedMATD3(n, cfg, actor_lr=a_lr, critic_lr=c_lr, n_episodes=n_train, device=device)
        mT, mE, mG = _train_eval_rl(ag, env, n_train, n_eval, rng, n_win, counter)
    elif algo == "MATD3":
        ag = MATD3(n, cfg, actor_lr=a_lr, critic_lr=c_lr, device=device)
        mT, mE, mG = _train_eval_rl(ag, env, n_train, n_eval, rng, n_win, counter)
    else:
        cls = {"Greedy": GreedyAllocator, "ACO": ACOAllocator, "GA": GAAllocator}[algo]
        ag = cls(n, cfg)
        r = ag.run_episode(env, n_eval, rng)
        mT, mE, mG = r["mean_T_total"], r["mean_E_total"], r.get("mean_Gamma", 0.0)
        if counter is not None:
            counter.value += 1

    env.close()
    return [{"experiment": "D", "M_tot_Mbit": m_tot / 1e6, "seed": seed,
             "algorithm": algo, "mean_T_total": mT, "mean_E_total": mE, "mean_Gamma": mG}]


def run_block_d(log_dir: str = "P3/logs", n_seeds: int = N_SEEDS,
                n_train: int = N_TRAIN, n_eval: int = N_EVAL,
                n_windows_train: int = 5, n_workers: int | None = None,
                device: str = "cpu") -> pd.DataFrame:
    os.makedirs(log_dir, exist_ok=True)
    if n_workers is None:
        n_workers = min(os.cpu_count() or 1, 48)

    manager = multiprocessing.Manager()
    counter = manager.Value('i', 0)
    work = [(mt, s, al, n_train, n_eval, n_windows_train, device, counter)
            for mt in M_TOT_VALUES for s in range(n_seeds) for al in ALGO_NAMES]

    n_rl = sum(1 for w in work if w[2] in RL_ALGOS)
    total = n_rl * (n_train + n_eval) + (len(work) - n_rl)
    with ProcessPoolExecutor(max_workers=n_workers,
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(_worker, w) for w in work]
        records = poll_progress(futures, counter, total,
                                f"Block D ({len(work)} cfgs)", unit="step")

    df = pd.DataFrame(records)
    agg = df.groupby(["M_tot_Mbit", "algorithm"]).agg(
        mean_T=("mean_T_total", "mean"),
        mean_E=("mean_E_total", "mean"),
        mean_Gamma=("mean_Gamma", "mean"),
    ).reset_index()
    wide = agg.pivot_table(index="M_tot_Mbit", columns="algorithm",
                           values=["mean_T", "mean_E", "mean_Gamma"])
    wide.columns = [f"{v}_{a}" for v, a in wide.columns]
    wide = wide.reset_index()
    save_block_results("P3", "D", raw_df=df, summary_df=wide, log_dir=log_dir)
    return wide


if __name__ == "__main__":
    t0 = time.time()
    run_block_d()
    print(f"\nBlock D completed in {time.time() - t0:.1f}s")
