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

import numpy as np
import pandas as pd

from Env.config import EnvConfig
from Env.core_env import MarineIoTEnv
from P2.link_quality.rf_estimator import LinkQualityEstimator
from P2.algorithms.gmappo import GMAPPO
from P2.algorithms.mappo import MAPPO
from P2.algorithms.greedy import GreedySelector
from P2.algorithms.aco import ACOSelector
from P2.algorithms.ga import GASelector
from P2.experiments.block_a import BEST_LR_P2
from utils.progress import poll_progress
from utils.result_saver import save_block_results

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

WQ_VALUES = [0.2, 0.3, 0.5, 0.7, 0.8]
N_SEEDS = 5
N_TRAIN = 1500
N_EVAL = 200
N_WIN_TRAIN = 50
ALGO_NAMES = ["GMAPPO", "MAPPO", "Greedy", "ACO", "GA"]
RL_ALGOS = {"GMAPPO", "MAPPO"}


def _train_eval_rl(agent, env, n_train, n_eval, rng, n_win=20, counter=None):
    for _ in range(n_train):
        agent.train_episode(env, n_windows=n_win, rng=rng)
        if counter is not None:
            counter.value += 1
    agent._prev_actions.clear()
    agent._sinr_histories.clear()
    env.reset()
    src = agent.path_mgr.select_source_buoys(env.nodes, agent.cfg.N_src, rng)
    las, qs, ss = [], [], []
    for _ in range(n_eval):
        r = agent.run_window(env, src, n_steps=10, rng=rng)
        las.append(r["mean_LA"]); qs.append(r["mean_Q"]); ss.append(r["mean_S"])
        if counter is not None:
            counter.value += 1
    return float(np.mean(las)), float(np.mean(qs)), float(np.mean(ss))


def _worker(args):
    import torch
    torch.set_num_threads(1)
    w_q, seed, algo, est_path, n_train, n_eval, n_win, device, counter = args
    w_s = round(1.0 - w_q, 2)
    cfg = EnvConfig(N_total=15, eta_ch=1.25, w_Q=w_q, w_S=w_s, print_diagnostics=False)
    env = MarineIoTEnv(cfg, mode="link_selection", max_steps=max(n_win, n_eval) * 20 + 200)
    rng = np.random.default_rng(seed)
    est = LinkQualityEstimator()
    if est_path and os.path.exists(est_path):
        est.load(est_path)
    env.reset()
    n = len(env.nodes)
    a_lr, c_lr = BEST_LR_P2

    if algo == "GMAPPO":
        ag = GMAPPO(n, cfg, est, actor_lr=a_lr, critic_lr=c_lr, lr_t_max=n_train, device=device)
        la, q, s = _train_eval_rl(ag, env, n_train, n_eval, rng, n_win, counter)
    elif algo == "MAPPO":
        ag = MAPPO(n, cfg, est, actor_lr=a_lr, critic_lr=c_lr, device=device)
        la, q, s = _train_eval_rl(ag, env, n_train, n_eval, rng, n_win, counter)
    else:
        sel_cls = {"Greedy": GreedySelector, "ACO": ACOSelector, "GA": GASelector}[algo]
        ag = sel_cls(n, cfg, est)
        r = ag.run_episode(env, n_eval, rng)
        la, q, s = r["mean_LA"], r["mean_Q"], r["mean_S"]
        if counter is not None:
            counter.value += 1

    env.close()
    return [{"experiment": "D", "w_Q": w_q, "w_S": w_s, "seed": seed, "algorithm": algo,
             "mean_LA": la, "mean_Q": q, "mean_S": s}]


def run_block_d(log_dir="P2/logs", estimator_path=None,
                n_seeds=N_SEEDS, n_train=N_TRAIN, n_eval=N_EVAL,
                n_windows_train=N_WIN_TRAIN, n_workers=None, device="cpu"):
    os.makedirs(log_dir, exist_ok=True)
    if n_workers is None:
        n_workers = min(os.cpu_count() or 1, 48)
    if estimator_path is None:
        dp = os.path.join(log_dir, "rf_estimator.pkl")
        if os.path.exists(dp):
            estimator_path = dp

    manager = multiprocessing.Manager()
    counter = manager.Value('i', 0)
    work = [(wq, s, al, estimator_path, n_train, n_eval, n_windows_train, device, counter)
            for wq in WQ_VALUES for s in range(n_seeds) for al in ALGO_NAMES]

    n_rl = sum(1 for w in work if w[2] in RL_ALGOS)
    total = n_rl * (n_train + n_eval) + (len(work) - n_rl)
    with ProcessPoolExecutor(max_workers=n_workers,
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(_worker, w) for w in work]
        records = poll_progress(futures, counter, total, f"Block D ({len(work)} cfgs)", unit="step")

    df = pd.DataFrame(records)
    pivot = df.pivot_table(index=["w_Q", "w_S"], columns="algorithm",
                           values=["mean_LA", "mean_Q", "mean_S"], aggfunc="mean")
    pivot.columns = [f"{a}_{m}_mean" for m, a in pivot.columns]
    pivot = pivot.reset_index()
    save_block_results("P2", "D", raw_df=df, summary_df=pivot, log_dir=log_dir)
    return pivot


if __name__ == "__main__":
    t0 = time.time()
    run_block_d()
    print(f"\nBlock D completed in {time.time() - t0:.1f}s")
