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
from P1.protocols.irnd import IRNDProtocol
from P1.algorithms.improved_ippo import ImprovedIPPO
from P1.algorithms.ippo import IPPO
from P1.algorithms.greedy import GreedyOptimizer
from P1.algorithms.aco import ACOOptimizer
from P1.algorithms.ga import GAOptimizer
from P1.experiments.block_c import BEST_LR_PAIR_P1
from utils.progress import poll_progress
from utils.result_saver import save_block_results

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ETA_N_VALUES = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
N_SEEDS = 5
N_TRAIN_EPISODES = 1500
N_EVAL_WINDOWS = 200

ALGO_NAMES = ["MAPPO", "IPPO", "Greedy", "ACO", "GA"]
RL_ALGOS = {"MAPPO", "IPPO"}


def _train_and_eval_rl(agent, env, protocol, cfg, rng, n_train, n_eval,
                       n_windows_train=10, counter=None):
    for ep in range(n_train):
        agent.train_episode(env, protocol, n_windows=n_windows_train, rng=rng)
        if counter is not None:
            counter.value += 1

    obs, _ = env.reset()
    nodes = env.nodes
    n = len(nodes)
    energies = []
    has_global = hasattr(agent, 'build_global_state')
    for w in range(n_eval):
        if has_global:
            gs = agent.build_global_state(obs)
            actions, _ = agent.select_actions(obs, gs)
        else:
            actions, _ = agent.select_actions(obs)
        result = protocol.run_window(nodes, cfg, rng, [actions] * cfg.N_slot)
        energies.append(result["mean_energy"] * n)
        obs, _, term, trunc, _ = env.step(actions)
        if term or trunc:
            obs, _ = env.reset()
        if counter is not None:
            counter.value += 1
    return float(np.mean(energies))


def _run_single(args):
    import torch
    torch.set_num_threads(1)
    eta_n, seed, algo_name, n_train, n_eval, n_windows_train, device, counter = args
    cfg = EnvConfig(N_total=50, eta_N=eta_n, print_diagnostics=False)
    rng = np.random.default_rng(seed)
    n = cfg.N_total
    a_lr, c_lr = BEST_LR_PAIR_P1

    algo_factories = {
        "MAPPO": lambda: ImprovedIPPO(n, cfg=cfg, actor_lr=a_lr, critic_lr=c_lr, device=device),
        "IPPO": lambda: IPPO(n, cfg=cfg, actor_lr=a_lr, critic_lr=c_lr, device=device),
        "Greedy": lambda: GreedyOptimizer(n, cfg=cfg),
        "ACO": lambda: ACOOptimizer(n, cfg=cfg),
        "GA": lambda: GAOptimizer(n, cfg=cfg),
    }

    env = MarineIoTEnv(cfg, mode="discovery", max_steps=n_eval * cfg.N_slot)
    protocol = IRNDProtocol(cfg)
    agent = algo_factories[algo_name]()

    if algo_name in RL_ALGOS:
        total_e = _train_and_eval_rl(agent, env, protocol, cfg, rng,
                                     n_train, n_eval, n_windows_train, counter)
    else:
        result = agent.run_episode(env, protocol, n_eval, rng)
        total_e = result["mean_energy"] * n
        if counter is not None:
            counter.value += 1

    env.close()
    return [{"experiment": "D", "eta_N": eta_n, "seed": seed,
             "algorithm": algo_name, "total_E_ND": total_e}]


def run_block_d(log_dir: str = "P1/logs", n_seeds: int = N_SEEDS,
                n_train: int = N_TRAIN_EPISODES,
                n_eval: int = N_EVAL_WINDOWS,
                n_windows_train: int = 10,
                n_workers: int = None,
                device: str = "cpu") -> pd.DataFrame:
    os.makedirs(log_dir, exist_ok=True)
    if n_workers is None:
        n_workers = min(os.cpu_count() or 1, 48)

    manager = multiprocessing.Manager()
    counter = manager.Value('i', 0)
    args_list = [(eta_n, seed, algo, n_train, n_eval, n_windows_train, device, counter)
                 for eta_n in ETA_N_VALUES
                 for seed in range(n_seeds)
                 for algo in ALGO_NAMES]

    n_rl = sum(1 for _, _, a, *_ in args_list if a in RL_ALGOS)
    n_nonrl = len(args_list) - n_rl
    total_steps = n_rl * (n_train + n_eval) + n_nonrl

    with ProcessPoolExecutor(max_workers=n_workers,
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(_run_single, a) for a in args_list]
        all_records = poll_progress(futures, counter, total_steps,
                                    f"Block D ({len(args_list)} cfgs)", unit="step")

    df = pd.DataFrame(all_records)
    pivot = df.pivot_table(index="eta_N", columns="algorithm",
                           values="total_E_ND", aggfunc="mean")
    pivot.columns = [f"{algo}_mean" for algo in pivot.columns]
    pivot = pivot.reset_index()
    save_block_results("P1", "D", raw_df=df, summary_df=pivot, log_dir=log_dir)
    return pivot


if __name__ == "__main__":
    t0 = time.time()
    summary = run_block_d()
    print(summary.to_string(index=False))
    print(f"\nBlock D completed in {time.time() - t0:.1f}s")
