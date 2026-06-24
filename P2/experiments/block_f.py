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
from typing import Any

import numpy as np
import pandas as pd

from Env.config import EnvConfig
from Env.core_env import MarineIoTEnv
from P2.algorithms.gmappo import GMAPPO
from P2.algorithms.mappo import MAPPO
from P2.experiments.block_a import BEST_LR_P2
from P2.link_quality.rf_estimator import LinkQualityEstimator
from utils.progress import poll_progress
from utils.result_saver import save_block_results

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ALGO_NAMES = ["GMAPPO", "MAPPO"]
N_SEEDS = 5
N_EPISODES = 1500
N_WINDOWS_PER_EP = 50
SHARED_GAMMA = 0.99
SHARED_LAM = 0.95
SHARED_CLIP_EPS = 0.2
SHARED_ENTROPY_COEFF = 0.02
SHARED_N_EPOCHS = 4
SHARED_BATCH_SIZE = 64


def _build_agent(
    algo: str,
    n_agents: int,
    cfg: EnvConfig,
    estimator: LinkQualityEstimator,
    n_episodes: int,
    device: str,
):
    actor_lr, critic_lr = BEST_LR_P2
    common = {
        "actor_lr": actor_lr,
        "critic_lr": critic_lr,
        "gamma": SHARED_GAMMA,
        "lam": SHARED_LAM,
        "clip_eps": SHARED_CLIP_EPS,
        "entropy_coeff": SHARED_ENTROPY_COEFF,
        "n_epochs": SHARED_N_EPOCHS,
        "batch_size": SHARED_BATCH_SIZE,
        "device": device,
    }
    if algo == "GMAPPO":
        return GMAPPO(n_agents, cfg, estimator, lr_t_max=n_episodes, **common)
    if algo == "MAPPO":
        return MAPPO(n_agents, cfg, estimator, **common)
    raise ValueError(f"Unknown algorithm: {algo}")


def _worker(args):
    import torch

    torch.set_num_threads(1)
    algo, seed, estimator_path, n_episodes, n_windows, device, counter = args
    actor_lr, critic_lr = BEST_LR_P2

    cfg = EnvConfig(N_total=15, eta_ch=1.25, print_diagnostics=False)
    env = MarineIoTEnv(cfg, mode="link_selection", max_steps=n_windows * 20 + 50)
    rng = np.random.default_rng(seed)

    estimator = LinkQualityEstimator()
    if estimator_path and os.path.exists(estimator_path):
        estimator.load(estimator_path)

    env.reset()
    agent = _build_agent(algo, len(env.nodes), cfg, estimator, n_episodes, device)

    records: list[dict[str, Any]] = []
    for ep in range(n_episodes):
        info = agent.train_episode(env, n_windows=n_windows, rng=rng)
        records.append(
            {
                "experiment": "F",
                "algorithm": algo,
                "N_total": cfg.N_total,
                "eta_ch": cfg.eta_ch,
                "actor_lr": actor_lr,
                "critic_lr": critic_lr,
                "gamma": SHARED_GAMMA,
                "lam": SHARED_LAM,
                "clip_eps": SHARED_CLIP_EPS,
                "entropy_coeff": SHARED_ENTROPY_COEFF,
                "n_epochs": SHARED_N_EPOCHS,
                "batch_size": SHARED_BATCH_SIZE,
                "seed": seed,
                "episode": ep,
                "mean_reward": info["mean_reward"],
                "mean_LA": info["mean_LA"],
                "policy_loss": info.get("policy_loss", 0),
                "value_loss": info.get("value_loss", 0),
            }
        )
        if counter is not None:
            counter.value += 1

    env.close()
    return records


def _make_reward_summary(df: pd.DataFrame) -> pd.DataFrame:
    mean_df = (
        df.groupby(["episode", "algorithm"], as_index=False)["mean_reward"]
        .mean()
        .sort_values(["episode", "algorithm"])
    )
    summary = mean_df.pivot(
        index="episode", columns="algorithm", values="mean_reward"
    ).reset_index()
    summary.columns.name = None
    rename = {algo: f"{algo}_reward" for algo in ALGO_NAMES}
    summary = summary.rename(columns=rename)
    ordered_cols = ["episode"] + [f"{algo}_reward" for algo in ALGO_NAMES]
    return summary.loc[:, [c for c in ordered_cols if c in summary.columns]]


def _make_la_summary(df: pd.DataFrame) -> pd.DataFrame:
    mean_df = (
        df.groupby(["episode", "algorithm"], as_index=False)["mean_LA"]
        .mean()
        .sort_values(["episode", "algorithm"])
    )
    summary = mean_df.pivot(
        index="episode", columns="algorithm", values="mean_LA"
    ).reset_index()
    summary.columns.name = None
    rename = {algo: f"{algo}_LA" for algo in ALGO_NAMES}
    summary = summary.rename(columns=rename)
    ordered_cols = ["episode"] + [f"{algo}_LA" for algo in ALGO_NAMES]
    return summary.loc[:, [c for c in ordered_cols if c in summary.columns]]


def run_block_f(
    log_dir: str = "P2/logs",
    estimator: LinkQualityEstimator | None = None,
    estimator_path: str | None = None,
    n_seeds: int = N_SEEDS,
    n_episodes: int = N_EPISODES,
    n_windows: int = N_WINDOWS_PER_EP,
    n_workers: int | None = None,
    device: str = "cpu",
) -> pd.DataFrame:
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
    counter = manager.Value("i", 0)
    work = [
        (algo, seed, estimator_path, n_episodes, n_windows, device, counter)
        for algo in ALGO_NAMES
        for seed in range(n_seeds)
    ]

    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        futures = [pool.submit(_worker, w) for w in work]
        records = poll_progress(
            futures,
            counter,
            len(work) * n_episodes,
            f"Block F ({len(work)} cfgs x {n_episodes} ep)",
            unit="ep",
        )

    df = pd.DataFrame(records)
    reward_summary = _make_reward_summary(df)
    la_summary = _make_la_summary(df)
    save_block_results(
        "P2",
        "F",
        raw_df=df,
        summary_df=reward_summary,
        log_dir=log_dir,
        extra={"la_summary": la_summary},
    )
    return reward_summary


if __name__ == "__main__":
    t0 = time.time()
    run_block_f()
    print(f"\nBlock F completed in {time.time() - t0:.1f}s")
