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
from P2.experiments.block_a import BEST_LR_P2
from P2.link_quality.rf_estimator import LinkQualityEstimator
from utils.progress import poll_progress
from utils.result_saver import save_block_results

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

GAMMA_VALUES = [0.90, 0.95, 0.97, 0.99, 0.995]
N_SEEDS = 5
N_EPISODES = 1500
N_WINDOWS_PER_EP = 50


def _gamma_label(gamma: float) -> str:
    return f"gamma_{gamma:.3f}".rstrip("0").rstrip(".")


def _worker(args):
    import torch

    torch.set_num_threads(1)
    gamma, seed, estimator_path, n_episodes, n_windows, device, counter = args
    actor_lr, critic_lr = BEST_LR_P2

    cfg = EnvConfig(N_total=15, eta_ch=1.25, print_diagnostics=False)
    env = MarineIoTEnv(cfg, mode="link_selection", max_steps=n_windows * 20 + 50)
    rng = np.random.default_rng(seed)

    estimator = LinkQualityEstimator()
    if estimator_path and os.path.exists(estimator_path):
        estimator.load(estimator_path)

    env.reset()
    agent = GMAPPO(
        len(env.nodes),
        cfg,
        estimator,
        actor_lr=actor_lr,
        critic_lr=critic_lr,
        gamma=gamma,
        lr_t_max=n_episodes,
        device=device,
    )

    records: list[dict[str, Any]] = []
    label = _gamma_label(gamma)
    for ep in range(n_episodes):
        info = agent.train_episode(env, n_windows=n_windows, rng=rng)
        records.append(
            {
                "experiment": "E",
                "gamma_label": label,
                "gamma": gamma,
                "N_total": cfg.N_total,
                "eta_ch": cfg.eta_ch,
                "actor_lr": actor_lr,
                "critic_lr": critic_lr,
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
        df.groupby(["episode", "gamma_label"], as_index=False)["mean_reward"]
        .mean()
        .sort_values(["episode", "gamma_label"])
    )
    summary = mean_df.pivot(
        index="episode", columns="gamma_label", values="mean_reward"
    ).reset_index()
    summary.columns.name = None
    ordered_cols = ["episode"] + [_gamma_label(g) for g in GAMMA_VALUES]
    return summary.loc[:, [c for c in ordered_cols if c in summary.columns]]


def _make_la_summary(df: pd.DataFrame) -> pd.DataFrame:
    mean_df = (
        df.groupby(["episode", "gamma_label"], as_index=False)["mean_LA"]
        .mean()
        .sort_values(["episode", "gamma_label"])
    )
    summary = mean_df.pivot(
        index="episode", columns="gamma_label", values="mean_LA"
    ).reset_index()
    summary.columns.name = None
    ordered_cols = ["episode"] + [_gamma_label(g) for g in GAMMA_VALUES]
    return summary.loc[:, [c for c in ordered_cols if c in summary.columns]]


def run_block_e(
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
        (gamma, seed, estimator_path, n_episodes, n_windows, device, counter)
        for gamma in GAMMA_VALUES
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
            f"Block E ({len(work)} cfgs x {n_episodes} ep)",
            unit="ep",
        )

    df = pd.DataFrame(records)
    reward_summary = _make_reward_summary(df)
    la_summary = _make_la_summary(df)
    save_block_results(
        "P2",
        "E",
        raw_df=df,
        summary_df=reward_summary,
        log_dir=log_dir,
        extra={"la_summary": la_summary},
    )
    return reward_summary


if __name__ == "__main__":
    t0 = time.time()
    run_block_e()
    print(f"\nBlock E completed in {time.time() - t0:.1f}s")
