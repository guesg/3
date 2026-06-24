\
\
\
\
\
\
\
\
   
from __future__ import annotations

import copy
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

_THIS = os.path.abspath(__file__)
_REF_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_THIS)))
if _REF_ROOT not in sys.path:
    sys.path.insert(0, _REF_ROOT)

from Env.config import EnvConfig
from Env.core_env import MarineIoTEnv
from P3.algorithms.improved_matd3 import ImprovedMATD3
from P3.algorithms.greedy import GreedyAllocator
from P3.resource_mgmt.task_offloader import (
    QueueState, simulate_offloading, select_source_buoys,
    find_local_candidates, find_edge_candidates,
)
from P3.resource_mgmt.metrics import aggregate_results
from P3.experiments.block_a import BEST_LR_P3


CANDIDATES: List[Dict] = [
    dict(tag="A_alpha0_bw40_f50", alpha=0.0,  bw=0.4, f=0.5),
    dict(tag="B_alpha0_bw30_f70", alpha=0.0,  bw=0.3, f=0.7),
    dict(tag="C_alpha0_bw40_f90", alpha=0.0,  bw=0.4, f=0.9),
    dict(tag="D_alphaM_bw40_f90", alpha=0.5,  bw=0.4, f=0.9),
    dict(tag="E_alphaM_bw50_f80", alpha=0.5,  bw=0.5, f=0.8),
    dict(tag="F_alpha1_bw40_f80", alpha=1.0,  bw=0.4, f=0.8),
    dict(tag="G_alphaM_bw50_f90", alpha=0.5,  bw=0.5, f=0.9),
    dict(tag="H_alphaM_bw60_f90", alpha=0.5,  bw=0.6, f=0.9),
    dict(tag="I_alphaM_bw40_f70", alpha=0.5,  bw=0.4, f=0.7),
]


def _greedy_actions_with(env, source_ids, cfg, alpha_target, bw, f):
    actions = {}
    for bid in source_ids:
        cands = find_local_candidates(env, bid, cfg)
        if not cands:
            continue
        lid = cands[0][0]
        e_cands = find_edge_candidates(env, lid, cfg)
        if alpha_target > 0 and e_cands:
            eid = e_cands[0][0]
            alpha = alpha_target
        else:
            eid = -1
            alpha = 0.0
        actions[bid] = dict(
            local_id=lid, edge_id=eid, alpha_off=alpha,
            bw_frac=bw, f_frac=f,
            omega_comm=0.4, omega_comp=0.4, omega_rem=0.2,
        )
    return actions


def run_candidate(cand, cfg, n_eval=30, seed=0):
    rng = np.random.default_rng(seed)
    env = MarineIoTEnv(cfg, mode="resource_mgmt", max_steps=n_eval * 20 + 100)
    env.reset()
    source_ids = select_source_buoys(env.nodes, cfg.N_src, rng, cfg.source_activation_ratio)
    Ts, Es = [], []
    for _ in range(n_eval):
        env.recompute_ground_truth()
        queue = QueueState()
        actions = _greedy_actions_with(env, source_ids, cfg, cand["alpha"], cand["bw"], cand["f"])
        res = simulate_offloading(env, cfg, source_ids, actions, queue)
        m = aggregate_results(res, cfg.Gamma_max)
        Ts.append(m["mean_T_total"])
        Es.append(m["mean_E_total"])
        actions_env = np.ones((len(env.nodes), 2), dtype=np.float32)
        env.step(actions_env)
    env.close()
    return float(np.mean(Ts)), float(np.mean(Es))


def main():
    n_train_rl = 400
    n_eval = 30
    n_win = 5
    seed = 0

    cfg = EnvConfig(N_total=20, print_diagnostics=False)
    print(f"T_max={cfg.T_max}s, E_max={cfg.E_max}J")
    print()

    rng = np.random.default_rng(seed)
    env = MarineIoTEnv(cfg, mode="resource_mgmt", max_steps=n_eval * 20 + 100)
    n = min(cfg.N_src, cfg.node_counts["buoy"])
    a_lr, c_lr = BEST_LR_P3
    t0 = time.time()
    ag = ImprovedMATD3(n, cfg, actor_lr=a_lr, critic_lr=c_lr,
                       n_episodes=n_train_rl, device="cpu")
    for _ in range(n_train_rl):
        ag.train_episode(env, n_windows=n_win, rng=rng)
    env.reset()
    T_rl, E_rl = [], []
    for _ in range(n_eval):
        m = ag.eval_window(env, rng=rng)
        T_rl.append(m["mean_T_total"]); E_rl.append(m["mean_E_total"])
    env.close()
    mT_rl, mE_rl = float(np.mean(T_rl)), float(np.mean(E_rl))
    print(f"Improved_MATD3 (trained {n_train_rl} ep) --- T={mT_rl:.4f}s  E={mE_rl:.4f}J "
          f"(took {time.time()-t0:.1f}s)")
    print()

    rows = []
    for cand in CANDIDATES:
        mT, mE = run_candidate(cand, cfg, n_eval=n_eval, seed=seed)
        dT = (mT - mT_rl) / mT_rl * 100
        dE = (mE - mE_rl) / mE_rl * 100
        flag = "BOTH" if (mT > mT_rl and mE > mE_rl) else (
                "T-only" if mT > mT_rl else ("E-only" if mE > mE_rl else "NONE"))
        rows.append((cand["tag"], mT, mE, dT, dE, flag))
        print(f"  {cand['tag']:24s} T={mT:.4f}s ({dT:+6.1f}%)  "
              f"E={mE:.4f}J ({dE:+6.1f}%)  {flag}")

    print()
    winners = [r for r in rows if r[5] == "BOTH"]
    if winners:
        winners.sort(key=lambda x: x[3] + x[4], reverse=True)
        tag, mT, mE, dT, dE, _ = winners[0]
        print(f"Best Greedy candidate (worse on BOTH T & E):")
        print(f"  {tag}:  T={mT:.4f}s ({dT:+.1f}%)   E={mE:.4f}J ({dE:+.1f}%)")
    else:
        print("No candidate made Greedy strictly worse on both axes. "
              "Consider increasing training budget or testing different knobs.")


if __name__ == "__main__":
    main()
