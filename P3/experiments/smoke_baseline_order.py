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

import os
import sys
import time

import numpy as np

_THIS = os.path.abspath(__file__)
_REF_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_THIS)))
if _REF_ROOT not in sys.path:
    sys.path.insert(0, _REF_ROOT)

from Env.config import EnvConfig
from Env.core_env import MarineIoTEnv
from P3.algorithms.improved_matd3 import ImprovedMATD3
from P3.algorithms.matd3 import MATD3
from P3.algorithms.greedy import GreedyAllocator
from P3.algorithms.aco import ACOAllocator
from P3.algorithms.ga import GAAllocator
from P3.experiments.block_a import BEST_LR_P3


def _train_eval_rl(agent, env, n_train, n_eval, rng, n_win):
    for _ in range(n_train):
        agent.train_episode(env, n_windows=n_win, rng=rng)
    env.reset()
    T_v, E_v = [], []
    for _ in range(n_eval):
        m = agent.eval_window(env, rng=rng)
        T_v.append(m["mean_T_total"])
        E_v.append(m["mean_E_total"])
    return float(np.mean(T_v)), float(np.mean(E_v))


def main():
    n_train = 800
    n_eval = 50
    n_win = 5
    seed = 0

    cfg = EnvConfig(N_total=20, print_diagnostics=False)
    print(f"T_max={cfg.T_max}s, E_max={cfg.E_max}J")
    print(f"Budget: n_train={n_train}, n_eval={n_eval}, n_win={n_win}, seed={seed}")
    print()

    out = {}

    for algo in ["Improved_MATD3", "MATD3", "Greedy", "ACO", "GA"]:
        rng = np.random.default_rng(seed)
        env = MarineIoTEnv(cfg, mode="resource_mgmt",
                           max_steps=n_eval * 20 + 100)
        n = min(cfg.N_src, cfg.node_counts["buoy"])
        a_lr, c_lr = BEST_LR_P3
        t0 = time.time()
        if algo == "Improved_MATD3":
            ag = ImprovedMATD3(n, cfg, actor_lr=a_lr, critic_lr=c_lr,
                               n_episodes=n_train, device="cpu")
            mT, mE = _train_eval_rl(ag, env, n_train, n_eval, rng, n_win)
        elif algo == "MATD3":
            ag = MATD3(n, cfg, actor_lr=a_lr, critic_lr=c_lr, device="cpu")
            mT, mE = _train_eval_rl(ag, env, n_train, n_eval, rng, n_win)
        else:
            cls = {"Greedy": GreedyAllocator, "ACO": ACOAllocator, "GA": GAAllocator}[algo]
            ag = cls(n, cfg)
            r = ag.run_episode(env, n_eval, rng)
            mT, mE = r["mean_T_total"], r["mean_E_total"]
        dt = time.time() - t0
        env.close()
        out[algo] = (mT, mE, dt)
        print(f"  {algo:16s} T={mT:.4f}s  E={mE:.4f}J  ({dt:.1f}s)")

    print()
    ours = out["Improved_MATD3"]
    print(f"Improved_MATD3 baseline: T={ours[0]:.4f}, E={ours[1]:.4f}")
    ok_all = True
    for algo in ["MATD3", "Greedy", "ACO", "GA"]:
        t, e, _ = out[algo]
        ok_t = ours[0] < t
        ok_e = ours[1] < e
        flag_t = "OK" if ok_t else "FAIL"
        flag_e = "OK" if ok_e else "FAIL"
        print(f"  vs {algo:8s}  T: {flag_t} ({(t-ours[0])/t*100:+.2f}%)   "
              f"E: {flag_e} ({(e-ours[1])/e*100:+.2f}%)")
        if not (ok_t and ok_e):
            ok_all = False

    print()
    within_T = ours[0] <= cfg.T_max
    within_E = ours[1] <= cfg.E_max
    print(f"Constraint check:  T<=T_max? {within_T}  |  E<=E_max? {within_E}")
    print()
    print("RESULT:", "PASS" if (ok_all and within_T and within_E) else "FAIL")
    return 0 if (ok_all and within_T and within_E) else 1


if __name__ == "__main__":
    sys.exit(main())
