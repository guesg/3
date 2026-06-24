\
\
\
\
\
\
\
\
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
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

_THIS = os.path.abspath(__file__)
_REF_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_THIS)))
if _REF_ROOT not in sys.path:
    sys.path.insert(0, _REF_ROOT)

from Env.config import EnvConfig
from Env.core_env import MarineIoTEnv
from P3.algorithms.greedy import GreedyAllocator
from utils.progress import poll_progress

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


                                                                           
ETA_VALUES = [0.5, 0.75, 1.0, 1.25, 1.5]
ETA_TYPES = ["eta_B", "eta_F", "eta_S"]
M_TOT_VALUES = [20e6, 40e6, 60e6, 80e6, 100e6]
N_SEEDS = 5
N_EVAL = 200

                                                        
P3F_DIR = os.path.normpath(os.path.join(
    _REF_ROOT, "..", "Re", "Result", "Analyze", "Terminal", "P3F"
))


def _make_cfg_eta(eta_type: str, eta_val: float) -> EnvConfig:
    kw: Dict[str, Any] = {"N_total": 20, "print_diagnostics": False}
    if eta_type == "eta_B":
        kw["eta_B"] = eta_val
    elif eta_type == "eta_F":
        kw["eta_F"] = eta_val
    elif eta_type == "eta_S":
        kw["eta_S"] = eta_val
    return EnvConfig(**kw)


def _worker_bc(args):
    eta_type, eta_val, seed, n_eval, counter = args
    cfg = _make_cfg_eta(eta_type, eta_val)
    env = MarineIoTEnv(cfg, mode="resource_mgmt", max_steps=n_eval * 20 + 100)
    rng = np.random.default_rng(seed)
    n = min(cfg.N_src, cfg.node_counts["buoy"])
    ag = GreedyAllocator(n, cfg)
    r = ag.run_episode(env, n_eval, rng)
    env.close()
    if counter is not None:
        counter.value += 1
    return {
        "eta_type": eta_type, "eta_value": eta_val, "seed": seed,
        "mean_T_total": r["mean_T_total"],
        "mean_E_total": r["mean_E_total"],
        "mean_Gamma": r.get("mean_Gamma", 0.0),
    }


def _worker_d(args):
    m_tot, seed, n_eval, counter = args
    cfg = EnvConfig(N_total=20, M_tot=m_tot, print_diagnostics=False)
    env = MarineIoTEnv(cfg, mode="resource_mgmt", max_steps=n_eval * 20 + 100)
    rng = np.random.default_rng(seed)
    n = min(cfg.N_src, cfg.node_counts["buoy"])
    ag = GreedyAllocator(n, cfg)
    r = ag.run_episode(env, n_eval, rng)
    env.close()
    if counter is not None:
        counter.value += 1
    return {
        "M_tot_Mbit": m_tot / 1e6, "seed": seed,
        "mean_T_total": r["mean_T_total"],
        "mean_E_total": r["mean_E_total"],
        "mean_Gamma": r.get("mean_Gamma", 0.0),
    }


def _patch_xlsx_greedy_column(xlsx_path: str, key_cols: List[str],
                              value_col: str, new_df: pd.DataFrame,
                              new_value_col: str) -> None:
\
\
\
\
\
\
\
\
\
\
       
    if not os.path.isfile(xlsx_path):
        print(f"  [skip] file not found: {xlsx_path}")
        return
    df = pd.read_excel(xlsx_path)
    new_subset = new_df[key_cols + [new_value_col]].copy()
    merged = df.merge(new_subset, on=key_cols, how="left",
                      suffixes=("", "__new"))
    new_full_col = f"{new_value_col}__new"
    if new_full_col not in merged.columns:
        new_full_col = new_value_col
    merged[value_col] = merged[new_full_col].combine_first(merged[value_col])
    if new_full_col != value_col:
        merged = merged.drop(columns=[new_full_col])
    merged = merged[df.columns]
    merged.to_excel(xlsx_path, index=False)
    print(f"  [ok] {os.path.basename(xlsx_path)} ::"
          f" {value_col} replaced for {len(new_subset)} rows")


def rerun_block_bc(n_seeds: int = N_SEEDS, n_eval: int = N_EVAL,
                   n_workers: int | None = None) -> pd.DataFrame:
    if n_workers is None:
        n_workers = min(os.cpu_count() or 1, 16)
    manager = multiprocessing.Manager()
    counter = manager.Value("i", 0)
    work = [(et, ev, s, n_eval, counter)
            for et in ETA_TYPES for ev in ETA_VALUES for s in range(n_seeds)]
    total = len(work)
    print(f"[Block B+C — Greedy only] {total} configs, "
          f"{n_workers} workers, {n_eval} eval windows each")
    with ProcessPoolExecutor(max_workers=n_workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(_worker_bc, w) for w in work]
        records = poll_progress(futures, counter, total,
                                f"Greedy-rerun B+C ({total} cfgs)", unit="cfg")
    return pd.DataFrame(records)


def rerun_block_d(n_seeds: int = N_SEEDS, n_eval: int = N_EVAL,
                  n_workers: int | None = None) -> pd.DataFrame:
    if n_workers is None:
        n_workers = min(os.cpu_count() or 1, 16)
    manager = multiprocessing.Manager()
    counter = manager.Value("i", 0)
    work = [(mt, s, n_eval, counter)
            for mt in M_TOT_VALUES for s in range(n_seeds)]
    total = len(work)
    print(f"[Block D — Greedy only] {total} configs, "
          f"{n_workers} workers, {n_eval} eval windows each")
    with ProcessPoolExecutor(max_workers=n_workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(_worker_d, w) for w in work]
        records = poll_progress(futures, counter, total,
                                f"Greedy-rerun D ({total} cfgs)", unit="cfg")
    return pd.DataFrame(records)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Rerun ONLY the Greedy baseline for P3 B/C/D")
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--eval", type=int, default=N_EVAL)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--blocks", nargs="*", default=["B", "C", "D"],
                        help="B/C share one rerun; specifying B or C is equivalent")
    parser.add_argument("--p3f", default=P3F_DIR,
                        help="Target P3F folder containing the summary xlsx files")
    args = parser.parse_args()

    requested = {b.upper() for b in args.blocks}
    do_bc = bool(requested & {"B", "C"})
    do_d = "D" in requested

    t0 = time.time()
    print(f"Target P3F dir: {args.p3f}")

    if do_bc:
        df_bc = rerun_block_bc(n_seeds=args.seeds, n_eval=args.eval,
                               n_workers=args.workers)
        agg_bc = (df_bc.groupby(["eta_type", "eta_value"])
                       .agg(mean_T=("mean_T_total", "mean"),
                            mean_E=("mean_E_total", "mean"))
                       .reset_index())
        per_eta = {
            "eta_B": "block_b_summary_part1.xlsx",
            "eta_F": "block_b_summary_part2.xlsx",
            "eta_S": "block_b_summary_part3.xlsx",
        }
        for eta_type, fname in per_eta.items():
            sub = agg_bc[agg_bc["eta_type"] == eta_type].copy()
            _patch_xlsx_greedy_column(
                xlsx_path=os.path.join(args.p3f, fname),
                key_cols=["eta_type", "eta_value"],
                value_col="Greedy",
                new_df=sub,
                new_value_col="mean_T",
            )
        per_eta_c = {
            "eta_B": "block_c_summary_part1.xlsx",
            "eta_F": "block_c_summary_part2.xlsx",
            "eta_S": "block_c_summary_part3.xlsx",
        }
        for eta_type, fname in per_eta_c.items():
            sub = agg_bc[agg_bc["eta_type"] == eta_type].copy()
            _patch_xlsx_greedy_column(
                xlsx_path=os.path.join(args.p3f, fname),
                key_cols=["eta_type", "eta_value"],
                value_col="Greedy",
                new_df=sub,
                new_value_col="mean_E",
            )

    if do_d:
        df_d = rerun_block_d(n_seeds=args.seeds, n_eval=args.eval,
                             n_workers=args.workers)
        agg_d = (df_d.groupby("M_tot_Mbit")
                     .agg(mean_T=("mean_T_total", "mean"),
                          mean_E=("mean_E_total", "mean"))
                     .reset_index())
                                                                       
        agg_d["M_tot_Mbit"] = agg_d["M_tot_Mbit"].astype(int)
        d_path = os.path.join(args.p3f, "block_d_summary.xlsx")
        _patch_xlsx_greedy_column(
            xlsx_path=d_path, key_cols=["M_tot_Mbit"],
            value_col="mean_T_Greedy", new_df=agg_d, new_value_col="mean_T",
        )
        _patch_xlsx_greedy_column(
            xlsx_path=d_path, key_cols=["M_tot_Mbit"],
            value_col="mean_E_Greedy", new_df=agg_d, new_value_col="mean_E",
        )

    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
