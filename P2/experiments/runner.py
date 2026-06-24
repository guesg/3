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

import argparse
import os
import sys
import time

from tqdm import tqdm

_THIS = os.path.abspath(__file__)
_RE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_THIS)))

if _RE_ROOT not in sys.path:
    sys.path.insert(0, _RE_ROOT)

from P2.experiments.block_p import run_block_p
from P2.experiments.block_a import run_block_a
from P2.experiments.block_b import run_block_b
from P2.experiments.block_c import run_block_c
from P2.experiments.block_d import run_block_d
from P2.experiments.block_e import run_block_e
from P2.experiments.block_f import run_block_f
from P2.link_quality.rf_estimator import LinkQualityEstimator
from utils.result_saver import get_result_dir


BLOCK_MAP = {"P": None, "A": run_block_a, "B": run_block_b,
             "C": run_block_c, "D": run_block_d, "E": run_block_e,
             "F": run_block_f}
BLOCK_DESC = {
    "P": "Offline RF estimator training",
    "A": "GMAPPO LR pair sweep (reward curve) — Fig 4-3",
    "B": "Algorithm comparison vs N_total (LA) — Fig 4-4",
    "C": "Algorithm comparison vs eta_ch (LA) — Fig 4-5",
    "D": "Algorithm comparison vs w_Q:w_S (LA/Q/S) — Fig 4-6",
    "E": "GMAPPO discount-factor sweep (reward convergence)",
    "F": "GMAPPO ablation vs MAPPO (reward convergence)",
}


def _resolve_device(device_arg: str) -> str:
\
\
                                                                           
    if device_arg == "cuda":
        return "cuda"
    return "cpu"


def _load_estimator(log_dir: str) -> LinkQualityEstimator:
    est = LinkQualityEstimator()
    mp = os.path.join(log_dir, "rf_estimator.pkl")
    if os.path.exists(mp):
        est.load(mp)
        print(f"  Loaded RF estimator from {mp}")
    else:
        print("  WARNING: No RF estimator found. Run Block P first.")
    return est


def main():
    default_log_dir = get_result_dir("P2")

    parser = argparse.ArgumentParser(description="RC2 Link Selection Runner")
    parser.add_argument("--blocks", nargs="*", default=["P", "A", "B", "C", "D", "E", "F"])
    parser.add_argument("--log-dir", default=default_log_dir)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--rl-episodes", type=int, default=None)
    parser.add_argument("--rl-windows", type=int, default=20)
    args = parser.parse_args()

    device = _resolve_device(args.device)
    n_workers = args.workers or min(os.cpu_count() or 1, 48)
    os.makedirs(args.log_dir, exist_ok=True)

    blocks = [b.upper() for b in args.blocks if b.upper() in BLOCK_MAP]
    if not blocks:
        print("No valid blocks specified."); return

    print("\n" + "=" * 64)
    print("  RC2 — Link Selection Experiment Campaign (Re)")
    print("=" * 64)
    print(f"  Blocks: {', '.join(blocks)}")
    print(f"  Device: {device}  Workers: {n_workers}")
    print(f"  Results: {args.log_dir}/")
    print("=" * 64 + "\n")

    total_t0 = time.time()
    estimator = None
    est_path = os.path.join(args.log_dir, "rf_estimator.pkl")

    for bid in tqdm(blocks, desc="Overall P2", unit="block"):
        print(f"\n{'─'*64}\n  Block {bid} — {BLOCK_DESC.get(bid, '')}\n{'─'*64}")
        t0 = time.time()

        if bid == "P":
            kw = {}
            if args.quick:
                kw["n_probe"] = 2000; kw["n_steps"] = 100
            result = run_block_p(log_dir=args.log_dir, **kw)
            estimator = result["estimator"]

        elif bid in {"A", "E", "F"}:
            if estimator is None:
                estimator = _load_estimator(args.log_dir)
            kw = {"estimator": estimator, "estimator_path": est_path,
                  "device": device, "n_workers": n_workers}
            if args.quick:
                kw["n_episodes"] = 10; kw["n_windows"] = 3
            if args.rl_episodes:
                kw["n_episodes"] = args.rl_episodes
            kw["n_windows"] = args.rl_windows
            BLOCK_MAP[bid](log_dir=args.log_dir, **kw)

        else:
            if estimator is None:
                estimator = _load_estimator(args.log_dir)
            kw = {"device": device, "n_workers": n_workers}
            if bid != "D":
                kw["estimator"] = estimator
            kw["estimator_path"] = est_path
            if args.quick:
                kw["n_train"] = 10; kw["n_windows_train"] = 3
            if args.rl_episodes:
                kw["n_train"] = args.rl_episodes
            kw["n_windows_train"] = args.rl_windows
            BLOCK_MAP[bid](log_dir=args.log_dir, **kw)

        print(f"  Block {bid} completed in {time.time() - t0:.1f}s")

    print(f"\n{'='*64}")
    print(f"  All P2 blocks completed in {time.time() - total_t0:.1f}s")
    print(f"{'='*64}")

    try:
        from P2.plotting.plot_results import generate_all_figures
        fig_dir = os.path.join(os.path.dirname(args.log_dir), "figures")
        generate_all_figures(log_dir=args.log_dir, fig_dir=fig_dir)
    except Exception as e:
        print(f"  Plot generation failed: {e}")


if __name__ == "__main__":
    main()
