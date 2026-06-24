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

from P3.experiments.block_a import run_block_a
from P3.experiments.block_b import run_block_bc
from P3.experiments.block_d import run_block_d
from P3.experiments.block_e import run_block_e
from utils.result_saver import get_result_dir


BLOCK_MAP = {"A": None, "B": None, "C": None, "D": None, "E": None}
BLOCK_DESC = {
    "A": "Improved MATD3 LR sweep (reward curve) — Fig 5-3",
    "B": "Average delay under resource scaling — Figs 5-4~5-6",
    "C": "Average energy under resource scaling — Figs 5-7~5-9",
    "D": "Delay + Energy under data-volume variation — Figs 5-10~5-11",
    "E": "Hierarchical replay success-ratio sweep (reward curve) — ablation",
}


def _resolve_device(device_arg: str) -> str:
\
\
                                                                           
    if device_arg == "cuda":
        return "cuda"
    return "cpu"


def main():
    default_log_dir = get_result_dir("P3")

    parser = argparse.ArgumentParser(description="RC3 Resource Management Runner")
    parser.add_argument("--blocks", nargs="*", default=["A", "B", "C", "D", "E"])
    parser.add_argument("--log-dir", default=default_log_dir)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--rl-episodes", type=int, default=None)
    parser.add_argument("--rl-windows", type=int, default=5)
    args = parser.parse_args()

    device = _resolve_device(args.device)
    n_workers = args.workers or min(os.cpu_count() or 1, 48)
    os.makedirs(args.log_dir, exist_ok=True)

    requested = [b.upper() for b in args.blocks]
    blocks = []
    bc_done = False
    for b in requested:
        if b in ("B", "C"):
            if not bc_done:
                blocks.append("BC")
                bc_done = True
        elif b in BLOCK_MAP:
            blocks.append(b)

    if not blocks:
        print("No valid blocks specified."); return

    print("\n" + "=" * 64)
    print("  RC3 — Resource Management Experiment Campaign (Re)")
    print("=" * 64)
    print(f"  Blocks: {', '.join(requested)}")
    print(f"  Device: {device}  Workers: {n_workers}")
    print(f"  Results: {args.log_dir}/")
    print("=" * 64 + "\n")

    total_t0 = time.time()
    for bid in tqdm(blocks, desc="Overall P3", unit="block"):
        if bid == "BC":
            desc = "Blocks B+C — delay + energy under resource scaling"
        else:
            desc = BLOCK_DESC.get(bid, "")
        print(f"\n{'─'*64}\n  {desc}\n{'─'*64}")
        t0 = time.time()

        kw = {"n_workers": n_workers, "device": device}

        if bid == "A":
            if args.quick:
                kw["n_episodes"] = 10; kw["n_windows"] = 3
            if args.rl_episodes:
                kw["n_episodes"] = args.rl_episodes
            kw["n_windows"] = args.rl_windows
            run_block_a(log_dir=args.log_dir, **kw)

        elif bid == "BC":
            if args.quick:
                kw["n_train"] = 10; kw["n_eval"] = 3; kw["n_windows_train"] = 3
            if args.rl_episodes:
                kw["n_train"] = args.rl_episodes
            kw["n_windows_train"] = args.rl_windows
            run_block_bc(log_dir=args.log_dir, **kw)

        elif bid == "D":
            if args.quick:
                kw["n_train"] = 10; kw["n_eval"] = 3; kw["n_windows_train"] = 3
            if args.rl_episodes:
                kw["n_train"] = args.rl_episodes
            kw["n_windows_train"] = args.rl_windows
            run_block_d(log_dir=args.log_dir, **kw)

        elif bid == "E":
            if args.quick:
                kw["n_episodes"] = 10; kw["n_windows"] = 3
            if args.rl_episodes:
                kw["n_episodes"] = args.rl_episodes
            kw["n_windows"] = args.rl_windows
            run_block_e(log_dir=args.log_dir, **kw)

        print(f"  Completed in {time.time() - t0:.1f}s")

    print(f"\n{'='*64}")
    print(f"  All P3 blocks completed in {time.time() - total_t0:.1f}s")
    print(f"{'='*64}")

    try:
        from P3.plotting.plot_results import generate_all_figures
        fig_dir = os.path.join(os.path.dirname(args.log_dir), "figures")
        generate_all_figures(log_dir=args.log_dir, fig_dir=fig_dir)
    except Exception as e:
        print(f"  Plot generation failed: {e}")


if __name__ == "__main__":
    main()
