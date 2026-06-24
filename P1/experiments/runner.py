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

from P1.experiments.block_a import run_block_a
from P1.experiments.block_b import run_block_b
from P1.experiments.block_c import run_block_c
from P1.experiments.block_d import run_block_d
from P1.experiments.block_e import run_block_e
from utils.result_saver import get_result_dir


BLOCK_MAP = {
    "A": run_block_a,
    "B": run_block_b,
    "C": run_block_c,
    "D": run_block_d,
    "E": run_block_e,
}

BLOCK_DESC = {
    "A": "Mechanism comparison vs noise (F1_topo) — Fig 3-3",
    "B": "Mechanism comparison vs node count (F1_topo) — Fig 3-4",
    "C": "MAPPO LR pair sweep (reward curve) — Fig 3-5",
    "D": "Algorithm comparison vs noise (total E_ND) — Fig 3-6",
    "E": "Algorithm comparison vs node count (total E_ND) — Fig 3-7",
}


def _resolve_device(device_arg: str) -> str:
\
\
                                                                           
    if device_arg == "cuda":
        return "cuda"
    return "cpu"


def main():
    default_log_dir = get_result_dir("P1")

    parser = argparse.ArgumentParser(description="RC1 IRND Experiment Runner")
    parser.add_argument("--blocks", nargs="*", default=list(BLOCK_MAP.keys()))
    parser.add_argument("--log-dir", default=default_log_dir)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--rl-episodes", type=int, default=None)
    parser.add_argument("--rl-windows", type=int, default=10)
    args = parser.parse_args()

    device = _resolve_device(args.device)
    n_workers = args.workers or min(os.cpu_count() or 1, 48)
    os.makedirs(args.log_dir, exist_ok=True)

    blocks = [b.upper() for b in args.blocks if b.upper() in BLOCK_MAP]
    if not blocks:
        print("No valid blocks specified."); return

    print("\n" + "=" * 64)
    print("  RC1 — IRND Experiment Campaign (Re)")
    print("=" * 64)
    print(f"  Blocks: {', '.join(blocks)}")
    print(f"  Device: {device}  Workers: {n_workers}")
    print(f"  Results: {args.log_dir}/")
    print("=" * 64 + "\n")

    total_t0 = time.time()
    for bid in tqdm(blocks, desc="Overall P1", unit="block"):
        print(f"\n{'─'*64}\n  Block {bid} — {BLOCK_DESC.get(bid, '')}\n{'─'*64}")
        t0 = time.time()
        kw = {"log_dir": args.log_dir, "n_workers": n_workers}

        if bid in ("A", "B"):
            BLOCK_MAP[bid](**kw)
        elif bid == "C":
            kw["device"] = device
            if args.quick:
                kw["n_episodes"] = 20; kw["n_windows"] = 3
            if args.rl_episodes:
                kw["n_episodes"] = args.rl_episodes
            kw["n_windows"] = args.rl_windows
            BLOCK_MAP[bid](**kw)
        else:
            kw["device"] = device
            if args.quick:
                kw["n_train"] = 20; kw["n_windows_train"] = 3
            if args.rl_episodes:
                kw["n_train"] = args.rl_episodes
            kw["n_windows_train"] = args.rl_windows
            BLOCK_MAP[bid](**kw)

        print(f"  Block {bid} completed in {time.time() - t0:.1f}s")

    print(f"\n{'='*64}")
    print(f"  All P1 blocks completed in {time.time() - total_t0:.1f}s")
    print(f"{'='*64}")

    try:
        from P1.plotting.plot_results import generate_all_figures
        fig_dir = os.path.join(os.path.dirname(args.log_dir), "figures")
        generate_all_figures(log_dir=args.log_dir, fig_dir=fig_dir)
    except Exception as e:
        print(f"  Plot generation failed: {e}")


if __name__ == "__main__":
    main()
