                                                                  
from __future__ import annotations

import time

from tqdm import tqdm


def poll_progress(futures, counter, total: int, desc: str,
                  poll_interval: float = 0.5, unit: str = "step"):
    pbar = tqdm(total=total, desc=desc, unit=unit,
                leave=True, dynamic_ncols=True, smoothing=0.1,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]")
    while not all(f.done() for f in futures):
        pbar.n = min(counter.value, total)
        pbar.refresh()
        time.sleep(poll_interval)
    pbar.n = total
    pbar.refresh()
    pbar.close()

    results = []
    for f in futures:
        res = f.result()
        if isinstance(res, list):
            results.extend(res)
        else:
            results.append(res)
    return results
