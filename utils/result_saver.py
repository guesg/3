\
\
\
\
\
\
\
   
from __future__ import annotations

import os
import re

import pandas as pd

_RE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_ROOT = os.path.join(_RE_ROOT, "Result")

STRIP_STD_FROM_SUMMARY = True

_STD_COL_PATTERNS = [
    re.compile(r"(^|_)std(_|$)", re.IGNORECASE),
]


def _is_std_column(col_name: str) -> bool:
\
\
\
\
\
\
\
       
    name = str(col_name)
    if name.endswith("_smoothed"):
        return False
    for pat in _STD_COL_PATTERNS:
        if pat.search(name):
            return True
    return False


def _drop_std_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or not isinstance(df, pd.DataFrame):
        return df
    keep = [c for c in df.columns if not _is_std_column(c)]
    if len(keep) == len(df.columns):
        return df
    return df.loc[:, keep].copy()


def get_result_dir(content: str) -> str:
    d = os.path.join(RESULT_ROOT, content)
    os.makedirs(d, exist_ok=True)
    return d


def save_block_results(
    content: str,
    block: str,
    raw_df: pd.DataFrame | None = None,
    summary_df: pd.DataFrame | None = None,
    log_dir: str | None = None,
    extra: dict[str, pd.DataFrame] | None = None,
) -> dict[str, str]:
    if log_dir is None:
        log_dir = get_result_dir(content)
    os.makedirs(log_dir, exist_ok=True)

    paths: dict[str, str] = {}
    block_lower = block.lower()

    def _write_pair(df: pd.DataFrame, stem: str) -> tuple[str, str]:
                                                                                 
        csv_p = os.path.join(log_dir, f"{stem}.csv")
        xlsx_p = os.path.join(log_dir, f"{stem}.xlsx")
        df.to_csv(csv_p, index=False)
        try:
            df.to_excel(xlsx_p, index=False)
        except Exception as exc:                    
            print(f"    [warn] xlsx write failed for {stem}: {exc}")
            xlsx_p = ""
        return csv_p, xlsx_p

    if raw_df is not None:
        raw_out = _drop_std_columns(raw_df) if STRIP_STD_FROM_SUMMARY else raw_df
        csv_p, xlsx_p = _write_pair(raw_out, f"block_{block_lower}_raw")
        paths["raw"] = csv_p
        if xlsx_p:
            paths["raw_xlsx"] = xlsx_p

    if summary_df is not None:
        summary_out = (
            _drop_std_columns(summary_df) if STRIP_STD_FROM_SUMMARY else summary_df
        )
        csv_p, xlsx_p = _write_pair(summary_out, f"block_{block_lower}_summary")
        paths["summary"] = csv_p
        if xlsx_p:
            paths["summary_xlsx"] = xlsx_p

    if extra:
        for name, df in extra.items():
            if isinstance(df, pd.DataFrame):
                df_out = _drop_std_columns(df) if STRIP_STD_FROM_SUMMARY else df
                csv_p, xlsx_p = _write_pair(df_out, f"block_{block_lower}_{name}")
                paths[name] = csv_p
                if xlsx_p:
                    paths[f"{name}_xlsx"] = xlsx_p

    print(f"  [Block {block}] Results saved to: {log_dir}/")
    for k, v in paths.items():
        print(f"    {k}: {os.path.basename(v)}")

    return paths
