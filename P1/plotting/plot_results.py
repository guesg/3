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
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 13,
    "legend.fontsize": 10, "figure.figsize": (7, 5), "figure.dpi": 150,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.15,
})

MECHANISMS = ["IRND", "Disco", "ALOHA", "U-Connect"]
MECH_MARKERS = {"IRND": "o", "Disco": "s", "ALOHA": "^", "U-Connect": "D"}
MECH_COLORS = {
    "IRND": "#2196F3",
    "Disco": "#FF9800",
    "ALOHA": "#4CAF50",
    "U-Connect": "#9C27B0",
}

ALGO_MARKERS = {"MAPPO": "P", "IPPO": "s", "Greedy": "^", "ACO": "D", "GA": "v"}
ALGO_COLORS = {"MAPPO": "#D32F2F", "IPPO": "#2196F3",
               "Greedy": "#FF9800", "ACO": "#4CAF50", "GA": "#9C27B0"}


def _safe_load(path: str) -> Optional[pd.DataFrame]:
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def plot_fig1(log_dir: str, fig_dir: str):
    df = _safe_load(os.path.join(log_dir, "block_a_summary.csv"))
    if df is None:
        print("  [Fig1] block_a_summary.csv not found, skipping."); return
    fig, ax = plt.subplots()
    for mech in MECHANISMS:
        col_mean = f"{mech}_mean"
        col_std = f"{mech}_std" if f"{mech}_std" in df.columns else None
        if col_mean not in df.columns:
            continue
        sub = df.sort_values("eta_N")
        yerr = sub[col_std] if col_std and col_std in df.columns else None
        ax.errorbar(sub["eta_N"], sub[col_mean], yerr=yerr,
                    marker=MECH_MARKERS[mech], color=MECH_COLORS[mech],
                    label=mech, capsize=3, linewidth=1.5)
    ax.set_xlabel("Noise scale $\\eta_N$")
    ax.set_ylabel("$F1_{topo}$")
    ax.set_title("Mechanism Comparison — Accuracy vs Noise")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(fig_dir, "Fig1_RC1_accuracy_vs_noise.png"))
    plt.close(fig); print("  [Fig1] saved.")


def plot_fig2(log_dir: str, fig_dir: str):
    df = _safe_load(os.path.join(log_dir, "block_b_summary.csv"))
    if df is None:
        print("  [Fig2] block_b_summary.csv not found, skipping."); return
    fig, ax = plt.subplots()
    for mech in MECHANISMS:
        col_mean = f"{mech}_mean"
        col_std = f"{mech}_std" if f"{mech}_std" in df.columns else None
        if col_mean not in df.columns:
            continue
        sub = df.sort_values("N_total")
        yerr = sub[col_std] if col_std and col_std in df.columns else None
        ax.errorbar(sub["N_total"], sub[col_mean], yerr=yerr,
                    marker=MECH_MARKERS[mech], color=MECH_COLORS[mech],
                    label=mech, capsize=3, linewidth=1.5)
    ax.set_xlabel("Total node count $N_{total}$")
    ax.set_ylabel("$F1_{topo}$")
    ax.set_title("Mechanism Comparison — Accuracy vs Node Count")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(fig_dir, "Fig2_RC1_accuracy_vs_nodes.png"))
    plt.close(fig); print("  [Fig2] saved.")


def plot_fig3(log_dir: str, fig_dir: str):
    df = _safe_load(os.path.join(log_dir, "block_c_summary.csv"))
    if df is None:
        print("  [Fig3] block_c_summary.csv not found, skipping."); return
    fig, ax = plt.subplots()
    for lr_label in sorted(df["lr_label"].unique()):
        sub = df[df["lr_label"] == lr_label].sort_values("episode")
        ax.plot(sub["episode"], sub["mean"], label=lr_label, linewidth=1.5)
        if "std" in sub.columns:
            ax.fill_between(sub["episode"],
                            sub["mean"] - sub["std"].fillna(0),
                            sub["mean"] + sub["std"].fillna(0), alpha=0.15)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Mean episodic reward")
    ax.set_title("MAPPO — Reward Curve (Learning Rate Sweep)")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(fig_dir, "Fig3_RC1_reward_lr.png"))
    plt.close(fig); print("  [Fig3] saved.")


def plot_fig4(log_dir: str, fig_dir: str):
    df = _safe_load(os.path.join(log_dir, "block_d_summary.csv"))
    if df is None:
        print("  [Fig4] block_d_summary.csv not found, skipping."); return
    fig, ax = plt.subplots()
    for algo in ["MAPPO", "IPPO", "Greedy", "ACO", "GA"]:
        col_mean = f"{algo}_mean"
        col_std = f"{algo}_std" if f"{algo}_std" in df.columns else None
        if col_mean not in df.columns:
            continue
        sub = df.sort_values("eta_N")
        yerr = sub[col_std] if col_std and col_std in df.columns else None
        ax.errorbar(sub["eta_N"], sub[col_mean], yerr=yerr,
                    marker=ALGO_MARKERS.get(algo, "o"),
                    color=ALGO_COLORS.get(algo, "gray"),
                    label=algo, capsize=3, linewidth=1.5)
    ax.set_xlabel("Noise scale $\\eta_N$")
    ax.set_ylabel("Total $E_{ND}$ (J)")
    ax.set_title("Algorithm Comparison — Energy vs Noise")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(fig_dir, "Fig4_RC1_energy_vs_noise.png"))
    plt.close(fig); print("  [Fig4] saved.")


def plot_fig5(log_dir: str, fig_dir: str):
    df = _safe_load(os.path.join(log_dir, "block_e_summary.csv"))
    if df is None:
        print("  [Fig5] block_e_summary.csv not found, skipping."); return
    fig, ax = plt.subplots()
    for algo in ["MAPPO", "IPPO", "Greedy", "ACO", "GA"]:
        col_mean = f"{algo}_mean"
        col_std = f"{algo}_std" if f"{algo}_std" in df.columns else None
        if col_mean not in df.columns:
            continue
        sub = df.sort_values("N_total")
        yerr = sub[col_std] if col_std and col_std in df.columns else None
        ax.errorbar(sub["N_total"], sub[col_mean], yerr=yerr,
                    marker=ALGO_MARKERS.get(algo, "o"),
                    color=ALGO_COLORS.get(algo, "gray"),
                    label=algo, capsize=3, linewidth=1.5)
    ax.set_xlabel("Total node count $N_{total}$")
    ax.set_ylabel("Total $E_{ND}$ (J)")
    ax.set_title("Algorithm Comparison — Energy vs Node Count")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(fig_dir, "Fig5_RC1_energy_vs_nodes.png"))
    plt.close(fig); print("  [Fig5] saved.")


def generate_all_figures(log_dir: str = "P1/logs", fig_dir: str = "P1/figures"):
    os.makedirs(fig_dir, exist_ok=True)
    print("\nGenerating Research Content 1 figures...")
    plot_fig1(log_dir, fig_dir)
    plot_fig2(log_dir, fig_dir)
    plot_fig3(log_dir, fig_dir)
    plot_fig4(log_dir, fig_dir)
    plot_fig5(log_dir, fig_dir)
    print("Done.\n")


if __name__ == "__main__":
    generate_all_figures()
