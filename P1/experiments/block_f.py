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
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from Env.config import EnvConfig
from Env.core_env import MarineIoTEnv
from Env.nodes import BaseNode
from Env.phy import compute_phy_matrices
from P1.protocols.irnd import IRNDProtocol, EncounterEntry
from utils.progress import poll_progress
from utils.result_saver import save_block_results

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

                                                                               
                                                            
                                                                               
ETA_N_VALUES = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
N_TOTAL_VALUES = [20, 35, 50, 65, 80]
N_SEEDS = 5
N_WINDOWS = 50

                                 
VARIANTS: Dict[str, Tuple[bool, bool, bool]] = {
    "Full":   (True,  True,  True),
    "NoCFAR": (False, True,  True),
    "NoSIC":  (True,  False, True),
    "NoMem":  (True,  True,  False),
}

                                                             
                                                  
                                 
                                     
                                           
                                       
                          
                                                      
                                  
                                    
                                          
                                         
                               
GAMMA_MEM = 0.99
TAU_COMMIT = 0.30


                                                                               
                                                  
                                                                               

class AblatedIRND(IRNDProtocol):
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
\
\
\
\
\
\
\
\
       

    def __init__(
        self,
        cfg: EnvConfig,
        use_cfar: bool = True,
        use_sic: bool = True,
        use_memory: bool = True,
        tau_commit: float = TAU_COMMIT,
        gamma_mem: float = GAMMA_MEM,
    ):
        super().__init__(cfg)
        self.use_cfar = use_cfar
        self.use_sic = use_sic
        self.use_memory = use_memory
        self.tau_commit = tau_commit
        self.gamma_mem = gamma_mem

                                                                       
                                   
                                                                       
    def init_window(self, nodes: List[BaseNode]):
        first_window = len(self.states) == 0
        if first_window:
            super().init_window(nodes)
            return

                                                    
        for node in nodes:
            st = self.states.get(node.node_id)
            if st is None:
                                                
                from P1.protocols.irnd import IRNDNodeState
                st = IRNDNodeState(node_id=node.node_id)
                type_root = {"satellite": 0, "uav": 1, "ship": 2,
                             "buoy": 3, "land": 4}
                st.beacon_root = type_root.get(node.node_type, 0) * 100
                st.beacon_shift = node.node_id
                self.states[node.node_id] = st
            else:
                st.lnt = set()
                st.tx_slots = 0
                st.rx_slots = 0
                st.sleep_slots = 0
                st.decode_slots = 0
                st.sic_iterations = 0
                st.collisions = 0
        self._slot_idx = 0

                                                                       
               
                                                                       
    def run_slot(
        self,
        nodes: List[BaseNode],
        cfg: EnvConfig,
        rng: np.random.Generator,
        actions: Optional[np.ndarray] = None,
    ) -> Dict:
        n = len(nodes)
        self._slot_idx += 1

        tx_set: List[int] = []
        rx_set: List[int] = []
        sleep_set: List[int] = []
        tx_fracs = np.ones(n, dtype=np.float64)

                                            
        for i, node in enumerate(nodes):
            st = self.states[node.node_id]
            if actions is not None and i < actions.shape[0]:
                listen_prob = float(actions[i, 0])
                tx_frac = float(actions[i, 1])
            else:
                listen_prob = 0.9
                tx_frac = 1.0

            roll = rng.random()
            if roll < listen_prob:
                rx_set.append(node.node_id)
                st.rx_slots += 1
            elif roll < listen_prob + tx_frac * (1 - listen_prob):
                tx_set.append(node.node_id)
                st.tx_slots += 1
                tx_fracs[i] = tx_frac
                node.tx_power = cfg.tx_power_w(node.node_type) * tx_frac
            else:
                sleep_set.append(node.node_id)
                st.sleep_slots += 1
                node.tx_power = 0.0

        for node in nodes:
            if node.node_id not in tx_set:
                node.tx_power = 0.0

        detections: Dict[int, List[int]] = {nid: [] for nid in rx_set}

                                   
        if tx_set and rx_set:
            m = compute_phy_matrices(nodes, cfg, rng)
            id_to_idx = {int(nid): idx for idx, nid in enumerate(m.node_ids)}

            for rx_id in rx_set:
                ri = id_to_idx.get(rx_id)
                if ri is None:
                    continue
                st = self.states[rx_id]
                n_env = float(m.N_env[ri])

                rx_powers: List[Tuple[int, float]] = []
                for tx_id in tx_set:
                    if tx_id == rx_id:
                        continue
                    ti = id_to_idx.get(tx_id)
                    if ti is None:
                        continue
                    rx_powers.append((tx_id, float(m.P_sig[ti, ri])))

                if not rx_powers:
                    continue

                rx_powers.sort(key=lambda x: x[1], reverse=True)
                powers = np.array([p for _, p in rx_powers])
                ids_list = [tid for tid, _ in rx_powers]
                n_tx = len(powers)
                cancelled_mask = np.zeros(n_tx, dtype=bool)

                             
                k_eff = cfg.K_max + 1 if self.use_sic else 1

                for sic_iter in range(k_eff):
                    for k in range(n_tx):
                        if cancelled_mask[k]:
                            continue
                        p_sig = powers[k]
                        active_mask = ~cancelled_mask.copy()
                        active_mask[k] = False
                        i_others = float(powers[active_mask].sum())
                                                         
                        if self.use_sic:
                            i_residual = cfg.beta_SIC * float(
                                powers[cancelled_mask].sum()
                            )
                        else:
                            i_residual = float(powers[cancelled_mask].sum())
                        i_total = i_others + i_residual + n_env

                        sinr_post = p_sig / max(i_total, 1e-30)

                                      
                        if self.use_cfar:
                            cfar_ok = p_sig > self.alpha_cfar * n_env
                        else:
                            cfar_ok = True              

                        if cfar_ok and sinr_post >= cfg.gamma_link_linear:
                            detections[rx_id].append(ids_list[k])
                            cancelled_mask[k] = True
                            st.decode_slots += 1
                            break

                    st.sic_iterations += 1
                    if sic_iter > 0 and cancelled_mask.all():
                        break

                st.collisions += max(0, n_tx - len(detections[rx_id]))

                                                             
        node_map = {nd.node_id: nd for nd in nodes}
        for rx_id, detected_ids in detections.items():
            st = self.states[rx_id]
            for tx_id in detected_ids:
                st.lnt.add(tx_id)
                tx_node = node_map[tx_id]
                st.memory[tx_id] = EncounterEntry(
                    node_id=tx_id,
                    node_type=tx_node.node_type,
                    last_position=tx_node.position.copy(),
                    last_velocity=tx_node.velocity.copy(),
                    confidence=1.0,
                    recency=0,
                )

                                      
                                                        
        for nid, st in self.states.items():
            det_this_slot = detections.get(nid, [])
            for mid, entry in st.memory.items():
                if mid not in det_this_slot:
                    entry.confidence *= self.gamma_mem
                    entry.recency += 1

        return {
            "detections": detections,
            "tx_set": tx_set,
            "rx_set": rx_set,
            "sleep_set": sleep_set,
        }

                                                                       
                                 
                                                                       
    def build_discovered_topology(self, n_nodes: int) -> np.ndarray:
        adj = np.zeros((n_nodes, n_nodes), dtype=bool)
        for nid, st in self.states.items():
            if not (0 <= nid < n_nodes):
                continue
            augmented: set = set(st.lnt)
            if self.use_memory:
                                                          
                for mid, entry in st.memory.items():
                    if entry.confidence >= self.tau_commit:
                        augmented.add(mid)
            for nbr in augmented:
                if 0 <= nbr < n_nodes:
                    adj[nid, nbr] = True
                    adj[nbr, nid] = True
        return adj


                                                                               
                                    
                                                                               

def _run_single(args):
\
\
\
       
    import torch
    torch.set_num_threads(1)

    exp_tag, setting_key, setting_val, seed, n_windows, counter = args

    if setting_key == "eta_N":
        cfg = EnvConfig(N_total=50, eta_N=float(setting_val),
                        print_diagnostics=False)
    else:
        cfg = EnvConfig(N_total=int(setting_val), eta_N=1.0,
                        print_diagnostics=False)

    env = MarineIoTEnv(cfg, mode="discovery",
                       max_steps=n_windows * cfg.N_slot)

    records = []
    for variant_name, (u_cfar, u_sic, u_mem) in VARIANTS.items():
                                                       
        rng = np.random.default_rng(seed)
        obs, info = env.reset(seed=seed)
        nodes = env.nodes
        n = len(nodes)

        proto = AblatedIRND(
            cfg,
            use_cfar=u_cfar,
            use_sic=u_sic,
            use_memory=u_mem,
        )

        f1_values = []
        for w in range(n_windows):
            env.recompute_ground_truth()
            result = proto.run_window(nodes, cfg, rng)
            env.set_discovered_topology(result["disc_adj"])
            gt = env.get_ground_truth_topology()
            f1, *_ = proto.compute_f1(gt, n)
            f1_values.append(f1)
            actions = np.ones((n, 2), dtype=np.float32)
            obs, _, term, trunc, _ = env.step(actions)
            if term or trunc:
                obs, _ = env.reset(seed=seed)
            if counter is not None:
                counter.value += 1

        records.append({
            "experiment": exp_tag,
            setting_key: setting_val,
            "seed": seed,
            "variant": variant_name,
            "use_cfar": u_cfar,
            "use_sic": u_sic,
            "use_memory": u_mem,
            "mean_f1_topo": float(np.mean(f1_values)),
        })

    env.close()
    return records


                                                                               
                  
                                                                               

def run_block_f(
    log_dir: str = "P1/logs",
    n_seeds: int = N_SEEDS,
    n_windows: int = N_WINDOWS,
    n_workers: int = None,
):
    os.makedirs(log_dir, exist_ok=True)
    if n_workers is None:
        n_workers = min(os.cpu_count() or 1, 48)

    manager = multiprocessing.Manager()
    counter = manager.Value("i", 0)

    args_list = []
    for eta_n in ETA_N_VALUES:
        for seed in range(n_seeds):
            args_list.append(("F1", "eta_N", float(eta_n), seed,
                              n_windows, counter))
    for n_total in N_TOTAL_VALUES:
        for seed in range(n_seeds):
            args_list.append(("F2", "N_total", int(n_total), seed,
                              n_windows, counter))

    total_steps = len(args_list) * len(VARIANTS) * n_windows

    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        futures = [pool.submit(_run_single, a) for a in args_list]
        all_records = poll_progress(
            futures, counter, total_steps,
            f"Block F ({len(args_list)} cfgs × {len(VARIANTS)} variants)",
            unit="win",
        )

    df = pd.DataFrame(all_records)

                             
    df_f1 = df[df["experiment"] == "F1"].copy()
    pivot_f1 = df_f1.pivot_table(
        index="eta_N", columns="variant",
        values="mean_f1_topo", aggfunc="mean",
    )
    pivot_f1.columns = [f"{var}_mean" for var in pivot_f1.columns]
    pivot_f1 = pivot_f1.reset_index()

                                 
    df_f2 = df[df["experiment"] == "F2"].copy()
    pivot_f2 = df_f2.pivot_table(
        index="N_total", columns="variant",
        values="mean_f1_topo", aggfunc="mean",
    )
    pivot_f2.columns = [f"{var}_mean" for var in pivot_f2.columns]
    pivot_f2 = pivot_f2.reset_index()

                                                     
    contrib_rows = []
    for df_x, key in [(df_f1, "eta_N"), (df_f2, "N_total")]:
        if df_x.empty:
            continue
        means = df_x.groupby([key, "variant"])["mean_f1_topo"].mean().unstack()
        for setting_val in means.index:
            row = {"sweep": key, "value": setting_val}
            full = means.loc[setting_val, "Full"]
            for variant in ("NoCFAR", "NoSIC", "NoMem"):
                if variant in means.columns:
                    row[f"delta_{variant}"] = float(
                        full - means.loc[setting_val, variant]
                    )
            contrib_rows.append(row)
    contrib_df = pd.DataFrame(contrib_rows)

    save_block_results(
        "P1", "F",
        raw_df=df,
        summary_df=pivot_f1,
        log_dir=log_dir,
        extra={"f2_summary": pivot_f2, "contribution": contrib_df},
    )
    return pivot_f1, pivot_f2, contrib_df


if __name__ == "__main__":
    t0 = time.time()
    pivot_f1, pivot_f2, contrib = run_block_f()

    print("\n[Block F1] F1_topo vs eta_N (N_total=50)")
    print(pivot_f1.to_string(index=False))

    print("\n[Block F2] F1_topo vs N_total (eta_N=1.0)")
    print(pivot_f2.to_string(index=False))

    print("\n[Block F] Module incremental contribution (Full − NoX)")
    print(contrib.to_string(index=False))

    print(f"\nBlock F completed in {time.time() - t0:.1f}s")
