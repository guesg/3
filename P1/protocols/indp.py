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

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from Env.config import EnvConfig
from Env.nodes import BaseNode
from Env.phy import (
    received_signal_power,
    aggregate_interference,
    compute_sinr,
    compute_snr,
    environmental_noise,
    compute_phy_matrices,
    LinkPHY,
)

                                                                             
                        
                                                                             

@dataclass
class EncounterEntry:
    node_id: int
    node_type: str
    last_position: np.ndarray
    last_velocity: np.ndarray
    confidence: float = 1.0
    recency: int = 0                                            

    def decay(self):
        self.recency += 1
        self.confidence *= 0.95


                                                                             
                     
                                                                             

@dataclass
class INDPNodeState:
    node_id: int
                                                                     
    lnt: Set[int] = field(default_factory=set)
                      
    memory: Dict[int, EncounterEntry] = field(default_factory=dict)
                           
    tx_slots: int = 0
    rx_slots: int = 0
    sleep_slots: int = 0
    decode_slots: int = 0
    sic_iterations: int = 0
    collisions: int = 0
                            
    beacon_root: int = 0
    beacon_shift: int = 0


                                                                             
               
                                                                             

class INDPProtocol:
\
\
\
       

    def __init__(
        self,
        cfg: EnvConfig,
        tx_probability: float = 0.1,
        memory_decay: float = 0.99,
        memory_threshold: float = 0.30,
    ):
        self.cfg = cfg
        self.tx_probability = tx_probability
        self.memory_decay = memory_decay
        self.memory_threshold = memory_threshold
        self.states: Dict[int, INDPNodeState] = {}
                        
        self.N_ref = 16                           
        self.alpha_cfar = self._compute_alpha_cfar(self.N_ref, cfg.P_fa)
        self._slot_idx = 0

    @staticmethod
    def _compute_alpha_cfar(n_ref: int, p_fa: float) -> float:
                                                        
        return n_ref * (p_fa ** (-1.0 / n_ref) - 1.0)

                                                                       
                                 
                                                                       

    def init_window(self, nodes: List[BaseNode]):
        previous_states = self.states
        self.states = {}
        self._slot_idx = 0
        for node in nodes:
            st = INDPNodeState(node_id=node.node_id)
            previous = previous_states.get(node.node_id)
            if previous is not None:
                st.memory = previous.memory
                                                                       
                                      
            type_root = {"satellite": 0, "uav": 1, "ship": 2,
                         "buoy": 3, "land": 4}
            st.beacon_root = type_root.get(node.node_type, 0) * 100
            st.beacon_shift = node.node_id
            self.states[node.node_id] = st

                                                                       
                            
                                                                       

    def run_slot(self, nodes: List[BaseNode], cfg: EnvConfig,
                 rng: np.random.Generator,
                 actions: Optional[np.ndarray] = None) -> Dict:
                                                                                       
        n = len(nodes)
        self._slot_idx += 1

        tx_set: List[int] = []
        rx_set: List[int] = []
        sleep_set: List[int] = []
        tx_fracs = np.ones(n, dtype=np.float64)

        for i, node in enumerate(nodes):
            st = self.states[node.node_id]
            if actions is not None and i < actions.shape[0]:
                tx_prob = float(np.clip(actions[i, 0], 0.0, 1.0))
                tx_frac = float(np.clip(actions[i, 1], 0.0, 1.0))
            else:
                tx_prob = self.tx_probability
                tx_frac = 1.0

            roll = rng.random()
            if roll < tx_prob:
                tx_set.append(node.node_id)
                st.tx_slots += 1
                tx_fracs[i] = tx_frac
                node.tx_power = cfg.tx_power_w(node.node_type) * tx_frac
            elif actions is None or roll < tx_prob + 0.9 * (1.0 - tx_prob):
                rx_set.append(node.node_id)
                st.rx_slots += 1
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

                cancelled: Set[int] = set()
                powers = np.array([p for _, p in rx_powers])
                ids = [tid for tid, _ in rx_powers]
                n_tx = len(powers)
                cancelled_mask = np.zeros(n_tx, dtype=bool)

                for sic_iter in range(cfg.K_max + 1):
                    detected_this_iter = False
                    for k in range(n_tx):
                        if cancelled_mask[k]:
                            continue
                        p_sig = powers[k]
                        active_mask = ~cancelled_mask.copy()
                        active_mask[k] = False
                        i_others = float(powers[active_mask].sum())
                        i_residual = cfg.beta_SIC * float(powers[cancelled_mask].sum())
                        i_total = i_others + i_residual + n_env

                        sinr_post = p_sig / max(i_total, 1e-30)
                        cfar_ok = p_sig > self.alpha_cfar * n_env

                        if cfar_ok and sinr_post >= cfg.gamma_link_linear:
                            detections[rx_id].append(ids[k])
                            cancelled_mask[k] = True
                            st.decode_slots += 1
                            detected_this_iter = True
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
            for mid, entry in st.memory.items():
                if mid not in detections.get(nid, []):
                    entry.recency += 1
                    entry.confidence *= self.memory_decay

        return {"detections": detections, "tx_set": tx_set,
                "rx_set": rx_set, "sleep_set": sleep_set}

                                                                       
                                                  
                                                                       

    def build_discovered_topology(self, n_nodes: int) -> np.ndarray:
                                                          
        adj = np.zeros((n_nodes, n_nodes), dtype=bool)
        for nid, st in self.states.items():
            neighbours = set(st.lnt)
            neighbours.update(
                neighbour_id
                for neighbour_id, entry in st.memory.items()
                if entry.confidence >= self.memory_threshold
            )
            for nbr in neighbours:
                if 0 <= nid < n_nodes and 0 <= nbr < n_nodes:
                    adj[nid, nbr] = True
                    adj[nbr, nid] = True
        return adj

                                                                       
             
                                                                       

    def compute_f1(self, gt_adj: np.ndarray, n_nodes: int) -> Tuple[float, int, int, int]:
        disc = self.build_discovered_topology(n_nodes)
        gt_upper = np.triu(gt_adj, k=1)
        disc_upper = np.triu(disc, k=1)
        tp = int((gt_upper & disc_upper).sum())
        fp = int((~gt_upper & disc_upper).sum())
        fn = int((gt_upper & ~disc_upper).sum())
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        return f1, tp, fp, fn

    def compute_energy(self, node_id: int, cfg: EnvConfig,
                       node_type: Optional[str] = None) -> float:
                                                                                                   
        st = self.states.get(node_id)
        if st is None:
            return 0.0
        dt = cfg.delta_t_slot * 1e-3           
        p_tx = cfg.tx_power_w(node_type or "ship")
        e_tx = st.tx_slots * p_tx * dt
        e_rx = st.rx_slots * (cfg.P_listen + st.decode_slots / max(st.rx_slots, 1) * cfg.P_dec) * dt
        e_sleep = st.sleep_slots * cfg.P_sleep * dt
        e_sic = st.sic_iterations * cfg.C_ops * cfg.kappa * (cfg.f_cpu_ND ** 2)
        return e_tx + e_rx + e_sleep + e_sic

    def mean_energy(self, cfg: EnvConfig,
                    node_type_by_id: Optional[Dict[int, str]] = None) -> float:
        if not self.states:
            return 0.0
        if node_type_by_id:
            return np.mean([
                self.compute_energy(nid, cfg, node_type_by_id.get(nid, "ship"))
                for nid in self.states
            ])
        return np.mean([self.compute_energy(nid, cfg) for nid in self.states])

                                                                       
                                 
                                                                       

    def run_window(self, nodes: List[BaseNode], cfg: EnvConfig,
                   rng: np.random.Generator,
                   actions_per_slot: Optional[List[np.ndarray]] = None) -> Dict:
                                                                        
        self.init_window(nodes)
        all_slot_info = []
        for s in range(cfg.N_slot):
            act = actions_per_slot[s] if actions_per_slot else None
            info = self.run_slot(nodes, cfg, rng, act)
            all_slot_info.append(info)

        disc_adj = self.build_discovered_topology(len(nodes))
        node_type_by_id = {n.node_id: n.node_type for n in nodes}
        return {
            "disc_adj": disc_adj,
            "slot_infos": all_slot_info,
            "mean_energy": self.mean_energy(cfg, node_type_by_id),
            "states": self.states,
        }


IRNDNodeState = INDPNodeState
IRNDProtocol = INDPProtocol
