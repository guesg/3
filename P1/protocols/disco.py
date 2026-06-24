\
\
\
\
\
\
\
\
   

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from Env.config import EnvConfig
from Env.nodes import BaseNode
from Env.phy import compute_phy_matrices


@dataclass
class DiscoNodeState:
    node_id: int
    node_type: str
    lnt: Set[int] = field(default_factory=set)
    tx_slots: int = 0
    rx_slots: int = 0
    sleep_slots: int = 0
    collisions: int = 0


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value == 2:
        return True
    if value % 2 == 0:
        return False
    limit = int(value ** 0.5) + 1
    return all(value % divisor for divisor in range(3, limit, 2))


def _duty_cycle(period_a: int, period_b: int) -> float:
    return (
        1.0 / period_a
        + 1.0 / period_b
        - 1.0 / (period_a * period_b)
    )


def _select_periods(target_duty_cycle: float) -> Tuple[int, int]:
    primes = [value for value in range(3, 102) if _is_prime(value)]
    pairs = list(combinations(primes, 2))
    tolerance = max(0.005, target_duty_cycle * 0.05)
    feasible = [
        pair
        for pair in pairs
        if abs(_duty_cycle(*pair) - target_duty_cycle) <= tolerance
    ]
    if feasible:
        return min(
            feasible,
            key=lambda pair: (
                pair[0] * pair[1],
                abs(_duty_cycle(*pair) - target_duty_cycle),
            ),
        )
    return min(
        pairs,
        key=lambda pair: abs(_duty_cycle(*pair) - target_duty_cycle),
    )


class DiscoProtocol:
                                                 

    def __init__(
        self,
        cfg: EnvConfig,
        target_duty_cycle: float = 0.1,
        periods: Optional[Tuple[int, int]] = None,
    ):
        if not 0.0 < target_duty_cycle < 1.0:
            raise ValueError("target_duty_cycle must be between 0 and 1")
        if periods is not None:
            period_a, period_b = periods
            if (
                period_a == period_b
                or not _is_prime(period_a)
                or not _is_prime(period_b)
            ):
                raise ValueError("periods must be two distinct prime integers")
        else:
            period_a, period_b = _select_periods(target_duty_cycle)

        self.cfg = cfg
        self.target_duty_cycle = target_duty_cycle
        self.periods = (period_a, period_b)
        self.super_period = period_a * period_b
        self.duty_cycle = _duty_cycle(period_a, period_b)

        self.states: Dict[int, DiscoNodeState] = {}
        self._phase_by_node: Dict[int, int] = {}
        self._node_signature: Tuple[int, ...] = ()
        self._global_slot = 0

    def _ensure_schedule(
        self,
        nodes: List[BaseNode],
        rng: np.random.Generator,
    ) -> None:
        signature = tuple(node.node_id for node in nodes)
        if signature == self._node_signature:
            return
        self._node_signature = signature
        self._phase_by_node = {
            node.node_id: int(rng.integers(0, self.super_period))
            for node in nodes
        }
        self._global_slot = 0

    def init_window(
        self,
        nodes: List[BaseNode],
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        if rng is not None:
            self._ensure_schedule(nodes, rng)
        self.states = {
            node.node_id: DiscoNodeState(
                node_id=node.node_id,
                node_type=node.node_type,
            )
            for node in nodes
        }

    def _is_active(self, node_id: int) -> bool:
        local_slot = (
            self._global_slot + self._phase_by_node[node_id]
        ) % self.super_period
        return any(local_slot % period == 0 for period in self.periods)

    def run_slot(
        self,
        nodes: List[BaseNode],
        cfg: EnvConfig,
        rng: np.random.Generator,
        actions: Optional[np.ndarray] = None,
    ) -> Dict:
        self._ensure_schedule(nodes, rng)
        if set(self.states) != set(self._node_signature):
            self.init_window(nodes)

        active_set: List[int] = []
        sleep_set: List[int] = []
        for node in nodes:
            state = self.states[node.node_id]
            if self._is_active(node.node_id):
                active_set.append(node.node_id)
                state.tx_slots += 1
                state.rx_slots += 1
                node.tx_power = cfg.tx_power_w(node.node_type)
            else:
                sleep_set.append(node.node_id)
                state.sleep_slots += 1
                node.tx_power = 0.0

        detections: Dict[int, List[int]] = {
            node_id: [] for node_id in active_set
        }
        if len(active_set) >= 2:
            matrices = compute_phy_matrices(nodes, cfg, rng)
            id_to_idx = {
                int(node_id): idx
                for idx, node_id in enumerate(matrices.node_ids)
            }

            for rx_id in active_set:
                rx_idx = id_to_idx.get(rx_id)
                if rx_idx is None:
                    continue

                powers = []
                for tx_id in active_set:
                    if tx_id == rx_id:
                        continue
                    tx_idx = id_to_idx.get(tx_id)
                    if tx_idx is not None:
                        powers.append(
                            (tx_id, float(matrices.P_sig[tx_idx, rx_idx]))
                        )
                if not powers:
                    continue

                powers.sort(key=lambda item: item[1], reverse=True)
                strongest_id, strongest_power = powers[0]
                interference = (
                    sum(power for _, power in powers[1:])
                    + float(matrices.N_env[rx_idx])
                )
                sinr = strongest_power / max(interference, 1e-30)
                if sinr >= cfg.gamma_link_linear:
                    detections[rx_id].append(strongest_id)
                else:
                    self.states[rx_id].collisions += 1

        for rx_id, detected_ids in detections.items():
            self.states[rx_id].lnt.update(detected_ids)

        self._global_slot += 1
        return {
            "detections": detections,
            "tx_set": active_set,
            "rx_set": active_set,
            "sleep_set": sleep_set,
        }

    def build_discovered_topology(self, n_nodes: int) -> np.ndarray:
        adjacency = np.zeros((n_nodes, n_nodes), dtype=bool)
        for node_id, state in self.states.items():
            for neighbour_id in state.lnt:
                if 0 <= node_id < n_nodes and 0 <= neighbour_id < n_nodes:
                    adjacency[node_id, neighbour_id] = True
                    adjacency[neighbour_id, node_id] = True
        return adjacency

    def compute_f1(
        self,
        gt_adj: np.ndarray,
        n_nodes: int,
    ) -> Tuple[float, int, int, int]:
        discovered = self.build_discovered_topology(n_nodes)
        gt_upper = np.triu(gt_adj, k=1)
        discovered_upper = np.triu(discovered, k=1)
        tp = int((gt_upper & discovered_upper).sum())
        fp = int((~gt_upper & discovered_upper).sum())
        fn = int((gt_upper & ~discovered_upper).sum())
        denominator = 2 * tp + fp + fn
        f1 = (2 * tp / denominator) if denominator > 0 else 0.0
        return f1, tp, fp, fn

    def compute_energy(self, node_id: int, cfg: EnvConfig) -> float:
        state = self.states.get(node_id)
        if state is None:
            return 0.0
        slot_seconds = cfg.delta_t_slot * 1e-3
        active_energy = state.tx_slots * (
            cfg.tx_power_w(state.node_type) + cfg.P_listen
        ) * slot_seconds
        sleep_energy = state.sleep_slots * cfg.P_sleep * slot_seconds
        return active_energy + sleep_energy

    def mean_energy(self, cfg: EnvConfig) -> float:
        if not self.states:
            return 0.0
        return float(np.mean([
            self.compute_energy(node_id, cfg)
            for node_id in self.states
        ]))

    def run_window(
        self,
        nodes: List[BaseNode],
        cfg: EnvConfig,
        rng: np.random.Generator,
        actions_per_slot=None,
    ) -> Dict:
        self._ensure_schedule(nodes, rng)
        self.init_window(nodes)
        for _ in range(cfg.N_slot):
            self.run_slot(nodes, cfg, rng)
        return {
            "disc_adj": self.build_discovered_topology(len(nodes)),
            "mean_energy": self.mean_energy(cfg),
            "periods": self.periods,
            "schedule_duty_cycle": self.duty_cycle,
        }
