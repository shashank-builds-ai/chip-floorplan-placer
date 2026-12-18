"""Benchmark: annealer vs random / greedy baselines, plus runtime scaling.

Every workload is a seeded synthetic clustered netlist. Random HPWL is
averaged over several seeds; the annealer is seeded from the greedy
placement (stated wherever numbers are reported).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from .baselines import greedy_placement, random_placement
from .congestion import congestion_grid
from .generator import generate_clustered_netlist
from .metrics import evaluate
from .placer import AnnealConfig, SimulatedAnnealingPlacer


@dataclass(frozen=True)
class BenchmarkRow:
    num_blocks: int
    num_nets: int
    utilization: float
    random_hpwl_mean: float
    random_overlap_mean: float
    greedy_hpwl: float
    greedy_overlap: float
    greedy_seconds: float
    annealed_hpwl: float
    annealed_overlap: float
    anneal_seconds: float
    iterations: int
    acceptance_rate: float
    peak_congestion: float
    congestion_overflow: float

    @property
    def reduction_vs_random(self) -> float:
        return 1.0 - self.annealed_hpwl / self.random_hpwl_mean

    @property
    def reduction_vs_greedy(self) -> float:
        return 1.0 - self.annealed_hpwl / self.greedy_hpwl

    @property
    def iterations_per_second(self) -> float:
        return self.iterations / self.anneal_seconds if self.anneal_seconds else 0.0


def run_benchmark(
    sizes: Sequence[int] = (30, 60, 120),
    seed: int = 42,
    random_samples: int = 20,
    iterations_per_block: int = 1500,
) -> List[BenchmarkRow]:
    rows: List[BenchmarkRow] = []
    for num_blocks in sizes:
        netlist = generate_clustered_netlist(
            num_blocks=num_blocks, seed=seed + num_blocks
        )
        random_metrics = [
            evaluate(netlist, random_placement(netlist, seed=1000 + s))
            for s in range(random_samples)
        ]
        random_hpwl = sum(m.hpwl for m in random_metrics) / len(random_metrics)
        random_overlap = sum(m.overlap_area for m in random_metrics) / len(random_metrics)

        t0 = time.perf_counter()
        greedy = greedy_placement(netlist, seed=seed)
        greedy_seconds = time.perf_counter() - t0
        greedy_metrics = evaluate(netlist, greedy)

        placer = SimulatedAnnealingPlacer(
            AnnealConfig(seed=seed, iterations=iterations_per_block * num_blocks)
        )
        result = placer.place(netlist, initial=greedy)
        congestion = congestion_grid(netlist, result.placement)

        rows.append(
            BenchmarkRow(
                num_blocks=num_blocks,
                num_nets=len(netlist.nets),
                utilization=netlist.utilization,
                random_hpwl_mean=random_hpwl,
                random_overlap_mean=random_overlap,
                greedy_hpwl=greedy_metrics.hpwl,
                greedy_overlap=greedy_metrics.overlap_area,
                greedy_seconds=greedy_seconds,
                annealed_hpwl=result.metrics.hpwl,
                annealed_overlap=result.metrics.overlap_area,
                anneal_seconds=result.runtime_seconds,
                iterations=result.iterations,
                acceptance_rate=result.acceptance_rate,
                peak_congestion=congestion.peak_demand,
                congestion_overflow=congestion.overflow,
            )
        )
    return rows


def format_benchmark(rows: Sequence[BenchmarkRow]) -> str:
    header = (
        f"{'blocks':>6} {'nets':>5} {'util':>5} | {'random HPWL':>12} {'greedy HPWL':>12} "
        f"{'SA HPWL':>10} | {'vs random':>9} {'vs greedy':>9} | {'SA overlap':>10} "
        f"{'SA time':>8} {'iter/s':>8}"
    )
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(
            f"{r.num_blocks:>6} {r.num_nets:>5} {r.utilization:>5.0%} | "
            f"{r.random_hpwl_mean:>12,.1f} {r.greedy_hpwl:>12,.1f} {r.annealed_hpwl:>10,.1f} | "
            f"{r.reduction_vs_random:>9.1%} {r.reduction_vs_greedy:>9.1%} | "
            f"{r.annealed_overlap:>10.2f} {r.anneal_seconds:>7.2f}s "
            f"{r.iterations_per_second:>8,.0f}"
        )
    return "\n".join(lines)
