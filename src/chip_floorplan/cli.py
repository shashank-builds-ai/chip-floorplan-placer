"""Command-line demo: ``chip-floorplan-placer [demo|benchmark]``."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from .baselines import greedy_placement, random_placement
from .benchmark import format_benchmark, run_benchmark
from .congestion import congestion_grid
from .generator import generate_clustered_netlist
from .metrics import evaluate
from .placer import AnnealConfig, SimulatedAnnealingPlacer


def _demo(blocks: int, seed: int, iterations: Optional[int]) -> int:
    netlist = generate_clustered_netlist(
        num_blocks=blocks, seed=seed, fixed_blocks=8
    )
    print(
        f"Synthetic clustered netlist: {len(netlist)} blocks "
        f"({len(netlist.fixed_blocks)} fixed I/O pads), {len(netlist.nets)} nets, "
        f"outline {netlist.outline.width:.0f}x{netlist.outline.height:.0f}, "
        f"utilization {netlist.utilization:.1%}"
    )
    random_metrics = evaluate(netlist, random_placement(netlist, seed=seed))
    greedy = greedy_placement(netlist, seed=seed)
    greedy_metrics = evaluate(netlist, greedy)
    print(f"  random placement : {random_metrics.summary()}")
    print(f"  greedy placement : {greedy_metrics.summary()}")

    config = AnnealConfig(seed=seed, iterations=iterations)
    result = SimulatedAnnealingPlacer(config).place(netlist, initial=greedy)
    print(
        f"  annealed (SA)    : {result.metrics.summary()} "
        f"[{result.iterations:,} iterations, "
        f"{result.acceptance_rate:.1%} accepted, {result.runtime_seconds:.2f}s]"
    )
    print(
        f"  HPWL reduction   : {1 - result.metrics.hpwl / random_metrics.hpwl:.1%} vs random, "
        f"{1 - result.metrics.hpwl / greedy_metrics.hpwl:.1%} vs greedy"
    )
    grid = congestion_grid(netlist, result.placement, cols=32, rows=16)
    print(
        f"  congestion       : peak demand {grid.peak_demand:.0f}, "
        f"mean {grid.mean_demand:.2f}, overflow {grid.overflow:.0f} "
        f"over capacity {grid.capacity:.0f} in {grid.overflow_cells} cells"
    )
    print("\n  Routing-demand heatmap (top of die first):")
    for line in grid.render_ascii().splitlines():
        print(f"    |{line}|")
    return 0


def _benchmark(seed: int) -> int:
    print("Synthetic clustered netlists; SA seeded from greedy placement.")
    print("Random HPWL is the mean of 20 seeds (overlaps allowed).\n")
    rows = run_benchmark(seed=seed)
    print(format_benchmark(rows))
    for r in rows:
        print(
            f"  {r.num_blocks} blocks: greedy overlap {r.greedy_overlap:.2f} "
            f"in {r.greedy_seconds:.2f}s; random overlap mean "
            f"{r.random_overlap_mean:.1f}; SA acceptance {r.acceptance_rate:.1%}; "
            f"peak congestion {r.peak_congestion:.0f}, overflow {r.congestion_overflow:.0f}"
        )
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chip-floorplan-placer",
        description="Simulated-annealing chip floorplan placer (synthetic netlists).",
    )
    sub = parser.add_subparsers(dest="command")
    demo = sub.add_parser("demo", help="place one synthetic netlist end to end")
    demo.add_argument("--blocks", type=int, default=60)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--iterations", type=int, default=None)
    bench = sub.add_parser("benchmark", help="SA vs random/greedy at 30/60/120 blocks")
    bench.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.command == "benchmark":
        return _benchmark(args.seed)
    return _demo(
        getattr(args, "blocks", 60),
        getattr(args, "seed", 42),
        getattr(args, "iterations", None),
    )


if __name__ == "__main__":
    sys.exit(main())
