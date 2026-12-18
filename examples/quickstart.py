"""Quickstart: build a synthetic netlist, place it three ways, compare.

Run from the repo root after ``pip install -e .`` (or with
``PYTHONPATH=src``):  ``python examples/quickstart.py``
"""

from chip_floorplan import (
    AnnealConfig,
    SimulatedAnnealingPlacer,
    congestion_grid,
    evaluate,
    generate_clustered_netlist,
    greedy_placement,
    random_placement,
)


def main() -> None:
    # Synthetic clustered netlist: 60 movable blocks + 8 fixed I/O pads.
    netlist = generate_clustered_netlist(num_blocks=60, seed=42, fixed_blocks=8)
    print(
        f"{len(netlist)} blocks, {len(netlist.nets)} nets, "
        f"utilization {netlist.utilization:.1%}"
    )

    random_metrics = evaluate(netlist, random_placement(netlist, seed=42))
    greedy = greedy_placement(netlist, seed=42)
    greedy_metrics = evaluate(netlist, greedy)

    result = SimulatedAnnealingPlacer(AnnealConfig(seed=42)).place(
        netlist, initial=greedy
    )

    print(f"random : {random_metrics.summary()}")
    print(f"greedy : {greedy_metrics.summary()}")
    print(f"SA     : {result.metrics.summary()}")
    print(
        f"SA HPWL is {1 - result.metrics.hpwl / random_metrics.hpwl:.1%} below "
        f"random and {1 - result.metrics.hpwl / greedy_metrics.hpwl:.1%} below "
        f"greedy ({result.iterations:,} iterations, "
        f"{result.runtime_seconds:.2f}s)"
    )

    grid = congestion_grid(netlist, result.placement, cols=32, rows=16)
    print(
        f"\nCongestion: peak demand {grid.peak_demand:.0f}, "
        f"mean {grid.mean_demand:.2f}, overflow {grid.overflow:.0f} "
        f"above capacity {grid.capacity:.1f}"
    )
    for line in grid.render_ascii().splitlines():
        print(f"|{line}|")


if __name__ == "__main__":
    main()
