"""Benchmark SA vs random/greedy baselines at 30/60/120 blocks.

All workloads are seeded synthetic clustered netlists. Run from the
repo root after ``pip install -e .`` (or with ``PYTHONPATH=src``):
``python examples/benchmark.py``
"""

from chip_floorplan import format_benchmark, run_benchmark


def main() -> None:
    print("Synthetic clustered netlists; SA seeded from greedy placement.")
    print("Random HPWL is the mean of 20 seeds (overlaps allowed).\n")
    rows = run_benchmark()
    print(format_benchmark(rows))
    for row in rows:
        print(
            f"{row.num_blocks} blocks: greedy overlap {row.greedy_overlap:.1f}, "
            f"random overlap mean {row.random_overlap_mean:.1f}, "
            f"SA acceptance {row.acceptance_rate:.1%}, "
            f"peak congestion {row.peak_congestion:.0f}, "
            f"congestion overflow {row.congestion_overflow:.0f}"
        )


if __name__ == "__main__":
    main()
