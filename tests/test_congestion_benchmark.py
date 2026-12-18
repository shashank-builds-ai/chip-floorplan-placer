"""Congestion estimation, metrics, benchmark harness, and CLI."""

import pytest

from chip_floorplan import (
    Block,
    Net,
    Netlist,
    Outline,
    Pin,
    Placement,
    congestion_grid,
    evaluate,
    format_benchmark,
    generate_clustered_netlist,
    greedy_placement,
    overlap_pairs,
    run_benchmark,
)
from chip_floorplan.cli import main


@pytest.fixture(scope="module")
def placed():
    netlist = generate_clustered_netlist(num_blocks=30, seed=72)
    return netlist, greedy_placement(netlist, seed=42)


def test_congestion_grid_shape_and_components(placed):
    netlist, placement = placed
    grid = congestion_grid(netlist, placement, cols=12, rows=8)
    assert grid.rows == 8 and grid.cols == 12
    for r in range(grid.rows):
        for c in range(grid.cols):
            assert grid.demand[r][c] >= 0
            assert grid.horizontal[r][c] + grid.vertical[r][c] == pytest.approx(
                grid.demand[r][c]
            )
    assert grid.peak_demand >= grid.mean_demand > 0
    assert grid.peak_to_mean >= 1.0


def test_congestion_single_net_bbox():
    netlist = Netlist(
        [Block("A", 10, 10), Block("B", 10, 10)],
        [Net("N", (Pin("A"), Pin("B")))],
        Outline(100, 100),
    )
    # Centres (5,5) and (95,5): bbox spans the bottom row of a 10x10 grid.
    placement = Placement({"A": (0, 0), "B": (90, 0)})
    grid = congestion_grid(netlist, placement, cols=10, rows=10, capacity=0.5)
    assert grid.demand[0] == tuple([1.0] * 10)
    assert all(v == 0 for row in grid.demand[1:] for v in row)
    assert grid.overflow == pytest.approx(5.0)  # 10 cells x 0.5 over
    assert grid.overflow_cells == 10


def test_congestion_overflow_depends_on_capacity(placed):
    netlist, placement = placed
    tight = congestion_grid(netlist, placement, capacity=0.01)
    roomy = congestion_grid(netlist, placement, capacity=1e9)
    assert tight.overflow > 0
    assert roomy.overflow == 0
    assert roomy.overflow_cells == 0
    with pytest.raises(ValueError):
        congestion_grid(netlist, placement, cols=0)
    with pytest.raises(ValueError):
        congestion_grid(netlist, placement, capacity=0)


def test_congestion_hotspots_and_ascii(placed):
    netlist, placement = placed
    grid = congestion_grid(netlist, placement, cols=16, rows=16)
    hotspots = grid.hotspots(limit=5)
    assert len(hotspots) == 5
    assert hotspots[0][2] == grid.peak_demand
    assert [h[2] for h in hotspots] == sorted(
        (h[2] for h in hotspots), reverse=True
    )
    lines = grid.render_ascii().splitlines()
    assert len(lines) == 16
    assert all(len(line) == 16 for line in lines)


def test_metrics_and_overlap_pairs():
    netlist = Netlist(
        [Block("A", 10, 10), Block("B", 10, 10), Block("C", 10, 10)],
        [Net("N", (Pin("A"), Pin("B"), Pin("C")))],
        Outline(100, 100),
    )
    placement = Placement({"A": (0, 0), "B": (5, 0), "C": (50, 50)})
    metrics = evaluate(netlist, placement)
    assert not metrics.is_legal
    assert metrics.overlap_area == pytest.approx(50.0)
    assert metrics.overlap_pairs == 1
    assert overlap_pairs(netlist, placement) == (("A", "B", 50.0),)
    assert metrics.utilization == pytest.approx(0.03)
    assert "ILLEGAL" in metrics.summary()


def test_benchmark_small_sizes():
    rows = run_benchmark(sizes=(16, 24), seed=42, random_samples=5,
                         iterations_per_block=800)
    assert [r.num_blocks for r in rows] == [16, 24]
    for row in rows:
        assert row.annealed_hpwl < row.random_hpwl_mean
        assert row.reduction_vs_random > 0.2
        assert row.annealed_overlap == pytest.approx(0.0, abs=1e-6)
        assert row.iterations == 800 * row.num_blocks
        assert row.iterations_per_second > 0
    table = format_benchmark(rows)
    assert "random HPWL" in table
    assert "16" in table and "24" in table


def test_cli_demo_and_benchmark(capsys):
    assert main(["demo", "--blocks", "20", "--iterations", "8000"]) == 0
    out = capsys.readouterr().out
    assert "annealed (SA)" in out
    assert "heatmap" in out
