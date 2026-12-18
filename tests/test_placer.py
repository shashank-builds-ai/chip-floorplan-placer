"""Baselines, legaliser, and the simulated-annealing placer."""

import pytest

from chip_floorplan import (
    AnnealConfig,
    Block,
    Net,
    Netlist,
    Outline,
    Pin,
    Placement,
    SimulatedAnnealingPlacer,
    default_overlap_weight,
    evaluate,
    generate_clustered_netlist,
    greedy_placement,
    legalize,
    random_placement,
    shelf_placement,
)


@pytest.fixture(scope="module")
def netlist30():
    return generate_clustered_netlist(num_blocks=30, seed=72)


def test_random_placement_inside_outline_and_deterministic(netlist30):
    a = random_placement(netlist30, seed=4)
    b = random_placement(netlist30, seed=4)
    assert a.positions == b.positions
    a.validate(netlist30)  # inside outline, even though overlaps allowed


def test_random_placement_respects_fixed_blocks():
    netlist = generate_clustered_netlist(num_blocks=20, seed=2, fixed_blocks=4)
    placement = random_placement(netlist, seed=1)
    placement.validate(netlist)


def test_shelf_placement_is_legal():
    netlist = generate_clustered_netlist(num_blocks=20, seed=6, utilization=0.35)
    placement = shelf_placement(netlist)
    assert evaluate(netlist, placement).is_legal


def test_shelf_placement_overflow_raises():
    blocks = [Block(f"B{i}", 60, 60) for i in range(4)]
    netlist = Netlist(blocks, [], Outline(100, 100))
    with pytest.raises(ValueError):
        shelf_placement(netlist)


def test_greedy_beats_random_mean(netlist30):
    greedy_hpwl = evaluate(netlist30, greedy_placement(netlist30, seed=42)).hpwl
    random_mean = sum(
        evaluate(netlist30, random_placement(netlist30, seed=100 + s)).hpwl
        for s in range(10)
    ) / 10
    assert greedy_hpwl < 0.8 * random_mean


def test_greedy_respects_fixed_blocks():
    netlist = generate_clustered_netlist(num_blocks=25, seed=9, fixed_blocks=4)
    placement = greedy_placement(netlist, seed=42)
    placement.validate(netlist)


def test_legalize_removes_overlap():
    netlist = generate_clustered_netlist(num_blocks=30, seed=13)
    placement = random_placement(netlist, seed=13)
    assert not evaluate(netlist, placement).is_legal
    legal = legalize(netlist, placement)
    assert evaluate(netlist, legal).is_legal


def test_legalize_already_legal_is_unchanged():
    netlist = Netlist(
        [Block("A", 10, 10), Block("B", 10, 10)],
        [Net("N", (Pin("A"), Pin("B")))],
        Outline(50, 50),
    )
    placement = Placement({"A": (0, 0), "B": (20, 0)})
    assert legalize(netlist, placement).positions == placement.positions


def test_legalize_preserves_fixed_blocks():
    netlist = generate_clustered_netlist(num_blocks=25, seed=21, fixed_blocks=4)
    legal = legalize(netlist, random_placement(netlist, seed=21))
    legal.validate(netlist)  # raises if a fixed pad moved
    assert evaluate(netlist, legal).is_legal


def test_annealer_improves_on_greedy_and_is_legal(netlist30):
    greedy = greedy_placement(netlist30, seed=42)
    greedy_hpwl = evaluate(netlist30, greedy).hpwl
    result = SimulatedAnnealingPlacer(
        AnnealConfig(seed=42, iterations=45000)
    ).place(netlist30, initial=greedy)
    assert result.metrics.is_legal
    assert result.metrics.hpwl < greedy_hpwl
    assert result.metrics.hpwl == pytest.approx(
        evaluate(netlist30, result.placement).hpwl
    )
    assert 0.0 < result.acceptance_rate < 1.0
    assert result.iterations == 45000


def test_annealer_from_random_start(netlist30):
    result = SimulatedAnnealingPlacer(
        AnnealConfig(seed=3, iterations=45000)
    ).place(netlist30, initial="random")
    random_mean = sum(
        evaluate(netlist30, random_placement(netlist30, seed=200 + s)).hpwl
        for s in range(10)
    ) / 10
    assert result.metrics.is_legal
    assert result.metrics.hpwl < 0.75 * random_mean


def test_annealer_is_deterministic(netlist30):
    config = AnnealConfig(seed=17, iterations=15000)
    a = SimulatedAnnealingPlacer(config).place(netlist30, initial="random")
    b = SimulatedAnnealingPlacer(config).place(netlist30, initial="random")
    assert a.placement.positions == b.placement.positions
    assert a.metrics.hpwl == b.metrics.hpwl


def test_annealer_history_temperature_decreases(netlist30):
    result = SimulatedAnnealingPlacer(
        AnnealConfig(seed=42, iterations=20000)
    ).place(netlist30, initial="greedy")
    temps = [step.temperature for step in result.history]
    assert len(temps) >= 10
    assert temps[0] > temps[-1]
    assert result.initial_temperature > result.final_temperature > 0


def test_annealer_rejects_bad_inputs(netlist30):
    placer = SimulatedAnnealingPlacer(AnnealConfig(iterations=100))
    with pytest.raises(ValueError):
        placer.place(netlist30, initial="sideways")
    fixed_only = Netlist(
        [Block("IO", 5, 5, fixed_x=0, fixed_y=0)], [], Outline(20, 20)
    )
    with pytest.raises(ValueError):
        placer.place(fixed_only)
    with pytest.raises(ValueError):
        AnnealConfig(iterations=0)
    with pytest.raises(ValueError):
        AnnealConfig(swap_probability=0.9, rotate_probability=0.5)


def test_default_overlap_weight_is_scale_free():
    small = generate_clustered_netlist(
        num_blocks=30, seed=1, outline=(100.0, 100.0)
    )
    large = generate_clustered_netlist(
        num_blocks=30, seed=1, outline=(200.0, 200.0)
    )
    # Doubling every length halves the per-area penalty, keeping the
    # penalty for a fully-overlapping pair proportional to block size.
    assert default_overlap_weight(large) == pytest.approx(
        default_overlap_weight(small) / 2, rel=0.05
    )
