"""Incremental evaluator must agree with full recompute, always."""

import random

import pytest

from chip_floorplan import (
    Block,
    IncrementalEvaluator,
    Net,
    Netlist,
    Outline,
    Pin,
    Placement,
    generate_clustered_netlist,
    random_placement,
    total_hpwl,
    total_overlap_area,
)


def make_evaluator(num_blocks=40, seed=11, weight=2.5):
    netlist = generate_clustered_netlist(num_blocks=num_blocks, seed=seed)
    placement = random_placement(netlist, seed=seed)
    return netlist, IncrementalEvaluator(netlist, placement, overlap_weight=weight)


def test_initial_state_matches_full_recompute():
    netlist, evaluator = make_evaluator()
    placement = evaluator.placement()
    assert evaluator.hpwl == pytest.approx(total_hpwl(netlist, placement))
    assert evaluator.overlap_area == pytest.approx(
        total_overlap_area(netlist, placement)
    )
    assert evaluator.cost == pytest.approx(
        evaluator.hpwl + 2.5 * evaluator.overlap_area
    )


def test_delta_does_not_mutate():
    netlist, evaluator = make_evaluator()
    before = (evaluator.hpwl, evaluator.overlap_area, evaluator.placement().positions)
    evaluator.delta({"B0": (10.0, 10.0)})
    evaluator.delta({"B1": (20.0, 20.0, True), "B2": (30.0, 30.0, False)})
    after = (evaluator.hpwl, evaluator.overlap_area, evaluator.placement().positions)
    assert before == after


def test_single_move_delta_matches_recompute():
    netlist, evaluator = make_evaluator()
    delta = evaluator.delta({"B3": (12.0, 34.0)})
    hpwl_before, overlap_before = evaluator.hpwl, evaluator.overlap_area
    evaluator.apply({"B3": (12.0, 34.0)}, delta)
    placement = evaluator.placement()
    assert evaluator.hpwl == pytest.approx(hpwl_before + delta.hpwl_delta)
    assert evaluator.hpwl == pytest.approx(total_hpwl(netlist, placement))
    assert evaluator.overlap_area == pytest.approx(overlap_before + delta.overlap_delta)
    assert evaluator.overlap_area == pytest.approx(
        total_overlap_area(netlist, placement)
    )


def test_swap_and_rotate_delta_matches_recompute():
    netlist, evaluator = make_evaluator()
    pos_a = evaluator.placement().position("B1")
    pos_b = evaluator.placement().position("B2")
    moves = {"B1": (pos_b[0], pos_b[1], True), "B2": (pos_a[0], pos_a[1], False)}
    # Clamp into the outline in case rotation pushes a block out.
    outline = netlist.outline
    clamped = {}
    for bid, (x, y, rot) in moves.items():
        w, h = netlist.block(bid).dims(rot)
        clamped[bid] = (min(x, outline.width - w), min(y, outline.height - h), rot)
    evaluator.apply(clamped)
    placement = evaluator.placement()
    assert evaluator.hpwl == pytest.approx(total_hpwl(netlist, placement))
    assert evaluator.overlap_area == pytest.approx(
        total_overlap_area(netlist, placement)
    )


def test_random_move_sequence_stays_exact():
    """Property test: hundreds of seeded moves, checked against brute force."""
    netlist, evaluator = make_evaluator(num_blocks=35, seed=5)
    rng = random.Random(99)
    outline = netlist.outline
    movable = [b.block_id for b in netlist.movable_blocks]
    for step in range(300):
        block_id = rng.choice(movable)
        rotated = rng.random() < 0.3
        w, h = netlist.block(block_id).dims(rotated)
        x = rng.uniform(0, outline.width - w)
        y = rng.uniform(0, outline.height - h)
        evaluator.apply({block_id: (x, y, rotated)})
        if step % 25 == 0:
            placement = evaluator.placement()
            assert evaluator.hpwl == pytest.approx(
                total_hpwl(netlist, placement), rel=1e-9
            )
            assert evaluator.overlap_area == pytest.approx(
                total_overlap_area(netlist, placement), rel=1e-9, abs=1e-9
            )
            # Per-block overlap cache sums to twice the pairwise total.
            cached = sum(evaluator.overlap_of(bid) for bid in netlist.block_ids)
            assert cached == pytest.approx(2 * evaluator.overlap_area, abs=1e-6)


def test_invalid_moves_raise():
    netlist = Netlist(
        [
            Block("IO", 5, 5, fixed_x=0, fixed_y=0, rotatable=False),
            Block("A", 10, 20, rotatable=False),
        ],
        [Net("N", (Pin("IO"), Pin("A")))],
        Outline(50, 50),
    )
    evaluator = IncrementalEvaluator(
        netlist, Placement({"IO": (0, 0), "A": (20, 20)})
    )
    with pytest.raises(ValueError):
        evaluator.delta({"IO": (10.0, 10.0)})  # fixed
    with pytest.raises(ValueError):
        evaluator.delta({"A": (45.0, 20.0)})  # leaves outline
    with pytest.raises(ValueError):
        evaluator.delta({"ZZ": (0.0, 0.0)})  # unknown
    with pytest.raises(ValueError):
        evaluator.delta({"A": (10.0, 10.0, True)})  # not rotatable
    with pytest.raises(ValueError):
        evaluator.set_overlap_weight(-1)


def test_overlap_weight_scales_cost_delta():
    netlist, evaluator = make_evaluator(weight=0.0)
    delta_free = evaluator.delta({"B0": (50.0, 50.0)})
    assert delta_free.cost_delta == pytest.approx(delta_free.hpwl_delta)
    evaluator.set_overlap_weight(10.0)
    delta_weighted = evaluator.delta({"B0": (50.0, 50.0)})
    assert delta_weighted.cost_delta == pytest.approx(
        delta_weighted.hpwl_delta + 10.0 * delta_weighted.overlap_delta
    )
