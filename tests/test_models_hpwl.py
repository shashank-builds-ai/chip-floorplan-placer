"""Netlist model validation, HPWL arithmetic, and generators."""

import pytest

from chip_floorplan import (
    Block,
    Net,
    Netlist,
    Outline,
    Pin,
    Placement,
    generate_chain_netlist,
    generate_clustered_netlist,
    generate_random_netlist,
    net_hpwl,
    total_hpwl,
)
from chip_floorplan.models import rect_overlap_area


def small_netlist():
    blocks = [Block("A", 10, 10), Block("B", 10, 20), Block("C", 20, 10)]
    nets = [
        Net("N1", (Pin("A"), Pin("B"))),
        Net("N2", (Pin("A"), Pin("B"), Pin("C")), weight=2.0),
    ]
    return Netlist(blocks, nets, Outline(100, 100))


def test_outline_validation():
    with pytest.raises(ValueError):
        Outline(0, 10)
    with pytest.raises(ValueError):
        Outline(10, -1)
    assert Outline(3, 4).area == 12
    assert Outline(3, 4).diagonal == 5


def test_block_validation():
    with pytest.raises(ValueError):
        Block("", 1, 1)
    with pytest.raises(ValueError):
        Block("A", 0, 1)
    with pytest.raises(ValueError):
        Block("A", 1, 1, fixed_x=0)  # fixed_y missing
    block = Block("A", 2, 5)
    assert block.area == 10
    assert block.dims(rotated=True) == (5, 2)
    assert not block.is_fixed


def test_pin_and_net_validation():
    with pytest.raises(ValueError):
        Pin("A", fx=1.5)
    with pytest.raises(ValueError):
        Pin("A", fy=-0.1)
    with pytest.raises(ValueError):
        Net("N", ())
    with pytest.raises(ValueError):
        Net("N", (Pin("A"),), weight=0)


def test_netlist_validation():
    with pytest.raises(ValueError):  # duplicate block
        Netlist([Block("A", 1, 1), Block("A", 2, 2)], [], Outline(10, 10))
    with pytest.raises(ValueError):  # unknown pin block
        Netlist([Block("A", 1, 1)], [Net("N", (Pin("Z"),))], Outline(10, 10))
    with pytest.raises(ValueError):  # block larger than outline
        Netlist([Block("A", 20, 1)], [], Outline(10, 10))
    with pytest.raises(ValueError):  # fixed block outside outline
        Netlist([Block("A", 5, 5, fixed_x=8, fixed_y=0)], [], Outline(10, 10))
    with pytest.raises(ValueError):  # empty netlist
        Netlist([], [], Outline(10, 10))


def test_rotatable_block_can_fit_rotated():
    netlist = Netlist([Block("A", 20, 5)], [], Outline(10, 30))
    assert len(netlist) == 1
    with pytest.raises(ValueError):
        Netlist([Block("A", 20, 5, rotatable=False)], [], Outline(10, 30))


def test_placement_validation():
    netlist = small_netlist()
    placement = Placement({"A": (0, 0), "B": (20, 0)})
    with pytest.raises(ValueError):  # C missing
        placement.validate(netlist)
    placement.set("C", 95, 0)
    with pytest.raises(ValueError):  # C sticks out of the outline
        placement.validate(netlist)
    placement.set("C", 50, 50)
    placement.validate(netlist)


def test_fixed_block_must_not_move():
    netlist = Netlist(
        [Block("IO", 5, 5, fixed_x=0, fixed_y=0), Block("A", 5, 5)],
        [Net("N", (Pin("IO"), Pin("A")))],
        Outline(50, 50),
    )
    placement = Placement({"IO": (10, 0), "A": (20, 20)})
    with pytest.raises(ValueError):
        placement.validate(netlist)


def test_rect_overlap_area():
    assert rect_overlap_area((0, 0, 10, 10), (10, 0, 10, 10)) == 0  # touching
    assert rect_overlap_area((0, 0, 10, 10), (5, 5, 10, 10)) == 25
    assert rect_overlap_area((0, 0, 10, 10), (2, 2, 4, 4)) == 16  # contained
    assert rect_overlap_area((0, 0, 10, 10), (20, 20, 5, 5)) == 0


def test_net_hpwl_two_pins():
    netlist = small_netlist()
    placement = Placement({"A": (0, 0), "B": (30, 40), "C": (0, 80)})
    # A centre (5,5), B centre (35,50): |dx|+|dy| = 30+45
    assert net_hpwl(netlist, netlist.net("N1"), placement) == 75


def test_net_hpwl_multi_pin_weighted_bbox():
    netlist = small_netlist()
    placement = Placement({"A": (0, 0), "B": (30, 40), "C": (0, 80)})
    # centres A(5,5) B(35,50) C(10,85): bbox 30 wide, 80 tall, weight 2
    assert net_hpwl(netlist, netlist.net("N2"), placement) == 220
    assert total_hpwl(netlist, placement) == 295


def test_pin_offsets_and_rotation():
    blocks = [Block("A", 10, 20), Block("B", 10, 10)]
    net = Net("N", (Pin("A", fx=1.0, fy=0.0), Pin("B", fx=0.0, fy=1.0)))
    netlist = Netlist(blocks, [net], Outline(100, 100))
    placement = Placement({"A": (0, 0), "B": (30, 30)})
    # A pin (10,0), B pin (30,40)
    assert net_hpwl(netlist, net, placement) == 60
    placement.set("A", 0, 0, rotated=True)  # A becomes 20 wide, 10 tall
    # A pin now (20,0)
    assert net_hpwl(netlist, net, placement) == 50


def test_single_pin_net_has_zero_hpwl():
    netlist = Netlist(
        [Block("A", 10, 10)], [Net("N", (Pin("A"),))], Outline(50, 50)
    )
    assert total_hpwl(netlist, Placement({"A": (5, 5)})) == 0


def test_clustered_generator_is_deterministic_and_scaled():
    a = generate_clustered_netlist(num_blocks=40, seed=7)
    b = generate_clustered_netlist(num_blocks=40, seed=7)
    c = generate_clustered_netlist(num_blocks=40, seed=8)
    assert [blk.width for blk in a.blocks] == [blk.width for blk in b.blocks]
    assert [blk.width for blk in a.blocks] != [blk.width for blk in c.blocks]
    assert len(a.nets) == 120
    assert a.utilization == pytest.approx(0.55, abs=0.02)
    assert all(2 <= len(net.pins) <= 5 for net in a.nets)


def test_generator_fixed_io_pads():
    netlist = generate_clustered_netlist(num_blocks=30, seed=3, fixed_blocks=8)
    assert len(netlist.fixed_blocks) == 8
    assert len(netlist.movable_blocks) == 30
    for pad in netlist.fixed_blocks:
        on_edge = (
            pad.fixed_x == 0
            or pad.fixed_y == 0
            or pad.fixed_x + pad.width == pytest.approx(100)
            or pad.fixed_y + pad.height == pytest.approx(100)
        )
        assert on_edge


def test_random_and_chain_generators():
    random_nl = generate_random_netlist(num_blocks=25, seed=1)
    assert len(random_nl) == 25
    chain = generate_chain_netlist(num_blocks=10, seed=1)
    assert len(chain.nets) == 9
    assert chain.degree("B0") == 1
    assert chain.degree("B5") == 2
    with pytest.raises(ValueError):
        generate_chain_netlist(num_blocks=1)
    with pytest.raises(ValueError):
        generate_clustered_netlist(num_blocks=10, utilization=1.5)
