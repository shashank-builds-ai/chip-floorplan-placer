"""Placement snapshot / SVG export / critical-net ranking tests."""

import json
import xml.etree.ElementTree as ET

import pytest

from chip_floorplan import (
    Block,
    Net,
    Netlist,
    Outline,
    Pin,
    Placement,
    critical_nets,
    placement_from_dict,
    placement_from_json,
    placement_to_dict,
    placement_to_json,
    placement_to_svg,
    total_hpwl,
)


def _netlist():
    blocks = [
        Block("A", 10, 10),
        Block("B", 10, 20),
        Block("PAD", 5, 5, fixed_x=0, fixed_y=45),
    ]
    nets = [
        Net("n_long", (Pin("A"), Pin("B")), weight=2.0),
        Net("n_short", (Pin("A"), Pin("PAD"))),
        Net("n_single", (Pin("B"),)),
    ]
    return Netlist(blocks, nets, Outline(100, 50))


def _placement():
    return Placement.from_mapping(
        {"A": (0, 0), "B": (80, 0), "PAD": (0, 45)},
        rotated={"B": True},
    )


def test_snapshot_round_trip_preserves_positions_rotation_and_hpwl():
    netlist, placement = _netlist(), _placement()
    restored = placement_from_json(netlist, placement_to_json(netlist, placement))
    assert restored.positions == placement.positions
    assert restored.is_rotated("B") is True
    assert restored.is_rotated("A") is False
    assert total_hpwl(netlist, restored) == pytest.approx(
        total_hpwl(netlist, placement)
    )


def test_snapshot_dict_is_versioned_and_carries_metrics():
    netlist, placement = _netlist(), _placement()
    data = placement_to_dict(netlist, placement)
    assert data["format"] == "chip-floorplan-placement"
    assert data["version"] == 1
    assert data["outline"] == {"width": 100, "height": 50}
    assert data["metrics"]["hpwl"] == pytest.approx(total_hpwl(netlist, placement))
    assert data["metrics"]["overlap_area"] == 0.0
    json.dumps(data)  # must be JSON-serializable as-is


def test_snapshot_rejects_wrong_format_version_and_outline():
    netlist, placement = _netlist(), _placement()
    data = placement_to_dict(netlist, placement)
    with pytest.raises(ValueError, match="not a"):
        placement_from_dict(netlist, {**data, "format": "other"})
    with pytest.raises(ValueError, match="version"):
        placement_from_dict(netlist, {**data, "version": 99})
    bad_outline = json.loads(placement_to_json(netlist, placement))
    bad_outline["outline"]["width"] = 200
    with pytest.raises(ValueError, match="outline"):
        placement_from_dict(netlist, bad_outline)


def test_snapshot_rejects_missing_unknown_and_bad_coordinates():
    netlist, placement = _netlist(), _placement()
    data = json.loads(placement_to_json(netlist, placement))
    missing = json.loads(placement_to_json(netlist, placement))
    del missing["blocks"]["A"]
    with pytest.raises(ValueError, match="missing"):
        placement_from_dict(netlist, missing)
    data["blocks"]["GHOST"] = {"x": 0, "y": 0}
    with pytest.raises(ValueError, match="unknown"):
        placement_from_dict(netlist, data)
    nan_data = json.loads(placement_to_json(netlist, placement))
    nan_data["blocks"]["A"]["x"] = float("nan")
    with pytest.raises(ValueError, match="non-finite|outside"):
        placement_from_dict(netlist, nan_data)
    with pytest.raises(ValueError, match="invalid"):
        placement_from_json(netlist, "{not json")


def test_svg_is_well_formed_with_blocks_nets_and_escaped_labels():
    netlist = Netlist(
        [Block("A<B", 10, 10), Block("B", 10, 10)],
        [Net("n&1", (Pin("A<B"), Pin("B")))],
        Outline(100, 50),
    )
    placement = Placement.from_mapping({"A<B": (0, 0), "B": (80, 40)})
    svg = placement_to_svg(netlist, placement, width_px=400)
    root = ET.fromstring(svg)  # raises if escaping is broken
    assert root.tag.endswith("svg")
    assert "A&lt;B" in svg and "n&amp;1" in svg
    assert "HPWL" in svg and "legal" in svg
    # outline + 1 net bbox + 2 blocks
    assert svg.count("<rect") == 4
    no_nets = placement_to_svg(netlist, placement, show_nets=False, show_labels=False)
    assert no_nets.count("<rect") == 3
    assert "<text" in no_nets  # footer caption remains


def test_svg_flips_y_axis_and_rejects_bad_width():
    netlist, placement = _netlist(), _placement()
    svg = placement_to_svg(netlist, placement, width_px=100, show_nets=False)
    # PAD sits at die y=45..50 (top edge) -> SVG y must be 0.
    assert 'y="0.0"' in svg
    with pytest.raises(ValueError, match="width_px"):
        placement_to_svg(netlist, placement, width_px=0)


def test_critical_nets_ranked_by_contribution_with_shares():
    netlist, placement = _netlist(), _placement()
    ranked = critical_nets(netlist, placement, top=10)
    assert [r.net_id for r in ranked][0] == "n_long"  # weight 2, longest span
    assert ranked[-1].net_id == "n_single"
    assert ranked[-1].hpwl == 0.0
    assert sum(r.share for r in ranked) == pytest.approx(1.0)
    assert ranked[0].pin_count == 2
    assert ranked[0].span_x > ranked[0].span_y
    assert len(critical_nets(netlist, placement, top=1)) == 1
    with pytest.raises(ValueError, match="top"):
        critical_nets(netlist, placement, top=0)


def test_critical_nets_zero_total_gives_zero_shares():
    netlist = Netlist(
        [Block("A", 10, 10)], [Net("only", (Pin("A"),))], Outline(20, 20)
    )
    ranked = critical_nets(netlist, Placement.from_mapping({"A": (0, 0)}))
    assert ranked[0].hpwl == 0.0 and ranked[0].share == 0.0
