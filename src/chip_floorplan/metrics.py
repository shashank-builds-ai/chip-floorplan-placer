"""Placement quality metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from .hpwl import net_hpwl, total_hpwl, total_overlap_area
from .models import Netlist, Placement, rect_overlap_area


@dataclass(frozen=True)
class PlacementMetrics:
    hpwl: float
    overlap_area: float
    overlap_pairs: int
    utilization: float
    bounding_box_area: float
    mean_net_hpwl: float
    max_net_hpwl: float
    is_legal: bool

    def summary(self) -> str:
        legal = "legal" if self.is_legal else f"ILLEGAL (overlap {self.overlap_area:.2f})"
        return (
            f"HPWL {self.hpwl:,.1f} | {legal} | "
            f"utilization {self.utilization:.1%} | "
            f"max net HPWL {self.max_net_hpwl:,.1f}"
        )


def overlap_pairs(netlist: Netlist, placement: Placement) -> Tuple[Tuple[str, str, float], ...]:
    """All overlapping block pairs as (id_a, id_b, overlap_area)."""
    ids = netlist.block_ids
    rects = {bid: placement.rect(netlist, bid) for bid in ids}
    pairs = []
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            area = rect_overlap_area(rects[a], rects[b])
            if area > 1e-9:
                pairs.append((a, b, area))
    return tuple(pairs)


def evaluate(netlist: Netlist, placement: Placement) -> PlacementMetrics:
    """Full-recompute metrics for a placement (the ground truth)."""
    placement.validate(netlist)
    hpwl = total_hpwl(netlist, placement)
    overlap = total_overlap_area(netlist, placement)
    pairs = overlap_pairs(netlist, placement)
    rects = [placement.rect(netlist, bid) for bid in netlist.block_ids]
    bbox_w = max(r[0] + r[2] for r in rects) - min(r[0] for r in rects)
    bbox_h = max(r[1] + r[3] for r in rects) - min(r[1] for r in rects)
    net_values = [net_hpwl(netlist, net, placement) for net in netlist.nets]
    return PlacementMetrics(
        hpwl=hpwl,
        overlap_area=overlap,
        overlap_pairs=len(pairs),
        utilization=netlist.utilization,
        bounding_box_area=bbox_w * bbox_h,
        mean_net_hpwl=sum(net_values) / len(net_values) if net_values else 0.0,
        max_net_hpwl=max(net_values) if net_values else 0.0,
        is_legal=overlap <= 1e-9,
    )
