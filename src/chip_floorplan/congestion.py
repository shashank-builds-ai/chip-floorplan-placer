"""Routing-congestion estimate: a demand grid over the die.

Before a router exists, placers estimate congestion from net bounding
boxes: every net is assumed to spread its routing demand over the grid
cells its bounding box covers (the same family of estimate as RUDY-style
probabilistic congestion maps). Cells where many bounding boxes stack up
are predicted hotspots; demand above a per-cell ``capacity`` is overflow
the router would have to detour around.

Demand is split into horizontal / vertical components in proportion to
the bounding box's aspect, mirroring how horizontal and vertical routing
tracks are separate resources.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from .models import Netlist, Placement

_HEAT_CHARS = " .:-=+*#%@"


@dataclass(frozen=True)
class CongestionGrid:
    """Per-cell routing demand. ``demand[row][col]``, row 0 = bottom."""

    demand: Tuple[Tuple[float, ...], ...]
    horizontal: Tuple[Tuple[float, ...], ...]
    vertical: Tuple[Tuple[float, ...], ...]
    capacity: float

    @property
    def rows(self) -> int:
        return len(self.demand)

    @property
    def cols(self) -> int:
        return len(self.demand[0]) if self.demand else 0

    @property
    def peak_demand(self) -> float:
        return max((max(row) for row in self.demand), default=0.0)

    @property
    def mean_demand(self) -> float:
        cells = [v for row in self.demand for v in row]
        return sum(cells) / len(cells) if cells else 0.0

    @property
    def total_demand(self) -> float:
        return sum(sum(row) for row in self.demand)

    @property
    def overflow(self) -> float:
        """Total demand above capacity, summed over cells."""
        return sum(max(0.0, v - self.capacity) for row in self.demand for v in row)

    @property
    def overflow_cells(self) -> int:
        return sum(1 for row in self.demand for v in row if v > self.capacity)

    @property
    def peak_to_mean(self) -> float:
        mean = self.mean_demand
        return self.peak_demand / mean if mean > 0 else 0.0

    def hotspots(self, limit: int = 5) -> List[Tuple[int, int, float]]:
        """Hottest cells as (row, col, demand), hottest first."""
        cells = [
            (r, c, self.demand[r][c])
            for r in range(self.rows)
            for c in range(self.cols)
        ]
        cells.sort(key=lambda cell: -cell[2])
        return cells[:limit]

    def render_ascii(self) -> str:
        """Heatmap as text, top row of the die first."""
        peak = self.peak_demand or 1.0
        lines = []
        for row in reversed(self.demand):
            chars = []
            for value in row:
                level = int((value / peak) * (len(_HEAT_CHARS) - 1))
                chars.append(_HEAT_CHARS[min(level, len(_HEAT_CHARS) - 1)])
            lines.append("".join(chars))
        return "\n".join(lines)


def congestion_grid(
    netlist: Netlist,
    placement: Placement,
    cols: int = 16,
    rows: int = 16,
    capacity: Optional[float] = None,
) -> CongestionGrid:
    """Bounding-box routing-demand estimate for a placement.

    ``capacity`` is the per-cell demand the router can absorb; when
    omitted it defaults to 1.5x the mean cell demand, so overflow is
    comparable across netlist sizes.
    """
    if cols < 1 or rows < 1:
        raise ValueError("cols and rows must be >= 1")
    if capacity is not None and capacity <= 0:
        raise ValueError("capacity must be > 0")
    placement.validate(netlist)
    outline = netlist.outline
    cell_w = outline.width / cols
    cell_h = outline.height / rows
    demand = [[0.0] * cols for _ in range(rows)]
    horizontal = [[0.0] * cols for _ in range(rows)]
    vertical = [[0.0] * cols for _ in range(rows)]

    for net in netlist.nets:
        pts = [placement.pin_xy(netlist, pin) for pin in net.pins]
        min_x = min(p[0] for p in pts)
        max_x = max(p[0] for p in pts)
        min_y = min(p[1] for p in pts)
        max_y = max(p[1] for p in pts)
        c0 = min(cols - 1, max(0, int(min_x // cell_w)))
        c1 = min(cols - 1, max(0, int(max_x // cell_w)))
        r0 = min(rows - 1, max(0, int(min_y // cell_h)))
        r1 = min(rows - 1, max(0, int(max_y // cell_h)))
        bbox_w = max_x - min_x
        bbox_h = max_y - min_y
        span = bbox_w + bbox_h
        # A point net still needs a via/track stub in its cell.
        h_share = bbox_w / span if span > 0 else 0.5
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                demand[r][c] += net.weight
                horizontal[r][c] += net.weight * h_share
                vertical[r][c] += net.weight * (1.0 - h_share)

    if capacity is None:
        mean = sum(sum(row) for row in demand) / (rows * cols)
        capacity = 1.5 * mean if mean > 0 else 1.0
    freeze = lambda grid: tuple(tuple(row) for row in grid)  # noqa: E731
    return CongestionGrid(freeze(demand), freeze(horizontal), freeze(vertical), capacity)
