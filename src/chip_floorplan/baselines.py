"""Baseline placers the annealer is measured against.

- :func:`random_placement` — uniform random positions (overlaps allowed).
  Its HPWL is a *lower bound flattered by illegality*: overlapping blocks
  can sit on top of their neighbours, so beating it with a legal
  placement is a meaningful bar.
- :func:`greedy_placement` — constructive placement: blocks are placed
  one at a time, most-connected-to-already-placed first, each at the
  candidate position minimising incremental HPWL to placed neighbours
  plus a heavy overlap penalty.
- :func:`shelf_placement` — simple row packing in degree order; always
  legal when it fits, wirelength-oblivious.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Set, Tuple

from .models import Netlist, Placement, Rect, rect_overlap_area


def _fixed_positions(netlist: Netlist, placement: Placement) -> None:
    for block in netlist.fixed_blocks:
        assert block.fixed_x is not None and block.fixed_y is not None
        placement.set(block.block_id, block.fixed_x, block.fixed_y, rotated=False)


def random_placement(netlist: Netlist, seed: int = 0) -> Placement:
    """Uniform random legal-outline positions (overlap not prevented)."""
    rng = random.Random(seed)
    outline = netlist.outline
    placement = Placement()
    _fixed_positions(netlist, placement)
    for block in netlist.movable_blocks:
        rotated = block.rotatable and rng.random() < 0.5
        w, h = block.dims(rotated)
        x = rng.uniform(0.0, outline.width - w)
        y = rng.uniform(0.0, outline.height - h)
        placement.set(block.block_id, x, y, rotated=rotated)
    return placement


def shelf_placement(netlist: Netlist) -> Placement:
    """Row ("shelf") packing, highest-degree blocks first.

    Raises ValueError if the rows overflow the fixed outline.
    """
    outline = netlist.outline
    placement = Placement()
    _fixed_positions(netlist, placement)
    ordered = sorted(
        netlist.movable_blocks, key=lambda b: (-netlist.degree(b.block_id), b.block_id)
    )
    x = y = shelf_h = 0.0
    for block in ordered:
        w, h = block.width, block.height
        if x + w > outline.width:
            x = 0.0
            y += shelf_h
            shelf_h = 0.0
        if y + h > outline.height:
            raise ValueError("shelf packing does not fit the fixed outline")
        placement.set(block.block_id, x, y, rotated=False)
        x += w
        shelf_h = max(shelf_h, h)
    return placement


def greedy_placement(
    netlist: Netlist,
    seed: int = 0,
    grid_steps: int = 20,
    overlap_weight: Optional[float] = None,
) -> Placement:
    """Constructive greedy placement minimising incremental HPWL.

    At each step the unplaced block with the most nets to placed blocks
    (ties: highest degree) is put at the best candidate position:
    a ``grid_steps`` x ``grid_steps`` lattice of centres, positions
    hugging its placed neighbours, and the centroid of those neighbours.
    Scoring counts, for every net touching the block and at least one
    placed block, the bounding box the candidate would create, plus
    ``overlap_weight`` times overlap area with placed blocks (found via
    a spatial grid, not an all-pairs scan).
    """
    if grid_steps < 2:
        raise ValueError("grid_steps must be >= 2")
    rng = random.Random(seed)
    outline = netlist.outline
    if overlap_weight is None:
        mean_linear = (netlist.total_block_area / len(netlist)) ** 0.5
        overlap_weight = 30.0 / max(mean_linear, 1e-9)

    placement = Placement()
    _fixed_positions(netlist, placement)
    placed: Set[str] = {b.block_id for b in netlist.fixed_blocks}

    # Spatial grid of placed rects for overlap queries.
    mean_linear = (netlist.total_block_area / len(netlist)) ** 0.5
    cell = max(mean_linear, outline.width / 64.0)
    buckets: Dict[Tuple[int, int], List[Rect]] = {}

    def bucket_add(rect: Rect) -> None:
        x, y, w, h = rect
        for cx in range(int(x // cell), int((x + w) // cell) + 1):
            for cy in range(int(y // cell), int((y + h) // cell) + 1):
                buckets.setdefault((cx, cy), []).append(rect)

    def overlap_with_placed(rect: Rect) -> float:
        x, y, w, h = rect
        seen: Set[int] = set()
        total = 0.0
        for cx in range(int(x // cell), int((x + w) // cell) + 1):
            for cy in range(int(y // cell), int((y + h) // cell) + 1):
                for other in buckets.get((cx, cy), ()):  # type: ignore[arg-type]
                    if id(other) in seen:
                        continue
                    seen.add(id(other))
                    total += rect_overlap_area(rect, other)
        return total

    for bid in placed:
        bucket_add(placement.rect(netlist, bid))

    neighbours: Dict[str, Set[str]] = {bid: set() for bid in netlist.block_ids}
    for net in netlist.nets:
        for a in net.block_ids:
            neighbours[a].update(b for b in net.block_ids if b != a)

    remaining: Set[str] = {b.block_id for b in netlist.movable_blocks}
    while remaining:
        block_id = max(
            sorted(remaining),
            key=lambda bid: (
                len(neighbours[bid] & placed),
                netlist.degree(bid),
                rng.random(),
            ),
        )
        block = netlist.block(block_id)
        remaining.discard(block_id)

        # Per net touching this block: placed-pin bbox + own pin offsets.
        net_terms: List[Tuple[float, float, float, float, float, List[Tuple[float, float]]]] = []
        for net in netlist.nets_of(block_id):
            pts = [
                placement.pin_xy(netlist, pin)
                for pin in net.pins
                if pin.block_id in placed
            ]
            if not pts:
                continue
            own = [(pin.fx, pin.fy) for pin in net.pins if pin.block_id == block_id]
            net_terms.append(
                (
                    net.weight,
                    min(p[0] for p in pts),
                    max(p[0] for p in pts),
                    min(p[1] for p in pts),
                    max(p[1] for p in pts),
                    own,
                )
            )

        candidates: List[Tuple[float, float]] = [
            (
                outline.width * gx / (grid_steps - 1),
                outline.height * gy / (grid_steps - 1),
            )
            for gx in range(grid_steps)
            for gy in range(grid_steps)
        ]
        placed_neighbours = neighbours[block_id] & placed
        for bid in sorted(placed_neighbours):
            nx, ny, nw, nh = placement.rect(netlist, bid)
            candidates.extend(
                [
                    (nx + nw + block.width / 2, ny + nh / 2),
                    (nx - block.width / 2, ny + nh / 2),
                    (nx + nw / 2, ny + nh + block.height / 2),
                    (nx + nw / 2, ny - block.height / 2),
                ]
            )
        if placed_neighbours:
            centres = []
            for bid in placed_neighbours:
                nx, ny, nw, nh = placement.rect(netlist, bid)
                centres.append((nx + nw / 2, ny + nh / 2))
            candidates.append(
                (
                    sum(c[0] for c in centres) / len(centres),
                    sum(c[1] for c in centres) / len(centres),
                )
            )
        else:
            candidates = [(outline.width / 2, outline.height / 2)]

        best: Optional[Tuple[float, float, float, bool]] = None
        orientations = [False, True] if block.rotatable and block.width != block.height else [False]
        for rotated in orientations:
            w, h = block.dims(rotated)
            for cx, cy in candidates:
                x = min(max(cx - w / 2, 0.0), outline.width - w)
                y = min(max(cy - h / 2, 0.0), outline.height - h)
                rect = (x, y, w, h)
                score = overlap_weight * overlap_with_placed(rect)
                for weight, min_x, max_x, min_y, max_y, own in net_terms:
                    lo_x, hi_x, lo_y, hi_y = min_x, max_x, min_y, max_y
                    for fx, fy in own:
                        px, py = x + fx * w, y + fy * h
                        if px < lo_x:
                            lo_x = px
                        if px > hi_x:
                            hi_x = px
                        if py < lo_y:
                            lo_y = py
                        if py > hi_y:
                            hi_y = py
                    score += weight * ((hi_x - lo_x) + (hi_y - lo_y))
                if best is None or score < best[0]:
                    best = (score, x, y, rotated)
        assert best is not None
        _, bx, by, brot = best
        placement.set(block_id, bx, by, rotated=brot)
        placed.add(block_id)
        bucket_add(placement.rect(netlist, block_id))
    return placement
