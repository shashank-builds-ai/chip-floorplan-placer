"""Half-perimeter wirelength (HPWL) and incremental cost evaluation.

HPWL of a net is half the perimeter of the bounding box of its pins:
``(max_x - min_x) + (max_y - min_y)``, scaled by the net weight. It is
the standard first-order wirelength estimate used by placement tools
before routing exists.

:class:`IncrementalEvaluator` is the engine the annealer runs on. A move
that touches one or two blocks only changes the HPWL of nets incident to
those blocks and the overlap of pairs involving them, so a move delta
costs O(degree + neighbours) instead of O(nets + blocks^2) for a full
recompute. Overlap neighbours are found through a uniform spatial grid,
and each block's current overlap contribution is cached so a single-block
move never re-scores the block's old position.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Set, Tuple

from .models import Net, Netlist, Placement, Rect, rect_overlap_area

# A move by block index: (x, y, rotated)
IndexMove = Tuple[float, float, bool]


def net_hpwl(netlist: Netlist, net: Net, placement: Placement) -> float:
    """Weighted HPWL of a single net under ``placement``."""
    xs = []
    ys = []
    for pin in net.pins:
        px, py = placement.pin_xy(netlist, pin)
        xs.append(px)
        ys.append(py)
    return net.weight * ((max(xs) - min(xs)) + (max(ys) - min(ys)))


def total_hpwl(netlist: Netlist, placement: Placement) -> float:
    """Weighted HPWL summed over every net (full recompute)."""
    return sum(net_hpwl(netlist, net, placement) for net in netlist.nets)


def total_overlap_area(netlist: Netlist, placement: Placement) -> float:
    """Total pairwise block-overlap area (full O(n^2) recompute)."""
    rects = [placement.rect(netlist, bid) for bid in netlist.block_ids]
    total = 0.0
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            total += rect_overlap_area(rects[i], rects[j])
    return total


@dataclass(frozen=True)
class MoveDelta:
    """Cost change of a proposed move, computed without applying it."""

    hpwl_delta: float
    overlap_delta: float
    cost_delta: float
    # Internal bookkeeping so apply does not recompute net values.
    _new_net_hpwl: Tuple[Tuple[int, float], ...] = ()
    # Per-pair overlap changes, so apply can maintain the overlap cache.
    _pair_changes: Tuple[Tuple[int, int, float], ...] = ()


class IncrementalEvaluator:
    """Maintains HPWL + overlap cost under incremental block moves.

    Cost is ``hpwl + overlap_weight * overlap_area``. ``overlap_weight``
    converts area into wirelength-equivalent units; the placer derives a
    scale-free default from the mean block size.

    The public :meth:`delta` / :meth:`apply` take moves keyed by block
    id and validate them. :meth:`delta_by_index` / :meth:`apply_by_index`
    are the same operations keyed by block index (position in
    ``netlist.block_ids``) without validation — the annealer's hot path.
    """

    def __init__(
        self,
        netlist: Netlist,
        placement: Placement,
        overlap_weight: float = 1.0,
    ) -> None:
        if overlap_weight < 0 or not math.isfinite(overlap_weight):
            raise ValueError("overlap_weight must be a finite number >= 0")
        placement.validate(netlist)
        self.netlist = netlist
        self.overlap_weight = float(overlap_weight)

        self._ids: List[str] = list(netlist.block_ids)
        self._index: Dict[str, int] = {bid: i for i, bid in enumerate(self._ids)}
        n = len(self._ids)
        self._x = [0.0] * n
        self._y = [0.0] * n
        self._w = [0.0] * n
        self._h = [0.0] * n
        self._rot = [False] * n
        for bid, i in self._index.items():
            x, y, w, h = placement.rect(netlist, bid)
            self._x[i], self._y[i], self._w[i], self._h[i] = x, y, w, h
            self._rot[i] = placement.is_rotated(bid)

        # Nets flattened to (block_index, fx, fy) pin tuples.
        self._net_pins: List[Tuple[Tuple[int, float, float], ...]] = []
        self._net_weight: List[float] = []
        self._block_nets: List[List[int]] = [[] for _ in range(n)]
        for net_idx, net in enumerate(netlist.nets):
            pins = tuple(
                (self._index[pin.block_id], pin.fx, pin.fy) for pin in net.pins
            )
            self._net_pins.append(pins)
            self._net_weight.append(net.weight)
            for block_idx in {p[0] for p in pins}:
                self._block_nets[block_idx].append(net_idx)

        self._net_hpwl = [self._compute_net_hpwl(i, None) for i in range(len(self._net_pins))]
        self._hpwl = sum(self._net_hpwl)

        # Uniform spatial grid over the outline for overlap candidates.
        outline = netlist.outline
        mean_linear = (sum(w * h for w, h in zip(self._w, self._h)) / n) ** 0.5
        self._cell = max(mean_linear, outline.width / 64.0, outline.height / 64.0)
        self._grid: Dict[Tuple[int, int], Set[int]] = {}
        for i in range(n):
            self._grid_add(i)
        self._overlap = 0.0
        self._overlap_of = [0.0] * n
        for i in range(n):
            for j in self._candidates(self._rect(i)):
                if j > i:
                    area = rect_overlap_area(self._rect(i), self._rect(j))
                    self._overlap += area
                    self._overlap_of[i] += area
                    self._overlap_of[j] += area

    # -- state accessors -------------------------------------------------
    @property
    def hpwl(self) -> float:
        return self._hpwl

    @property
    def overlap_area(self) -> float:
        return self._overlap

    @property
    def cost(self) -> float:
        return self._hpwl + self.overlap_weight * self._overlap

    @property
    def block_ids(self) -> List[str]:
        return self._ids

    def index_of(self, block_id: str) -> int:
        return self._index[block_id]

    def placement(self) -> Placement:
        return Placement(
            {bid: (self._x[i], self._y[i]) for bid, i in self._index.items()},
            {bid: self._rot[i] for bid, i in self._index.items()},
        )

    def snapshot(self) -> Tuple[List[float], List[float], List[bool]]:
        """Cheap copy of positions/orientations (for best-state tracking)."""
        return (self._x[:], self._y[:], self._rot[:])

    def placement_from_snapshot(
        self, snapshot: Tuple[List[float], List[float], List[bool]]
    ) -> Placement:
        xs, ys, rots = snapshot
        return Placement(
            {bid: (xs[i], ys[i]) for bid, i in self._index.items()},
            {bid: rots[i] for bid, i in self._index.items()},
        )

    def rect_of(self, block_id: str) -> Rect:
        return self._rect(self._index[block_id])

    def rect_by_index(self, i: int) -> Rect:
        return (self._x[i], self._y[i], self._w[i], self._h[i])

    def is_rotated(self, block_id: str) -> bool:
        return self._rot[self._index[block_id]]

    def overlap_of(self, block_id: str) -> float:
        """Cached total overlap area involving one block."""
        return self._overlap_of[self._index[block_id]]

    def net_hpwl_values(self) -> Tuple[float, ...]:
        return tuple(self._net_hpwl)

    def set_overlap_weight(self, weight: float) -> None:
        if weight < 0 or not math.isfinite(weight):
            raise ValueError("overlap_weight must be a finite number >= 0")
        self.overlap_weight = float(weight)

    # -- internals --------------------------------------------------------
    def _rect(self, i: int) -> Rect:
        return (self._x[i], self._y[i], self._w[i], self._h[i])

    def _cells_for(self, x: float, y: float, w: float, h: float):
        cell = self._cell
        cx0 = int(x // cell)
        cy0 = int(y // cell)
        cx1 = int((x + w) // cell)
        cy1 = int((y + h) // cell)
        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                yield (cx, cy)

    def _grid_add(self, i: int) -> None:
        for cell in self._cells_for(self._x[i], self._y[i], self._w[i], self._h[i]):
            self._grid.setdefault(cell, set()).add(i)

    def _grid_remove(self, i: int) -> None:
        for cell in self._cells_for(self._x[i], self._y[i], self._w[i], self._h[i]):
            bucket = self._grid.get(cell)
            if bucket is not None:
                bucket.discard(i)

    def _candidates(self, rect: Rect) -> Set[int]:
        found: Set[int] = set()
        grid = self._grid
        for cell in self._cells_for(*rect):
            bucket = grid.get(cell)
            if bucket:
                found.update(bucket)
        return found

    def _compute_net_hpwl(
        self, net_idx: int, overrides: Optional[Dict[int, Rect]]
    ) -> float:
        X, Y, W, H = self._x, self._y, self._w, self._h
        min_x = min_y = math.inf
        max_x = max_y = -math.inf
        for block_idx, fx, fy in self._net_pins[net_idx]:
            if overrides is not None and block_idx in overrides:
                x, y, w, h = overrides[block_idx]
            else:
                x, y, w, h = X[block_idx], Y[block_idx], W[block_idx], H[block_idx]
            px = x + fx * w
            py = y + fy * h
            if px < min_x:
                min_x = px
            if px > max_x:
                max_x = px
            if py < min_y:
                min_y = py
            if py > max_y:
                max_y = py
        return self._net_weight[net_idx] * ((max_x - min_x) + (max_y - min_y))

    # -- move evaluation (index-keyed hot path) -----------------------------
    def delta_by_index(self, moves: Dict[int, IndexMove]) -> MoveDelta:
        """Cost delta of index-keyed moves; assumes moves are valid."""
        if not moves:
            return MoveDelta(0.0, 0.0, 0.0)
        if len(moves) == 1:
            (i, (x, y, rotated)), = moves.items()
            return self._delta_single(i, x, y, rotated)
        X, Y, W, H = self._x, self._y, self._w, self._h
        blocks = self.netlist.blocks
        overrides: Dict[int, Rect] = {}
        for i, (x, y, rotated) in moves.items():
            block = blocks[i]
            w, h = (block.height, block.width) if rotated else (block.width, block.height)
            overrides[i] = (x, y, w, h)

        # HPWL: only nets incident to moved blocks can change.
        affected: Set[int] = set()
        for i in moves:
            affected.update(self._block_nets[i])
        hpwl_delta = 0.0
        new_values: List[Tuple[int, float]] = []
        net_hpwl_cache = self._net_hpwl
        for net_idx in affected:
            new_value = self._compute_net_hpwl(net_idx, overrides)
            hpwl_delta += new_value - net_hpwl_cache[net_idx]
            new_values.append((net_idx, new_value))

        # Overlap: only pairs involving a moved block can change. Old
        # pair areas are recomputed only for candidate partners; the
        # per-block cache is maintained in apply via _pair_changes.
        moved = set(moves)
        overlap_delta = 0.0
        pair_changes: List[Tuple[int, int, float]] = []
        seen: Set[Tuple[int, int]] = set()
        for i in moved:
            nx, ny, nw, nh = overrides[i]
            ox, oy, ow, oh = X[i], Y[i], W[i], H[i]
            partners = self._candidates((nx, ny, nw, nh))
            partners.update(self._candidates((ox, oy, ow, oh)))
            partners.update(moved)
            partners.discard(i)
            for j in partners:
                pair = (i, j) if i < j else (j, i)
                if pair in seen:
                    continue
                seen.add(pair)
                # New overlap of the pair.
                jx, jy, jw, jh = overrides.get(j, (X[j], Y[j], W[j], H[j]))
                dx = (nx + nw if nx + nw < jx + jw else jx + jw) - (nx if nx > jx else jx)
                if dx > 0:
                    dy = (ny + nh if ny + nh < jy + jh else jy + jh) - (ny if ny > jy else jy)
                    new_area = dx * dy if dy > 0 else 0.0
                else:
                    new_area = 0.0
                # Old overlap of the pair.
                dx = (ox + ow if ox + ow < X[j] + W[j] else X[j] + W[j]) - (ox if ox > X[j] else X[j])
                if dx > 0:
                    dy = (oy + oh if oy + oh < Y[j] + H[j] else Y[j] + H[j]) - (oy if oy > Y[j] else Y[j])
                    old_area = dx * dy if dy > 0 else 0.0
                else:
                    old_area = 0.0
                change = new_area - old_area
                if change != 0.0:
                    overlap_delta += change
                    pair_changes.append((pair[0], pair[1], change))

        cost_delta = hpwl_delta + self.overlap_weight * overlap_delta
        return MoveDelta(
            hpwl_delta, overlap_delta, cost_delta, tuple(new_values), tuple(pair_changes)
        )

    def _delta_single(self, i: int, x: float, y: float, rotated: bool) -> MoveDelta:
        """Fast path for the common one-block move (displace/rotate)."""
        X, Y, W, H = self._x, self._y, self._w, self._h
        block = self.netlist.blocks[i]
        nw, nh = (block.height, block.width) if rotated else (block.width, block.height)
        ox, oy, ow, oh = X[i], Y[i], W[i], H[i]

        hpwl_delta = 0.0
        new_values: List[Tuple[int, float]] = []
        for net_idx in self._block_nets[i]:
            min_x = min_y = math.inf
            max_x = max_y = -math.inf
            for block_idx, fx, fy in self._net_pins[net_idx]:
                if block_idx == i:
                    px = x + fx * nw
                    py = y + fy * nh
                else:
                    px = X[block_idx] + fx * W[block_idx]
                    py = Y[block_idx] + fy * H[block_idx]
                if px < min_x:
                    min_x = px
                if px > max_x:
                    max_x = px
                if py < min_y:
                    min_y = py
                if py > max_y:
                    max_y = py
            new_value = self._net_weight[net_idx] * ((max_x - min_x) + (max_y - min_y))
            hpwl_delta += new_value - self._net_hpwl[net_idx]
            new_values.append((net_idx, new_value))

        partners = self._candidates((x, y, nw, nh))
        partners.update(self._candidates((ox, oy, ow, oh)))
        partners.discard(i)
        overlap_delta = 0.0
        pair_changes: List[Tuple[int, int, float]] = []
        nx2, ny2 = x + nw, y + nh
        ox2, oy2 = ox + ow, oy + oh
        for j in partners:
            jx, jy, jw, jh = X[j], Y[j], W[j], H[j]
            jx2, jy2 = jx + jw, jy + jh
            dx = (nx2 if nx2 < jx2 else jx2) - (x if x > jx else jx)
            if dx > 0:
                dy = (ny2 if ny2 < jy2 else jy2) - (y if y > jy else jy)
                new_area = dx * dy if dy > 0 else 0.0
            else:
                new_area = 0.0
            dx = (ox2 if ox2 < jx2 else jx2) - (ox if ox > jx else jx)
            if dx > 0:
                dy = (oy2 if oy2 < jy2 else jy2) - (oy if oy > jy else jy)
                old_area = dx * dy if dy > 0 else 0.0
            else:
                old_area = 0.0
            change = new_area - old_area
            if change != 0.0:
                overlap_delta += change
                pair_changes.append((i, j, change) if i < j else (j, i, change))

        cost_delta = hpwl_delta + self.overlap_weight * overlap_delta
        return MoveDelta(
            hpwl_delta, overlap_delta, cost_delta, tuple(new_values), tuple(pair_changes)
        )

    def apply_by_index(
        self, moves: Dict[int, IndexMove], delta: Optional[MoveDelta] = None
    ) -> MoveDelta:
        if delta is None:
            delta = self.delta_by_index(moves)
        blocks = self.netlist.blocks
        for i, (x, y, rotated) in moves.items():
            self._grid_remove(i)
            block = blocks[i]
            w, h = (block.height, block.width) if rotated else (block.width, block.height)
            self._x[i], self._y[i], self._w[i], self._h[i] = x, y, w, h
            self._rot[i] = rotated
            self._grid_add(i)
        for net_idx, value in delta._new_net_hpwl:
            self._net_hpwl[net_idx] = value
        for a, b, change in delta._pair_changes:
            self._overlap_of[a] += change
            self._overlap_of[b] += change
        self._hpwl += delta.hpwl_delta
        self._overlap += delta.overlap_delta
        if -1e-9 < self._overlap < 0.0:
            self._overlap = 0.0
        return delta

    # -- move evaluation (id-keyed, validating) ------------------------------
    def _normalise_moves(
        self, moves: Mapping[str, Tuple[float, ...]]
    ) -> Dict[int, IndexMove]:
        outline = self.netlist.outline
        normalised: Dict[int, IndexMove] = {}
        for block_id, move in moves.items():
            if block_id not in self._index:
                raise ValueError(f"unknown block {block_id!r}")
            block = self.netlist.block(block_id)
            if block.is_fixed:
                raise ValueError(f"block {block_id!r} is fixed and cannot move")
            if len(move) == 2:
                x, y = move
                rotated = self._rot[self._index[block_id]]
            elif len(move) == 3:
                x, y, rotated = move  # type: ignore[assignment]
            else:
                raise ValueError("a move must be (x, y) or (x, y, rotated)")
            if rotated and not block.rotatable:
                raise ValueError(f"block {block_id!r} is not rotatable")
            w, h = block.dims(bool(rotated))
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError("move coordinates must be finite")
            if x < -1e-9 or y < -1e-9 or x + w > outline.width + 1e-9 or y + h > outline.height + 1e-9:
                raise ValueError(
                    f"move of {block_id!r} to ({x}, {y}) leaves the fixed outline"
                )
            normalised[self._index[block_id]] = (float(x), float(y), bool(rotated))
        return normalised

    def delta(self, moves: Mapping[str, Tuple[float, ...]]) -> MoveDelta:
        """Cost delta of ``moves`` (keyed by block id) without applying."""
        return self.delta_by_index(self._normalise_moves(moves))

    def apply(
        self,
        moves: Mapping[str, Tuple[float, ...]],
        delta: Optional[MoveDelta] = None,
    ) -> MoveDelta:
        """Apply id-keyed ``moves``, updating cached cost incrementally."""
        return self.apply_by_index(self._normalise_moves(moves), delta)
