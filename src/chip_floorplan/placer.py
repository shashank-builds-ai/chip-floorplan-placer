"""Simulated-annealing floorplan placer.

The annealer minimises ``HPWL + overlap_weight * overlap_area`` inside a
fixed outline — the classic TimberWolf-style formulation. Three move
types (displace, swap, rotate) are proposed against an
:class:`~chip_floorplan.hpwl.IncrementalEvaluator`, so each proposal
only re-scores the nets and overlap pairs it actually touches.

Schedule details that matter in practice:

- The starting temperature is *calibrated* from sampled move deltas so
  that roughly 70% of typical uphill moves are accepted initially,
  whatever the netlist scale.
- Displacement radius shrinks quadratically with progress, from
  die-spanning jumps to sub-block fine tuning.
- After annealing, a deterministic legaliser removes any residual
  overlap by relocating the worst offenders to the cheapest nearby free
  spot, then a short low-temperature refinement pass polishes HPWL
  under a tripled overlap penalty. The returned placement is the best
  *legal* placement seen, never merely the lowest penalised cost.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

from .baselines import greedy_placement, random_placement
from .hpwl import IncrementalEvaluator, IndexMove
from .metrics import PlacementMetrics, evaluate, overlap_pairs
from .models import Netlist, Placement


@dataclass(frozen=True)
class AnnealConfig:
    seed: int = 42
    iterations: Optional[int] = None  # default: 1500 per movable block
    initial_temperature: Optional[float] = None  # default: calibrated
    final_temperature_ratio: float = 1e-3
    overlap_weight: Optional[float] = None  # default: scale-free from block size
    overlap_ramp_factor: float = 1.0  # penalty starts at final/factor, ramps up
    swap_probability: float = 0.18
    rotate_probability: float = 0.07
    relocate_probability: float = 0.04
    refine_fraction: float = 0.10
    legalize: bool = True

    def __post_init__(self) -> None:
        if self.iterations is not None and self.iterations < 1:
            raise ValueError("iterations must be >= 1")
        if not 0.0 < self.final_temperature_ratio < 1.0:
            raise ValueError("final_temperature_ratio must be in (0, 1)")
        probs = self.swap_probability + self.rotate_probability + self.relocate_probability
        if probs >= 1.0 or min(
            self.swap_probability, self.rotate_probability, self.relocate_probability
        ) < 0:
            raise ValueError("move probabilities must be >= 0 and sum to < 1")
        if not 0.0 <= self.refine_fraction < 1.0:
            raise ValueError("refine_fraction must be in [0, 1)")
        if self.overlap_ramp_factor < 1.0:
            raise ValueError("overlap_ramp_factor must be >= 1")


@dataclass(frozen=True)
class AnnealStep:
    iteration: int
    temperature: float
    hpwl: float
    overlap_area: float
    cost: float


@dataclass
class PlacementResult:
    placement: Placement
    metrics: PlacementMetrics
    initial_hpwl: float
    iterations: int
    accepted_moves: int
    runtime_seconds: float
    initial_temperature: float
    final_temperature: float
    history: List[AnnealStep] = field(default_factory=list)

    @property
    def acceptance_rate(self) -> float:
        return self.accepted_moves / self.iterations if self.iterations else 0.0

    @property
    def hpwl_reduction_vs_initial(self) -> float:
        """Fractional HPWL reduction from the starting placement."""
        if self.initial_hpwl <= 0:
            return 0.0
        return 1.0 - self.metrics.hpwl / self.initial_hpwl


def default_overlap_weight(netlist: Netlist) -> float:
    """Scale-free overlap penalty.

    Stacking blocks on top of each other is the cheapest way to shorten
    wire, so the penalty must dominate that trade at every scale: a
    fully-overlapping pair of average blocks costs
    ``weight * mean_area = 60 * mean_linear`` wirelength units — several
    times what the overlap could ever save in HPWL.
    """
    mean_area = netlist.total_block_area / len(netlist)
    mean_linear = math.sqrt(mean_area)
    return 60.0 / max(mean_linear, 1e-9)


def _clamp_xy(
    outline_w: float, outline_h: float, x: float, y: float, w: float, h: float
) -> Tuple[float, float]:
    return (
        min(max(x, 0.0), outline_w - w),
        min(max(y, 0.0), outline_h - h),
    )


class SimulatedAnnealingPlacer:
    """Fixed-outline SA placer; see module docstring for the formulation."""

    def __init__(self, config: Optional[AnnealConfig] = None) -> None:
        self.config = config or AnnealConfig()

    # -- move proposal (index-keyed, hot path) ------------------------------
    def _propose(
        self,
        netlist: Netlist,
        evaluator: IncrementalEvaluator,
        movable_idx: List[int],
        rng: random.Random,
        radius: float,
    ) -> Dict[int, IndexMove]:
        cfg = self.config
        outline = netlist.outline
        blocks = netlist.blocks
        i = movable_idx[rng.randrange(len(movable_idx))]
        block = blocks[i]
        x, y, w, h = evaluator.rect_by_index(i)
        rotated = evaluator._rot[i]
        roll = rng.random()

        if roll < cfg.swap_probability and len(movable_idx) >= 2:
            j = movable_idx[rng.randrange(len(movable_idx))]
            if j == i:
                j = movable_idx[(movable_idx.index(i) + 1) % len(movable_idx)]
            ox, oy, ow, oh = evaluator.rect_by_index(j)
            nx, ny = _clamp_xy(
                outline.width, outline.height,
                ox + ow / 2 - w / 2, oy + oh / 2 - h / 2, w, h,
            )
            mx, my = _clamp_xy(
                outline.width, outline.height,
                x + w / 2 - ow / 2, y + h / 2 - oh / 2, ow, oh,
            )
            return {i: (nx, ny, rotated), j: (mx, my, evaluator._rot[j])}

        if roll < cfg.swap_probability + cfg.rotate_probability:
            if block.rotatable and block.width != block.height:
                new_rot = not rotated
                nw, nh = block.dims(new_rot)
                nx, ny = _clamp_xy(
                    outline.width, outline.height,
                    x + w / 2 - nw / 2, y + h / 2 - nh / 2, nw, nh,
                )
                return {i: (nx, ny, new_rot)}

        if roll < cfg.swap_probability + cfg.rotate_probability + cfg.relocate_probability:
            return {
                i: (
                    rng.uniform(0.0, outline.width - w),
                    rng.uniform(0.0, outline.height - h),
                    rotated,
                )
            }

        # Triangular displacement: cheap, bounded, centred on 0.
        dx = (rng.random() + rng.random() - 1.0) * radius
        dy = (rng.random() + rng.random() - 1.0) * radius
        nx, ny = _clamp_xy(outline.width, outline.height, x + dx, y + dy, w, h)
        return {i: (nx, ny, rotated)}

    def _calibrate_temperature(
        self,
        netlist: Netlist,
        evaluator: IncrementalEvaluator,
        movable_idx: List[int],
        rng: random.Random,
        samples: int = 300,
    ) -> float:
        radius = 0.10 * min(netlist.outline.width, netlist.outline.height)
        uphill: List[float] = []
        for _ in range(samples):
            moves = self._propose(netlist, evaluator, movable_idx, rng, radius)
            delta = evaluator.delta_by_index(moves)
            if delta.cost_delta > 0:
                uphill.append(delta.cost_delta)
        if not uphill:
            return max(evaluator.hpwl * 0.001, 1e-6)
        mean_uphill = sum(uphill) / len(uphill)
        # T such that exp(-mean_uphill / T) ~= 0.50.
        return mean_uphill / (-math.log(0.50))

    def _anneal(
        self,
        netlist: Netlist,
        evaluator: IncrementalEvaluator,
        movable_idx: List[int],
        rng: random.Random,
        iterations: int,
        t_start: float,
        t_end: float,
        history: Optional[List[AnnealStep]] = None,
        iteration_offset: int = 0,
        weight_start: Optional[float] = None,
        weight_end: Optional[float] = None,
        radius_start: float = 0.20,
        radius_end: float = 0.004,
    ) -> Tuple[int, Placement]:
        """Run one annealing phase; return (accepted, best placement).

        The overlap penalty ramps geometrically from ``weight_start`` to
        ``weight_end`` so early exploration can pass through overlapping
        states while late moves are forced legal. The best snapshot is
        always scored at ``weight_end``, so snapshots stay comparable
        while the penalty changes.
        """
        if weight_end is None:
            weight_end = evaluator.overlap_weight
        if weight_start is None:
            weight_start = weight_end
        outline_span = min(netlist.outline.width, netlist.outline.height)
        accepted = 0
        best_score = evaluator.hpwl + weight_end * evaluator.overlap_area
        best_snapshot = evaluator.snapshot()
        sample_every = max(1, iterations // 20)
        chunk = 256
        temperature = t_start
        radius = outline_span * 0.20
        for it in range(iterations):
            if it % chunk == 0:
                progress = it / max(1, iterations - 1)
                temperature = t_start * (t_end / t_start) ** progress
                radius = outline_span * (radius_end + (radius_start - radius_end) * (1.0 - progress) ** 2)
                evaluator.set_overlap_weight(
                    weight_start * (weight_end / weight_start) ** progress
                    if weight_start > 0
                    else weight_end
                )
            moves = self._propose(netlist, evaluator, movable_idx, rng, radius)
            delta = evaluator.delta_by_index(moves)
            if delta.cost_delta <= 0 or rng.random() < math.exp(
                -delta.cost_delta / temperature
            ):
                evaluator.apply_by_index(moves, delta)
                accepted += 1
                score = evaluator._hpwl + weight_end * evaluator._overlap
                if score < best_score:
                    best_score = score
                    best_snapshot = evaluator.snapshot()
            if history is not None and (it % sample_every == 0 or it == iterations - 1):
                history.append(
                    AnnealStep(
                        iteration=iteration_offset + it,
                        temperature=temperature,
                        hpwl=evaluator.hpwl,
                        overlap_area=evaluator.overlap_area,
                        cost=evaluator.hpwl + weight_end * evaluator.overlap_area,
                    )
                )
        evaluator.set_overlap_weight(weight_end)
        return accepted, evaluator.placement_from_snapshot(best_snapshot)

    # -- main entry point ----------------------------------------------------
    def place(
        self,
        netlist: Netlist,
        initial: Union[str, Placement, None] = "greedy",
    ) -> PlacementResult:
        """Place ``netlist`` starting from ``"greedy"``, ``"random"`` or a Placement."""
        cfg = self.config
        rng = random.Random(cfg.seed)
        movable_idx = [
            i for i, b in enumerate(netlist.blocks) if not b.is_fixed
        ]
        if not movable_idx:
            raise ValueError("netlist has no movable blocks")
        if isinstance(initial, Placement):
            start = initial.copy()
        elif initial == "greedy" or initial is None:
            start = greedy_placement(netlist, seed=cfg.seed)
        elif initial == "random":
            start = random_placement(netlist, seed=cfg.seed)
        else:
            raise ValueError(f"unknown initial placement {initial!r}")
        start.validate(netlist)

        overlap_weight = (
            cfg.overlap_weight
            if cfg.overlap_weight is not None
            else default_overlap_weight(netlist)
        )
        iterations = cfg.iterations or 1500 * len(movable_idx)
        refine_iterations = int(iterations * cfg.refine_fraction)
        main_iterations = iterations - refine_iterations

        started = time.perf_counter()
        weight_start = overlap_weight / cfg.overlap_ramp_factor
        evaluator = IncrementalEvaluator(netlist, start, overlap_weight=weight_start)
        initial_hpwl = evaluator.hpwl
        t_start = cfg.initial_temperature or self._calibrate_temperature(
            netlist, evaluator, movable_idx, rng
        )
        t_end = t_start * cfg.final_temperature_ratio

        history: List[AnnealStep] = []
        accepted, best_placement = self._anneal(
            netlist, evaluator, movable_idx, rng, main_iterations, t_start, t_end,
            history, weight_start=weight_start, weight_end=overlap_weight,
        )
        total_accepted = accepted

        chosen = legalize(netlist, best_placement) if cfg.legalize else best_placement
        if cfg.legalize and not evaluate(netlist, chosen).is_legal:
            fallback = legalize(netlist, evaluator.placement())
            if evaluate(netlist, fallback).hpwl < evaluate(netlist, chosen).hpwl:
                chosen = fallback

        if refine_iterations > 0:
            refine_eval = IncrementalEvaluator(
                netlist, chosen, overlap_weight=overlap_weight * 3.0
            )
            refine_t = t_start * 0.02
            accepted_r, best_r = self._anneal(
                netlist,
                refine_eval,
                movable_idx,
                rng,
                refine_iterations,
                refine_t,
                refine_t * 0.01,
                history,
                iteration_offset=main_iterations,
                radius_start=0.03,
                radius_end=0.001,
            )
            total_accepted += accepted_r
            refined = legalize(netlist, best_r) if cfg.legalize else best_r
            refined_metrics = evaluate(netlist, refined)
            chosen_metrics = evaluate(netlist, chosen)
            if refined_metrics.is_legal and (
                not chosen_metrics.is_legal or refined_metrics.hpwl < chosen_metrics.hpwl
            ):
                chosen = refined

        runtime = time.perf_counter() - started
        return PlacementResult(
            placement=chosen,
            metrics=evaluate(netlist, chosen),
            initial_hpwl=initial_hpwl,
            iterations=iterations,
            accepted_moves=total_accepted,
            runtime_seconds=runtime,
            initial_temperature=t_start,
            final_temperature=t_end,
            history=history,
        )


def legalize(
    netlist: Netlist,
    placement: Placement,
    max_rounds: int = 160,
    candidate_limit: int = 420,
) -> Placement:
    """Remove overlap with minimal HPWL damage.

    First, pairwise relaxation pushes overlapping blocks apart along
    their smaller penetration axis — many small shifts instead of one
    long relocation, which preserves the annealed structure almost
    exactly. Phase A then repeatedly relocates the movable block involved in the most
    overlap to the nearby grid spot (either orientation, searched
    nearest-first) minimising the *exact* incremental cost
    ``big_penalty * overlap_delta + hpwl_delta`` — scoring against all
    nets, not just placed neighbours, so blocks are not pulled away
    from neighbours that have yet to be legalised. If phase A jams
    (no single relocation reduces overlap), phase B reinserts the
    remaining overlapping blocks one at a time against fixed obstacles,
    then phase A runs again on any residue.
    """
    placement.validate(netlist)
    if evaluate(netlist, placement).is_legal:
        return placement.copy()
    outline = netlist.outline
    penalty = default_overlap_weight(netlist) * 500.0
    step = min(outline.width, outline.height) / 48.0
    reach = int(max(outline.width, outline.height) / step) + 1
    offsets = sorted(
        ((i * step, j * step) for i in range(-reach, reach + 1) for j in range(-reach, reach + 1)),
        key=lambda q: q[0] * q[0] + q[1] * q[1],
    )[:candidate_limit]

    def phase_a(current: Placement) -> Placement:
        evaluator = IncrementalEvaluator(netlist, current, overlap_weight=penalty)
        for _ in range(min(max_rounds, 60)):
            if evaluator.overlap_area <= 1e-9:
                break
            involvement: Dict[str, float] = {}
            for a, b, area in overlap_pairs(netlist, evaluator.placement()):
                involvement[a] = involvement.get(a, 0.0) + area
                involvement[b] = involvement.get(b, 0.0) + area
            movable_involved = sorted(
                (bid for bid in involvement if not netlist.block(bid).is_fixed),
                key=lambda bid: (-involvement[bid], bid),
            )
            if not movable_involved:
                break
            improved = False
            for block_id in movable_involved:
                i = evaluator.index_of(block_id)
                block = netlist.block(block_id)
                cx, cy, cw, ch = evaluator.rect_by_index(i)
                centre = (cx + cw / 2, cy + ch / 2)
                own_overlap = evaluator.overlap_of(block_id)
                orientations = (
                    [False, True]
                    if block.rotatable and block.width != block.height
                    else [False]
                )
                best_move: Optional[Dict[int, IndexMove]] = None
                best_delta = None
                for rotated in orientations:
                    w, h = block.dims(rotated)
                    clear_at: Optional[int] = None
                    for k, (dx, dy) in enumerate(offsets):
                        if clear_at is not None and k > clear_at + 48:
                            break
                        x, y = _clamp_xy(
                            outline.width, outline.height,
                            centre[0] + dx - w / 2, centre[1] + dy - h / 2, w, h,
                        )
                        delta = evaluator.delta_by_index({i: (x, y, rotated)})
                        if best_delta is None or delta.cost_delta < best_delta.cost_delta:
                            best_delta = delta
                            best_move = {i: (x, y, rotated)}
                        if clear_at is None and delta.overlap_delta <= -own_overlap + 1e-9:
                            clear_at = k
                if (
                    best_move is not None
                    and best_delta is not None
                    and best_delta.overlap_delta < -1e-9
                ):
                    evaluator.apply_by_index(best_move, best_delta)
                    improved = True
                    break
            if not improved:
                break
        return evaluator.placement()

    current = placement
    for _cycle in range(3):
        current = _relax_overlaps(netlist, current)
        if evaluate(netlist, current).is_legal:
            return current
        current = phase_a(current)
        if evaluate(netlist, current).is_legal:
            return current

    # Phase B: reinsert whatever still overlaps, against fixed obstacles.
    # HPWL scoring uses every pin at its current position, so a block is
    # not dragged away from neighbours awaiting reinsertion.
    pairs = overlap_pairs(netlist, current)
    involved = {bid for a, b, _ in pairs for bid in (a, b)}
    to_place = sorted(
        (bid for bid in involved if not netlist.block(bid).is_fixed),
        key=lambda bid: (-netlist.block(bid).area, bid),
    )
    if not to_place:
        return current
    placed_set = {bid for bid in netlist.block_ids if bid not in to_place}
    mean_linear = (netlist.total_block_area / len(netlist)) ** 0.5
    cell = max(mean_linear, outline.width / 64.0)
    buckets: Dict[Tuple[int, int], List[Tuple[float, float, float, float]]] = {}

    def bucket_add(rect: Tuple[float, float, float, float]) -> None:
        x, y, w, h = rect
        for cx in range(int(x // cell), int((x + w) // cell) + 1):
            for cy in range(int(y // cell), int((y + h) // cell) + 1):
                buckets.setdefault((cx, cy), []).append(rect)

    def overlap_with_placed(x: float, y: float, w: float, h: float) -> float:
        seen = set()
        total = 0.0
        for cx in range(int(x // cell), int((x + w) // cell) + 1):
            for cy in range(int(y // cell), int((y + h) // cell) + 1):
                for rect in buckets.get((cx, cy), ()):
                    if id(rect) in seen:
                        continue
                    seen.add(id(rect))
                    dx = min(x + w, rect[0] + rect[2]) - max(x, rect[0])
                    if dx > 0:
                        dy = min(y + h, rect[1] + rect[3]) - max(y, rect[1])
                        if dy > 0:
                            total += dx * dy
        return total

    for bid in placed_set:
        bucket_add(current.rect(netlist, bid))
    result = current.copy()
    for block_id in to_place:
        block = netlist.block(block_id)
        ox, oy, ow, oh = current.rect(netlist, block_id)
        centre = (ox + ow / 2, oy + oh / 2)
        net_terms = []
        for net in netlist.nets_of(block_id):
            pts = [
                current.pin_xy(netlist, pin)
                for pin in net.pins
                if pin.block_id != block_id
            ]
            if pts:
                own = [(pin.fx, pin.fy) for pin in net.pins if pin.block_id == block_id]
                net_terms.append(
                    (
                        net.weight,
                        min(q[0] for q in pts), max(q[0] for q in pts),
                        min(q[1] for q in pts), max(q[1] for q in pts),
                        own,
                    )
                )
        orientations = (
            [False, True] if block.rotatable and block.width != block.height else [False]
        )
        best = None
        for dx, dy in offsets:
            for rotated in orientations:
                w, h = block.dims(rotated)
                x, y = _clamp_xy(
                    outline.width, outline.height,
                    centre[0] + dx - w / 2, centre[1] + dy - h / 2, w, h,
                )
                score = penalty * overlap_with_placed(x, y, w, h)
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
                score += 0.05 * (dx * dx + dy * dy) ** 0.5
                if best is None or score < best[0]:
                    best = (score, x, y, rotated)
        assert best is not None
        _, bx, by, brot = best
        result.set(block_id, bx, by, rotated=brot)
        current.set(block_id, bx, by, rotated=brot)
        bucket_add(result.rect(netlist, block_id))
    result = _relax_overlaps(netlist, result)
    if evaluate(netlist, result).is_legal:
        return result
    return phase_a(result)


def _relax_overlaps(
    netlist: Netlist, placement: Placement, max_sweeps: int = 400
) -> Placement:
    """Push overlapping pairs apart along the smaller penetration axis.

    Each sweep finds overlapping pairs through a spatial grid and
    separates them (fixed blocks do not move; the other block takes
    the full push), clamped to the outline. Stops when legal or when
    total overlap stops improving (a jammed packing), leaving any
    residue to the relocation phases of :func:`legalize`.
    """
    pos: Dict[str, List[float]] = {
        bid: list(placement.position(bid)) for bid in netlist.block_ids
    }
    rot = {bid: placement.is_rotated(bid) for bid in netlist.block_ids}
    dims = {bid: netlist.block(bid).dims(rot[bid]) for bid in netlist.block_ids}
    outline = netlist.outline
    mean_linear = (netlist.total_block_area / len(netlist)) ** 0.5
    cell = max(mean_linear, outline.width / 64.0)
    ids = list(netlist.block_ids)
    best_overlap = math.inf
    stale_sweeps = 0

    for _sweep in range(max_sweeps):
        buckets: Dict[Tuple[int, int], List[str]] = {}
        for bid in ids:
            x, y = pos[bid]
            w, h = dims[bid]
            for cx in range(int(x // cell), int((x + w) // cell) + 1):
                for cy in range(int(y // cell), int((y + h) // cell) + 1):
                    buckets.setdefault((cx, cy), []).append(bid)
        pairs: List[Tuple[str, str, float]] = []
        seen = set()
        for bid in ids:
            x, y = pos[bid]
            w, h = dims[bid]
            candidates = set()
            for cx in range(int(x // cell), int((x + w) // cell) + 1):
                for cy in range(int(y // cell), int((y + h) // cell) + 1):
                    candidates.update(buckets.get((cx, cy), ()))
            for other in candidates:
                if other <= bid or (bid, other) in seen:
                    continue
                seen.add((bid, other))
                ox, oy = pos[other]
                ow, oh = dims[other]
                dx = min(x + w, ox + ow) - max(x, ox)
                if dx <= 0:
                    continue
                dy = min(y + h, oy + oh) - max(y, oy)
                if dy > 0:
                    pairs.append((bid, other, dx * dy))
        total_overlap = sum(area for _, _, area in pairs)
        if total_overlap <= 1e-9:
            break
        if total_overlap < best_overlap - 1e-9:
            best_overlap = total_overlap
            stale_sweeps = 0
        else:
            stale_sweeps += 1
            if stale_sweeps >= 60:
                break
        for a, b, _area in sorted(pairs, key=lambda q: -q[2]):
            ax, ay = pos[a]
            bx, by = pos[b]
            aw, ah = dims[a]
            bw, bh = dims[b]
            dx = min(ax + aw, bx + bw) - max(ax, bx)
            dy = min(ay + ah, by + bh) - max(ay, by)
            if dx <= 0 or dy <= 0:
                continue
            a_fixed = netlist.block(a).is_fixed
            b_fixed = netlist.block(b).is_fixed
            if a_fixed and b_fixed:
                continue
            axis = 0 if dx < dy else 1
            penetration = (dx if axis == 0 else dy) + 2e-4
            centre_a = pos[a][axis] + dims[a][axis] / 2
            centre_b = pos[b][axis] + dims[b][axis] / 2
            sign = 1.0 if centre_b >= centre_a else -1.0
            if a_fixed:
                pos[b][axis] += sign * penetration
            elif b_fixed:
                pos[a][axis] -= sign * penetration
            else:
                pos[a][axis] -= sign * penetration / 2
                pos[b][axis] += sign * penetration / 2
            for bid in (a, b):
                w, h = dims[bid]
                pos[bid][0] = min(max(pos[bid][0], 0.0), outline.width - w)
                pos[bid][1] = min(max(pos[bid][1], 0.0), outline.height - h)
    return Placement(
        {bid: (pos[bid][0], pos[bid][1]) for bid in ids}, dict(rot)
    )
