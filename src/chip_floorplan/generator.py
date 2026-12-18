"""Seeded synthetic netlist generators.

All workloads in this project are synthetic. The clustered generator is
the interesting one: blocks belong to latent clusters (think datapath,
cache, control, I/O) and most nets connect blocks inside one cluster, so
a good placement has real structure to discover — exactly what makes
HPWL optimisation non-trivial on real netlists.
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

from .models import Block, Net, Netlist, Outline, Pin


def _scaled_blocks(
    rng: random.Random,
    num_blocks: int,
    outline: Outline,
    utilization: float,
    prefix: str = "B",
) -> List[Block]:
    if num_blocks < 1:
        raise ValueError("num_blocks must be >= 1")
    if not 0.0 < utilization < 1.0:
        raise ValueError("utilization must be in (0, 1)")
    raw: List[Tuple[float, float]] = []
    for _ in range(num_blocks):
        # Aspect ratios between 1:2.5 and 2.5:1, areas spread ~4x.
        aspect = rng.uniform(0.4, 2.5)
        area = rng.uniform(0.5, 2.0)
        w = (area * aspect) ** 0.5
        raw.append((w, area / w))
    raw_area = sum(w * h for w, h in raw)
    scale = (utilization * outline.area / raw_area) ** 0.5
    blocks = []
    for i, (w, h) in enumerate(raw):
        bw, bh = w * scale, h * scale
        # A single block must never exceed the outline.
        bw = min(bw, outline.width * 0.9)
        bh = min(bh, outline.height * 0.9)
        blocks.append(Block(f"{prefix}{i}", bw, bh))
    return blocks


def _make_net(
    rng: random.Random,
    net_id: str,
    block_ids: List[str],
    random_pins: bool,
    weighted: bool,
) -> Net:
    if random_pins:
        pins = tuple(Pin(bid, rng.random(), rng.random()) for bid in block_ids)
    else:
        pins = tuple(Pin(bid) for bid in block_ids)
    weight = rng.choice([1.0, 1.0, 1.0, 2.0]) if weighted else 1.0
    return Net(net_id, pins, weight)


def generate_clustered_netlist(
    num_blocks: int = 60,
    num_nets: Optional[int] = None,
    outline: Tuple[float, float] = (100.0, 100.0),
    utilization: float = 0.55,
    num_clusters: Optional[int] = None,
    intra_cluster_fraction: float = 0.8,
    seed: int = 42,
    fixed_blocks: int = 0,
    random_pins: bool = False,
    weighted_nets: bool = False,
) -> Netlist:
    """Synthetic netlist with latent cluster structure.

    ``fixed_blocks`` adds I/O-pad style blocks pinned along the die
    perimeter; each is wired to a few movable blocks.
    """
    if not 0.0 <= intra_cluster_fraction <= 1.0:
        raise ValueError("intra_cluster_fraction must be in [0, 1]")
    if fixed_blocks < 0:
        raise ValueError("fixed_blocks must be >= 0")
    rng = random.Random(seed)
    die = Outline(*outline)
    blocks = _scaled_blocks(rng, num_blocks, die, utilization)
    if num_nets is None:
        num_nets = 3 * num_blocks
    if num_nets < 0:
        raise ValueError("num_nets must be >= 0")
    if num_clusters is None:
        num_clusters = max(2, round(num_blocks / 12))
    if num_clusters < 1:
        raise ValueError("num_clusters must be >= 1")

    ids = [b.block_id for b in blocks]
    shuffled = ids[:]
    rng.shuffle(shuffled)
    clusters: List[List[str]] = [[] for _ in range(num_clusters)]
    for i, bid in enumerate(shuffled):
        clusters[i % num_clusters].append(bid)
    clusters = [c for c in clusters if c]

    nets: List[Net] = []
    for n in range(num_nets):
        degree = rng.choices([2, 3, 4, 5], weights=[5, 3, 1.5, 0.5])[0]
        degree = min(degree, num_blocks)
        if rng.random() < intra_cluster_fraction:
            cluster = rng.choice(clusters)
            pool = cluster if len(cluster) >= 2 else ids
            chosen = rng.sample(pool, min(degree, len(pool)))
            if len(chosen) < degree:  # top up from outside the cluster
                rest = [b for b in ids if b not in chosen]
                chosen += rng.sample(rest, min(degree - len(chosen), len(rest)))
        else:
            chosen = rng.sample(ids, degree)
        nets.append(_make_net(rng, f"N{n}", chosen, random_pins, weighted_nets))

    if fixed_blocks:
        pad_w = die.width * 0.04
        pad_h = die.height * 0.04
        for k in range(fixed_blocks):
            side = k % 4
            t = (k // 4 + 1) / (fixed_blocks // 4 + 1)
            if side == 0:
                x, y = t * (die.width - pad_w), 0.0
            elif side == 1:
                x, y = t * (die.width - pad_w), die.height - pad_h
            elif side == 2:
                x, y = 0.0, t * (die.height - pad_h)
            else:
                x, y = die.width - pad_w, t * (die.height - pad_h)
            pad = Block(f"IO{k}", pad_w, pad_h, fixed_x=x, fixed_y=y, rotatable=False)
            blocks.append(pad)
            partners = rng.sample(ids, min(3, num_blocks))
            nets.append(
                _make_net(rng, f"NIO{k}", [pad.block_id] + partners, random_pins, weighted_nets)
            )

    return Netlist(blocks, nets, die)


def generate_random_netlist(
    num_blocks: int = 60,
    num_nets: Optional[int] = None,
    outline: Tuple[float, float] = (100.0, 100.0),
    utilization: float = 0.55,
    seed: int = 42,
    random_pins: bool = False,
) -> Netlist:
    """Synthetic netlist with uniformly random net endpoints (no structure)."""
    return generate_clustered_netlist(
        num_blocks=num_blocks,
        num_nets=num_nets,
        outline=outline,
        utilization=utilization,
        num_clusters=1,
        intra_cluster_fraction=0.0,
        seed=seed,
        random_pins=random_pins,
    )


def generate_chain_netlist(
    num_blocks: int = 20,
    outline: Tuple[float, float] = (100.0, 100.0),
    utilization: float = 0.4,
    seed: int = 42,
) -> Netlist:
    """Blocks wired in a path B0-B1-...-Bn; the optimum is a tight snake."""
    if num_blocks < 2:
        raise ValueError("num_blocks must be >= 2 for a chain")
    rng = random.Random(seed)
    die = Outline(*outline)
    blocks = _scaled_blocks(rng, num_blocks, die, utilization)
    nets = [
        Net(f"N{i}", (Pin(f"B{i}"), Pin(f"B{i + 1}")))
        for i in range(num_blocks - 1)
    ]
    return Netlist(blocks, nets, die)
