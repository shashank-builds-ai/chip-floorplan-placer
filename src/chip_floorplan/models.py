"""Netlist model: blocks, pins, nets, outline, and placements.

Coordinates are in abstract "die units". A placement gives every block a
lower-left corner ``(x, y)`` inside a fixed rectangular outline; a block
may optionally be rotated 90 degrees, which swaps its width and height.

Pins are located by *fractional* offsets ``(fx, fy)`` in ``[0, 1]`` across
the block's (possibly rotated) rectangle, so a pin at ``(0.5, 0.5)`` is
always the block centre and a pin at ``(1.0, 0.5)`` is always the middle
of the right edge, whatever the orientation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, Mapping, Optional, Tuple

Rect = Tuple[float, float, float, float]  # x, y, width, height


def _check_finite_positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")


@dataclass(frozen=True)
class Outline:
    """Fixed die outline the placement must fit inside."""

    width: float
    height: float

    def __post_init__(self) -> None:
        _check_finite_positive("outline width", self.width)
        _check_finite_positive("outline height", self.height)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def diagonal(self) -> float:
        return math.hypot(self.width, self.height)


@dataclass(frozen=True)
class Block:
    """A rectangular macro / standard-cell cluster to be placed.

    ``fixed_x`` / ``fixed_y`` pin the block in place (e.g. an I/O pad on
    the die edge); fixed blocks are never moved by the placer.
    """

    block_id: str
    width: float
    height: float
    fixed_x: Optional[float] = None
    fixed_y: Optional[float] = None
    rotatable: bool = True

    def __post_init__(self) -> None:
        if not self.block_id:
            raise ValueError("block_id must be non-empty")
        _check_finite_positive(f"block {self.block_id!r} width", self.width)
        _check_finite_positive(f"block {self.block_id!r} height", self.height)
        if (self.fixed_x is None) != (self.fixed_y is None):
            raise ValueError(
                f"block {self.block_id!r}: fixed_x and fixed_y must be set together"
            )
        for name, value in (("fixed_x", self.fixed_x), ("fixed_y", self.fixed_y)):
            if value is not None and not math.isfinite(value):
                raise ValueError(f"block {self.block_id!r} {name} must be finite")

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def is_fixed(self) -> bool:
        return self.fixed_x is not None

    def dims(self, rotated: bool = False) -> Tuple[float, float]:
        return (self.height, self.width) if rotated else (self.width, self.height)


@dataclass(frozen=True)
class Pin:
    """A connection point on a block, at fractional offset ``(fx, fy)``."""

    block_id: str
    fx: float = 0.5
    fy: float = 0.5

    def __post_init__(self) -> None:
        if not self.block_id:
            raise ValueError("pin block_id must be non-empty")
        for name, value in (("fx", self.fx), ("fy", self.fy)):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"pin {name} must be in [0, 1], got {value!r}")


@dataclass(frozen=True)
class Net:
    """A wire connecting two or more pins. ``weight`` scales its HPWL."""

    net_id: str
    pins: Tuple[Pin, ...]
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not self.net_id:
            raise ValueError("net_id must be non-empty")
        if len(self.pins) < 1:
            raise ValueError(f"net {self.net_id!r} must have at least one pin")
        _check_finite_positive(f"net {self.net_id!r} weight", self.weight)
        object.__setattr__(self, "pins", tuple(self.pins))

    @property
    def block_ids(self) -> Tuple[str, ...]:
        return tuple(pin.block_id for pin in self.pins)


class Netlist:
    """Validated collection of blocks and nets inside a fixed outline."""

    def __init__(
        self,
        blocks: Iterable[Block],
        nets: Iterable[Net],
        outline: Outline,
    ) -> None:
        self.outline = outline
        self._blocks: Dict[str, Block] = {}
        for block in blocks:
            if block.block_id in self._blocks:
                raise ValueError(f"duplicate block id {block.block_id!r}")
            fits = (block.width <= outline.width and block.height <= outline.height) or (
                block.rotatable
                and block.height <= outline.width
                and block.width <= outline.height
            )
            if not fits:
                raise ValueError(
                    f"block {block.block_id!r} ({block.width}x{block.height}) "
                    f"does not fit outline {outline.width}x{outline.height}"
                )
            if block.is_fixed:
                assert block.fixed_x is not None and block.fixed_y is not None
                if not (
                    0.0 <= block.fixed_x
                    and block.fixed_x + block.width <= outline.width
                    and 0.0 <= block.fixed_y
                    and block.fixed_y + block.height <= outline.height
                ):
                    raise ValueError(
                        f"fixed block {block.block_id!r} lies outside the outline"
                    )
            self._blocks[block.block_id] = block
        if not self._blocks:
            raise ValueError("netlist must contain at least one block")

        self._nets: Dict[str, Net] = {}
        for net in nets:
            if net.net_id in self._nets:
                raise ValueError(f"duplicate net id {net.net_id!r}")
            for pin in net.pins:
                if pin.block_id not in self._blocks:
                    raise ValueError(
                        f"net {net.net_id!r} references unknown block {pin.block_id!r}"
                    )
            self._nets[net.net_id] = net

        # block_id -> nets touching it, in netlist order (deterministic).
        self._block_nets: Dict[str, Tuple[Net, ...]] = {
            bid: tuple(n for n in self._nets.values() if bid in n.block_ids)
            for bid in self._blocks
        }

    # -- accessors ------------------------------------------------------
    @property
    def blocks(self) -> Tuple[Block, ...]:
        return tuple(self._blocks.values())

    @property
    def nets(self) -> Tuple[Net, ...]:
        return tuple(self._nets.values())

    @property
    def block_ids(self) -> Tuple[str, ...]:
        return tuple(self._blocks)

    def block(self, block_id: str) -> Block:
        return self._blocks[block_id]

    def net(self, net_id: str) -> Net:
        return self._nets[net_id]

    def nets_of(self, block_id: str) -> Tuple[Net, ...]:
        return self._block_nets[block_id]

    def degree(self, block_id: str) -> int:
        """Number of nets touching a block."""
        return len(self._block_nets[block_id])

    @property
    def movable_blocks(self) -> Tuple[Block, ...]:
        return tuple(b for b in self._blocks.values() if not b.is_fixed)

    @property
    def fixed_blocks(self) -> Tuple[Block, ...]:
        return tuple(b for b in self._blocks.values() if b.is_fixed)

    @property
    def total_block_area(self) -> float:
        return sum(b.area for b in self._blocks.values())

    @property
    def utilization(self) -> float:
        """Block area as a fraction of outline area."""
        return self.total_block_area / self.outline.area

    def __len__(self) -> int:
        return len(self._blocks)

    def __iter__(self) -> Iterator[Block]:
        return iter(self._blocks.values())

    def __contains__(self, block_id: object) -> bool:
        return block_id in self._blocks


@dataclass
class Placement:
    """Positions (lower-left corners) and orientations for every block."""

    positions: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    rotated: Dict[str, bool] = field(default_factory=dict)

    def copy(self) -> "Placement":
        return Placement(dict(self.positions), dict(self.rotated))

    def set(
        self, block_id: str, x: float, y: float, rotated: Optional[bool] = None
    ) -> None:
        self.positions[block_id] = (float(x), float(y))
        if rotated is not None:
            self.rotated[block_id] = bool(rotated)

    def position(self, block_id: str) -> Tuple[float, float]:
        return self.positions[block_id]

    def is_rotated(self, block_id: str) -> bool:
        return self.rotated.get(block_id, False)

    def rect(self, netlist: Netlist, block_id: str) -> Rect:
        block = netlist.block(block_id)
        x, y = self.positions[block_id]
        w, h = block.dims(self.is_rotated(block_id))
        return (x, y, w, h)

    def pin_xy(self, netlist: Netlist, pin: Pin) -> Tuple[float, float]:
        x, y, w, h = self.rect(netlist, pin.block_id)
        return (x + pin.fx * w, y + pin.fy * h)

    def validate(self, netlist: Netlist) -> None:
        """Raise ValueError unless every block is placed inside the outline."""
        missing = [bid for bid in netlist.block_ids if bid not in self.positions]
        if missing:
            raise ValueError(f"placement is missing blocks: {missing}")
        extra = [bid for bid in self.positions if bid not in netlist]
        if extra:
            raise ValueError(f"placement has unknown blocks: {extra}")
        outline = netlist.outline
        for block in netlist.blocks:
            x, y, w, h = self.rect(netlist, block.block_id)
            if x < -1e-9 or y < -1e-9 or x + w > outline.width + 1e-9 or y + h > outline.height + 1e-9:
                raise ValueError(
                    f"block {block.block_id!r} at ({x}, {y}) size {w}x{h} "
                    f"lies outside outline {outline.width}x{outline.height}"
                )
            if block.is_fixed and (x, y) != (block.fixed_x, block.fixed_y):
                raise ValueError(f"fixed block {block.block_id!r} was moved")

    @classmethod
    def from_mapping(
        cls,
        positions: Mapping[str, Tuple[float, float]],
        rotated: Optional[Mapping[str, bool]] = None,
    ) -> "Placement":
        return cls(
            {bid: (float(x), float(y)) for bid, (x, y) in positions.items()},
            dict(rotated or {}),
        )


def rect_overlap_area(a: Rect, b: Rect) -> float:
    """Area of intersection of two rectangles (0 when they only touch)."""
    dx = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    if dx <= 0:
        return 0.0
    dy = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if dy <= 0:
        return 0.0
    return dx * dy
