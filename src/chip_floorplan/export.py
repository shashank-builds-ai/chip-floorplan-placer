"""Placement interchange and visualization: JSON snapshots + SVG rendering.

A placement is only useful if it can leave the process: saved next to a
benchmark run, diffed against another seed, or eyeballed as a picture.
This module provides both, stdlib only:

* :func:`placement_to_dict` / :func:`placement_from_dict` (and JSON
  string wrappers) -- a versioned, self-describing snapshot carrying the
  outline, every block position/orientation, and the HPWL/overlap the
  placement scored when it was saved.  Loading re-validates against the
  netlist, so a snapshot for a different design fails loudly instead of
  silently misplacing blocks.
* :func:`placement_to_svg` -- a standalone SVG floorplan (die outline,
  blocks coloured fixed vs. movable, optional net bounding boxes and
  labels, HPWL/legality in the title) that opens in any browser with no
  plotting dependency.
* :func:`critical_nets` -- nets ranked by HPWL contribution, the first
  thing to look at when a placement's wirelength disappoints: a handful
  of long nets usually dominate the total.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Tuple
from xml.sax.saxutils import escape

from .hpwl import net_hpwl, total_hpwl, total_overlap_area
from .models import Netlist, Placement

SNAPSHOT_FORMAT = "chip-floorplan-placement"
SNAPSHOT_VERSION = 1


@dataclass(frozen=True)
class CriticalNet:
    """One net's share of total HPWL under a placement."""

    net_id: str
    hpwl: float
    share: float  # fraction of total HPWL, 0..1
    pin_count: int
    span_x: float
    span_y: float


def critical_nets(
    netlist: Netlist, placement: Placement, top: int = 10
) -> Tuple[CriticalNet, ...]:
    """Nets ranked by weighted HPWL contribution, largest first.

    Ties break by net id so the ranking is deterministic.  ``share`` is
    relative to total HPWL (0 when the total is 0, e.g. every net is a
    single pin).  ``top`` must be positive; asking for more nets than
    exist simply returns all of them.
    """
    if top <= 0:
        raise ValueError(f"top must be positive, got {top}")
    placement.validate(netlist)
    total = total_hpwl(netlist, placement)
    rows: List[CriticalNet] = []
    for net in netlist.nets:
        xs = []
        ys = []
        for pin in net.pins:
            px, py = placement.pin_xy(netlist, pin)
            xs.append(px)
            ys.append(py)
        value = net_hpwl(netlist, net, placement)
        rows.append(
            CriticalNet(
                net_id=net.net_id,
                hpwl=value,
                share=value / total if total > 0 else 0.0,
                pin_count=len(net.pins),
                span_x=max(xs) - min(xs),
                span_y=max(ys) - min(ys),
            )
        )
    rows.sort(key=lambda r: (-r.hpwl, r.net_id))
    return tuple(rows[:top])


def placement_to_dict(netlist: Netlist, placement: Placement) -> Dict[str, Any]:
    """Versioned snapshot dict for ``placement`` (JSON-serializable)."""
    placement.validate(netlist)
    return {
        "format": SNAPSHOT_FORMAT,
        "version": SNAPSHOT_VERSION,
        "outline": {
            "width": netlist.outline.width,
            "height": netlist.outline.height,
        },
        "blocks": {
            bid: {
                "x": placement.position(bid)[0],
                "y": placement.position(bid)[1],
                "rotated": placement.is_rotated(bid),
            }
            for bid in netlist.block_ids
        },
        "metrics": {
            "hpwl": total_hpwl(netlist, placement),
            "overlap_area": total_overlap_area(netlist, placement),
            "utilization": netlist.utilization,
        },
    }


def placement_from_dict(
    netlist: Netlist, data: Mapping[str, Any]
) -> Placement:
    """Rebuild a placement from a snapshot, validating against ``netlist``.

    Raises ``ValueError`` on a wrong format/version, an outline that does
    not match the netlist, missing/unknown blocks, or non-finite
    coordinates -- a stale snapshot must never load as a wrong placement.
    """
    if data.get("format") != SNAPSHOT_FORMAT:
        raise ValueError(f"not a {SNAPSHOT_FORMAT} snapshot")
    if data.get("version") != SNAPSHOT_VERSION:
        raise ValueError(
            f"unsupported snapshot version {data.get('version')!r}; "
            f"expected {SNAPSHOT_VERSION}"
        )
    outline = data.get("outline") or {}
    if (
        outline.get("width") != netlist.outline.width
        or outline.get("height") != netlist.outline.height
    ):
        raise ValueError(
            f"snapshot outline {outline!r} does not match netlist outline "
            f"{netlist.outline.width}x{netlist.outline.height}"
        )
    blocks = data.get("blocks")
    if not isinstance(blocks, Mapping):
        raise ValueError("snapshot has no 'blocks' mapping")
    unknown = sorted(set(blocks) - set(netlist.block_ids))
    missing = sorted(set(netlist.block_ids) - set(blocks))
    if unknown or missing:
        raise ValueError(
            f"snapshot blocks do not match netlist "
            f"(missing={missing}, unknown={unknown})"
        )
    placement = Placement()
    for bid in netlist.block_ids:
        entry = blocks[bid]
        try:
            x, y = float(entry["x"]), float(entry["y"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"block {bid!r}: bad coordinates {entry!r}") from exc
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"block {bid!r}: non-finite coordinates")
        placement.set(bid, x, y, rotated=bool(entry.get("rotated", False)))
    placement.validate(netlist)
    return placement


def placement_to_json(netlist: Netlist, placement: Placement) -> str:
    """Snapshot as a JSON string (sorted keys, stable for diffing)."""
    return json.dumps(placement_to_dict(netlist, placement), indent=2, sort_keys=True)


def placement_from_json(netlist: Netlist, text: str) -> Placement:
    """Inverse of :func:`placement_to_json`; bad JSON raises ``ValueError``."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid placement snapshot JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("placement snapshot JSON must be an object")
    return placement_from_dict(netlist, data)


def placement_to_svg(
    netlist: Netlist,
    placement: Placement,
    *,
    width_px: int = 800,
    show_nets: bool = True,
    show_labels: bool = True,
    title: str = "Chip floorplan (synthetic netlist)",
) -> str:
    """Render the placement as a standalone SVG string.

    Die coordinates are y-up; SVG is y-down, so block rectangles are
    flipped vertically (a block at the die's top edge renders at the
    top).  Fixed blocks are amber, movable blocks blue; net bounding
    boxes (the rectangles HPWL measures) are faint dashed outlines.
    All text is XML-escaped.  The result is a complete ``<svg>``
    document with no external references.
    """
    if width_px <= 0:
        raise ValueError(f"width_px must be positive, got {width_px}")
    placement.validate(netlist)
    outline = netlist.outline
    scale = width_px / outline.width
    height_px = max(1, round(outline.height * scale))
    hpwl = total_hpwl(netlist, placement)
    overlap = total_overlap_area(netlist, placement)
    legal = "legal" if overlap <= 1e-9 else f"ILLEGAL overlap {overlap:.2f}"

    def sx(x: float) -> float:
        return x * scale

    def sy_top(y: float, h: float) -> float:
        # Die y-up -> SVG y-down: top edge of a rect at die (y, h).
        return (outline.height - (y + h)) * scale

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" '
        f'height="{height_px + 28}" viewBox="0 0 {width_px} {height_px + 28}" '
        f'role="img">',
        f"<title>{escape(title)}: HPWL {hpwl:,.1f}, {legal}</title>",
        f'<rect x="0" y="0" width="{width_px}" height="{height_px}" '
        f'fill="#10141c" stroke="#8a94a6" stroke-width="2"/>',
    ]
    if show_nets:
        for net in netlist.nets:
            pts = [placement.pin_xy(netlist, pin) for pin in net.pins]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            parts.append(
                f'<rect x="{sx(x0):.1f}" y="{sy_top(y0, y1 - y0):.1f}" '
                f'width="{sx(x1 - x0):.1f}" height="{(y1 - y0) * scale:.1f}" '
                f'fill="none" stroke="#3d5a80" stroke-width="0.7" '
                f'stroke-dasharray="3 3" opacity="0.55">'
                f"<title>net {escape(net.net_id)}</title></rect>"
            )
    for block in netlist.blocks:
        x, y, w, h = placement.rect(netlist, block.block_id)
        fill = "#d9a441" if block.is_fixed else "#4f83cc"
        parts.append(
            f'<rect x="{sx(x):.1f}" y="{sy_top(y, h):.1f}" '
            f'width="{sx(w):.1f}" height="{h * scale:.1f}" fill="{fill}" '
            f'fill-opacity="0.82" stroke="#0b0e13" stroke-width="0.8">'
            f"<title>{escape(block.block_id)}"
            f"{' (fixed)' if block.is_fixed else ''} at ({x:.1f}, {y:.1f})"
            f"{' rotated' if placement.is_rotated(block.block_id) else ''}"
            f"</title></rect>"
        )
        if show_labels and w * scale >= 26 and h * scale >= 12:
            parts.append(
                f'<text x="{sx(x + w / 2):.1f}" '
                f'y="{sy_top(y, h) + h * scale / 2 + 3:.1f}" '
                f'font-family="monospace" font-size="9" fill="#0b0e13" '
                f'text-anchor="middle">{escape(block.block_id)}</text>'
            )
    parts.append(
        f'<text x="4" y="{height_px + 19}" font-family="monospace" '
        f'font-size="12" fill="#8a94a6">{escape(title)} | HPWL {hpwl:,.1f} | '
        f"{legal} | utilization {netlist.utilization:.1%}</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"
