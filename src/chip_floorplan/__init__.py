"""Chip floorplan placer: EDA placement optimisation from scratch.

Netlist model (blocks / nets / pins), HPWL wirelength, a
simulated-annealing placer with overlap penalty and fixed-outline
constraint, incremental HPWL updates, routing-congestion estimation,
and random/greedy baselines. Standard library only; all workloads are
seeded synthetic netlists.
"""

from .baselines import greedy_placement, random_placement, shelf_placement
from .benchmark import BenchmarkRow, format_benchmark, run_benchmark
from .congestion import CongestionGrid, congestion_grid
from .export import (
    CriticalNet,
    critical_nets,
    placement_from_dict,
    placement_from_json,
    placement_to_dict,
    placement_to_json,
    placement_to_svg,
)
from .generator import (
    generate_chain_netlist,
    generate_clustered_netlist,
    generate_random_netlist,
)
from .hpwl import IncrementalEvaluator, MoveDelta, net_hpwl, total_hpwl, total_overlap_area
from .metrics import PlacementMetrics, evaluate, overlap_pairs
from .models import Block, Net, Netlist, Outline, Pin, Placement
from .placer import (
    AnnealConfig,
    PlacementResult,
    SimulatedAnnealingPlacer,
    default_overlap_weight,
    legalize,
)

__version__ = "0.1.0"

__all__ = [
    "AnnealConfig",
    "BenchmarkRow",
    "Block",
    "CongestionGrid",
    "IncrementalEvaluator",
    "MoveDelta",
    "Net",
    "Netlist",
    "Outline",
    "Pin",
    "Placement",
    "PlacementMetrics",
    "PlacementResult",
    "SimulatedAnnealingPlacer",
    "congestion_grid",
    "CriticalNet",
    "default_overlap_weight",
    "evaluate",
    "format_benchmark",
    "generate_chain_netlist",
    "generate_clustered_netlist",
    "generate_random_netlist",
    "greedy_placement",
    "legalize",
    "net_hpwl",
    "overlap_pairs",
    "random_placement",
    "run_benchmark",
    "shelf_placement",
    "total_hpwl",
    "total_overlap_area",
    "critical_nets",
    "placement_from_dict",
    "placement_from_json",
    "placement_to_dict",
    "placement_to_json",
    "placement_to_svg",
]
