"""Configurable multi-camera road network model for Member 3.

Provides data structures, validation, serialization, graph builders, and
coverage evaluation for candidate traffic camera sites over a road network.

IMPORTANT:
    The default topology returned by ``build_default_simulated_network()`` is a
    **simulated** urban traffic corridor designed for experimentation when a
    real multi-camera topology is unavailable. It must NOT be presented as
    real-world field measurements.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Iterable

import networkx as nx
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_DIR / "configs" / "camera_network_simulated.json"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs"

DEFAULT_SIMULATION_ASSUMPTIONS: tuple[str, ...] = (
    "SIMULATED NETWORK: Node coordinates, road segment lengths, traffic "
    "weights, and bottleneck flags represent a synthetic urban corridor, not "
    "real-world GIS or field sensor measurements.",
    "COST MODEL: Candidate site costs combine a one-time simulated "
    "installation cost (hardware, mounting, power/backhaul) and an annual "
    "maintenance cost over a configurable cost horizon (default 1.0 year).",
    "COVERAGE MODEL: Each candidate site covers a predefined subset of road "
    "segments with a simulated visibility/quality score in (0, 1]. A segment "
    "is considered covered in binary metrics when quality >= coverage_threshold "
    "(default 0.5).",
    "INDEPENDENCE FROM EXISTING SINGLE-VIDEO FILES: The existing videos in "
    "data/videos/ are separate recordings and are NOT treated as simultaneous "
    "multi-camera feeds; Left/Right ROIs in traffic_features.csv are NOT "
    "treated as independent physical cameras.",
    "TRAFFIC WEIGHTS: Segment baseline_traffic_weight values are normalized "
    "prior importance weights (0 to 1) representing relative congestion risk, "
    "used as a proxy until calibrated from multi-camera field counts.",
)


@dataclass(frozen=True)
class RoadSegment:
    """Directed road segment in the monitored traffic network."""

    segment_id: str
    name: str
    length_m: float
    lanes: int
    road_type: str
    baseline_traffic_weight: float
    is_bottleneck: bool = False
    start_xy: tuple[float, float] = (0.0, 0.0)
    end_xy: tuple[float, float] = (0.0, 0.0)

    def to_dict(self) -> dict[str, Any]:
        """Serialize road segment to a JSON-compatible dictionary."""
        return {
            "segment_id": self.segment_id,
            "name": self.name,
            "length_m": float(self.length_m),
            "lanes": int(self.lanes),
            "road_type": self.road_type,
            "baseline_traffic_weight": float(self.baseline_traffic_weight),
            "is_bottleneck": bool(self.is_bottleneck),
            "start_xy": [float(self.start_xy[0]), float(self.start_xy[1])],
            "end_xy": [float(self.end_xy[0]), float(self.end_xy[1])],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RoadSegment:
        """Deserialize road segment from a dictionary."""
        start_xy = tuple(float(v) for v in data.get("start_xy", (0.0, 0.0)))
        end_xy = tuple(float(v) for v in data.get("end_xy", (0.0, 0.0)))
        if len(start_xy) != 2 or len(end_xy) != 2:
            raise ValueError(
                f"Segment '{data.get('segment_id')}' coordinates must have 2 values."
            )
        return cls(
            segment_id=str(data["segment_id"]),
            name=str(data["name"]),
            length_m=float(data["length_m"]),
            lanes=int(data["lanes"]),
            road_type=str(data["road_type"]),
            baseline_traffic_weight=float(data["baseline_traffic_weight"]),
            is_bottleneck=bool(data.get("is_bottleneck", False)),
            start_xy=(start_xy[0], start_xy[1]),
            end_xy=(end_xy[0], end_xy[1]),
        )


@dataclass(frozen=True)
class CandidateCameraSite:
    """Candidate camera placement site with cost and segment coverage."""

    site_id: str
    name: str
    x: float
    y: float
    camera_type: str
    installation_cost: float
    annual_maintenance_cost: float
    field_of_view_m: float
    covered_segments: dict[str, float]
    nominal_reliability: float = 0.98

    def total_cost(self, horizon_years: float = 1.0) -> float:
        """Return total lifecycle cost over the given horizon in years."""
        if horizon_years < 0:
            raise ValueError("horizon_years must be non-negative.")
        return float(
            self.installation_cost + horizon_years * self.annual_maintenance_cost
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate camera site to a JSON-compatible dictionary."""
        return {
            "site_id": self.site_id,
            "name": self.name,
            "x": float(self.x),
            "y": float(self.y),
            "camera_type": self.camera_type,
            "installation_cost": float(self.installation_cost),
            "annual_maintenance_cost": float(self.annual_maintenance_cost),
            "field_of_view_m": float(self.field_of_view_m),
            "covered_segments": {
                str(k): float(v) for k, v in self.covered_segments.items()
            },
            "nominal_reliability": float(self.nominal_reliability),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CandidateCameraSite:
        """Deserialize candidate camera site from a dictionary."""
        covered = {
            str(seg_id): float(score)
            for seg_id, score in data.get("covered_segments", {}).items()
        }
        return cls(
            site_id=str(data["site_id"]),
            name=str(data["name"]),
            x=float(data["x"]),
            y=float(data["y"]),
            camera_type=str(data["camera_type"]),
            installation_cost=float(data["installation_cost"]),
            annual_maintenance_cost=float(data["annual_maintenance_cost"]),
            field_of_view_m=float(data["field_of_view_m"]),
            covered_segments=covered,
            nominal_reliability=float(data.get("nominal_reliability", 0.98)),
        )


@dataclass
class CameraNetwork:
    """Configurable network of road segments and candidate camera sites."""

    name: str
    segments: dict[str, RoadSegment]
    edges: list[tuple[str, str]]
    sites: dict[str, CandidateCameraSite]
    default_budget: float
    cost_horizon_years: float = 1.0
    coverage_threshold: float = 0.5
    is_simulated: bool = True
    simulation_assumptions: list[str] = field(
        default_factory=lambda: list(DEFAULT_SIMULATION_ASSUMPTIONS)
    )

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate topology, costs, coverage bounds, and budget parameters."""
        if not self.segments:
            raise ValueError("CameraNetwork must contain at least one road segment.")
        if not self.sites:
            raise ValueError("CameraNetwork must contain at least one camera site.")
        if self.default_budget <= 0:
            raise ValueError("default_budget must be positive.")
        if self.cost_horizon_years < 0:
            raise ValueError("cost_horizon_years must be non-negative.")
        if not (0.0 < self.coverage_threshold <= 1.0):
            raise ValueError("coverage_threshold must be in (0.0, 1.0].")

        for seg_id, seg in self.segments.items():
            if seg.segment_id != seg_id:
                raise ValueError(
                    f"Segment key '{seg_id}' does not match segment_id '{seg.segment_id}'."
                )
            if seg.length_m <= 0:
                raise ValueError(f"Segment '{seg_id}' length_m must be positive.")
            if seg.lanes <= 0:
                raise ValueError(f"Segment '{seg_id}' lanes must be positive.")
            if not (0.0 <= seg.baseline_traffic_weight <= 1.0):
                raise ValueError(
                    f"Segment '{seg_id}' baseline_traffic_weight must be in [0, 1]."
                )

        for src_seg, dst_seg in self.edges:
            if src_seg not in self.segments or dst_seg not in self.segments:
                raise ValueError(
                    f"Edge ({src_seg}, {dst_seg}) references unknown road segment."
                )
            if src_seg == dst_seg:
                raise ValueError(f"Self-loop edge ({src_seg}, {dst_seg}) is not allowed.")

        for site_id, site in self.sites.items():
            if site.site_id != site_id:
                raise ValueError(
                    f"Site key '{site_id}' does not match site_id '{site.site_id}'."
                )
            if site.installation_cost < 0 or site.annual_maintenance_cost < 0:
                raise ValueError(f"Site '{site_id}' costs must be non-negative.")
            if site.field_of_view_m <= 0:
                raise ValueError(f"Site '{site_id}' field_of_view_m must be positive.")
            if not (0.0 < site.nominal_reliability <= 1.0):
                raise ValueError(
                    f"Site '{site_id}' nominal_reliability must be in (0, 1]."
                )
            for seg_id, score in site.covered_segments.items():
                if seg_id not in self.segments:
                    raise ValueError(
                        f"Site '{site_id}' references unknown segment '{seg_id}'."
                    )
                if not (0.0 < score <= 1.0):
                    raise ValueError(
                        f"Site '{site_id}' coverage score for '{seg_id}' must be in (0, 1]."
                    )

    @property
    def site_ids(self) -> list[str]:
        """Return ordered candidate camera site IDs."""
        return list(self.sites.keys())

    @property
    def segment_ids(self) -> list[str]:
        """Return ordered road segment IDs."""
        return list(self.segments.keys())

    def site_cost(self, site_id: str) -> float:
        """Return total lifecycle cost for one candidate camera site."""
        return self.sites[site_id].total_cost(self.cost_horizon_years)

    def coverage_matrix(
        self,
        binary: bool = False,
        threshold: float | None = None,
    ) -> pd.DataFrame:
        """Build a sites x segments coverage matrix DataFrame.

        Args:
            binary: If True, return 0/1 coverage where quality >= threshold.
            threshold: Minimum quality required for binary coverage. Defaults
                to ``self.coverage_threshold``.
        """
        cutoff = self.coverage_threshold if threshold is None else threshold
        if not (0.0 < cutoff <= 1.0):
            raise ValueError("threshold must be in (0.0, 1.0].")

        site_keys = self.site_ids
        seg_keys = self.segment_ids
        matrix = np.zeros((len(site_keys), len(seg_keys)), dtype=float)

        seg_index = {seg_id: idx for idx, seg_id in enumerate(seg_keys)}
        for row_idx, site_id in enumerate(site_keys):
            for seg_id, quality in self.sites[site_id].covered_segments.items():
                col_idx = seg_index[seg_id]
                if binary:
                    matrix[row_idx, col_idx] = 1.0 if quality >= cutoff else 0.0
                else:
                    matrix[row_idx, col_idx] = quality

        if binary:
            return pd.DataFrame(matrix.astype(int), index=site_keys, columns=seg_keys)
        return pd.DataFrame(np.round(matrix, 4), index=site_keys, columns=seg_keys)

    def to_road_graph(self) -> nx.DiGraph:
        """Return directed graph of road segments and traffic connectivity."""
        graph = nx.DiGraph()
        for seg_id, seg in self.segments.items():
            graph.add_node(
                seg_id,
                name=seg.name,
                length_m=seg.length_m,
                lanes=seg.lanes,
                road_type=seg.road_type,
                baseline_traffic_weight=seg.baseline_traffic_weight,
                is_bottleneck=seg.is_bottleneck,
            )
        for src_seg, dst_seg in self.edges:
            graph.add_edge(src_seg, dst_seg)
        return graph

    def to_site_graph(self) -> nx.Graph:
        """Return undirected graph connecting candidate sites that share or adjoin segments."""
        road_graph = self.to_road_graph().to_undirected()
        graph = nx.Graph()

        for site_id, site in self.sites.items():
            graph.add_node(
                site_id,
                name=site.name,
                x=site.x,
                y=site.y,
                cost=site.total_cost(self.cost_horizon_years),
                camera_type=site.camera_type,
            )

        site_keys = self.site_ids
        for i, site_a in enumerate(site_keys):
            segs_a = {
                s
                for s, q in self.sites[site_a].covered_segments.items()
                if q >= self.coverage_threshold
            }
            expanded_a = set(segs_a)
            for seg in segs_a:
                expanded_a.update(road_graph.neighbors(seg))

            for site_b in site_keys[i + 1 :]:
                segs_b = {
                    s
                    for s, q in self.sites[site_b].covered_segments.items()
                    if q >= self.coverage_threshold
                }
                shared = segs_a & segs_b
                adjacent = expanded_a & segs_b
                if shared or adjacent:
                    dist = float(
                        np.hypot(
                            self.sites[site_a].x - self.sites[site_b].x,
                            self.sites[site_a].y - self.sites[site_b].y,
                        )
                    )
                    graph.add_edge(
                        site_a,
                        site_b,
                        shared_segments=len(shared),
                        adjacent_segments=len(adjacent),
                        distance_m=round(dist, 2),
                    )
        return graph

    def evaluate_selection(
        self,
        selected_site_ids: Iterable[str],
        budget: float | None = None,
    ) -> dict[str, Any]:
        """Evaluate cost, coverage, and redundancy of a candidate camera subset."""
        ordered_unique: list[str] = []
        seen: set[str] = set()
        for site_id in selected_site_ids:
            if site_id not in self.sites:
                raise ValueError(f"Unknown camera site '{site_id}'.")
            if site_id not in seen:
                seen.add(site_id)
                ordered_unique.append(site_id)

        active_budget = self.default_budget if budget is None else float(budget)
        if active_budget <= 0:
            raise ValueError("budget must be positive.")

        install_cost = sum(
            self.sites[sid].installation_cost for sid in ordered_unique
        )
        maint_cost = sum(
            self.sites[sid].annual_maintenance_cost * self.cost_horizon_years
            for sid in ordered_unique
        )
        total_cost = install_cost + maint_cost

        max_quality_per_seg: dict[str, float] = {
            seg_id: 0.0 for seg_id in self.segment_ids
        }
        cover_count_per_seg: dict[str, int] = {
            seg_id: 0 for seg_id in self.segment_ids
        }

        for site_id in ordered_unique:
            for seg_id, quality in self.sites[site_id].covered_segments.items():
                if quality > max_quality_per_seg[seg_id]:
                    max_quality_per_seg[seg_id] = quality
                if quality >= self.coverage_threshold:
                    cover_count_per_seg[seg_id] += 1

        covered_segments = [
            seg_id
            for seg_id, count in cover_count_per_seg.items()
            if count > 0
        ]
        redundant_segments = [
            seg_id
            for seg_id, count in cover_count_per_seg.items()
            if count >= 2
        ]

        total_segments = len(self.segments)
        total_weight = sum(
            seg.baseline_traffic_weight for seg in self.segments.values()
        )
        covered_weight = sum(
            self.segments[seg_id].baseline_traffic_weight
            for seg_id in covered_segments
        )
        quality_weighted_score = sum(
            self.segments[seg_id].baseline_traffic_weight
            * max_quality_per_seg[seg_id]
            for seg_id in self.segment_ids
        )

        bottlenecks = [
            seg_id for seg_id, seg in self.segments.items() if seg.is_bottleneck
        ]
        covered_bottlenecks = [
            seg_id for seg_id in bottlenecks if seg_id in covered_segments
        ]

        return {
            "selected_sites": ordered_unique,
            "num_cameras": len(ordered_unique),
            "budget": round(active_budget, 2),
            "installation_cost": round(install_cost, 2),
            "maintenance_cost": round(maint_cost, 2),
            "total_cost": round(total_cost, 2),
            "within_budget": total_cost <= active_budget + 1e-9,
            "budget_utilization": round(total_cost / active_budget, 4),
            "covered_segments": covered_segments,
            "num_segments_covered": len(covered_segments),
            "total_segments": total_segments,
            "coverage_ratio": round(len(covered_segments) / total_segments, 4),
            "traffic_weighted_coverage": (
                round(covered_weight / total_weight, 4) if total_weight > 0 else 0.0
            ),
            "quality_weighted_coverage": (
                round(quality_weighted_score / total_weight, 4)
                if total_weight > 0
                else 0.0
            ),
            "mean_segment_quality": round(
                float(np.mean(list(max_quality_per_seg.values()))), 4
            ),
            "bottleneck_coverage_ratio": (
                round(len(covered_bottlenecks) / len(bottlenecks), 4)
                if bottlenecks
                else 1.0
            ),
            "redundant_segments": redundant_segments,
            "redundancy_ratio": round(
                len(redundant_segments) / total_segments, 4
            ),
        }

    def sites_dataframe(self) -> pd.DataFrame:
        """Return candidate camera sites summary table."""
        rows = []
        for site_id, site in self.sites.items():
            binary_segs = [
                seg_id
                for seg_id, q in site.covered_segments.items()
                if q >= self.coverage_threshold
            ]
            rows.append(
                {
                    "site_id": site_id,
                    "name": site.name,
                    "x": site.x,
                    "y": site.y,
                    "camera_type": site.camera_type,
                    "installation_cost": site.installation_cost,
                    "annual_maintenance_cost": site.annual_maintenance_cost,
                    "total_cost": site.total_cost(self.cost_horizon_years),
                    "field_of_view_m": site.field_of_view_m,
                    "nominal_reliability": site.nominal_reliability,
                    "num_covered_segments": len(binary_segs),
                    "covered_segments": ";".join(binary_segs),
                }
            )
        return pd.DataFrame(rows)

    def segments_dataframe(self) -> pd.DataFrame:
        """Return road segments summary table."""
        rows = []
        for seg_id, seg in self.segments.items():
            covering_sites = [
                sid
                for sid, site in self.sites.items()
                if site.covered_segments.get(seg_id, 0.0)
                >= self.coverage_threshold
            ]
            rows.append(
                {
                    "segment_id": seg_id,
                    "name": seg.name,
                    "length_m": seg.length_m,
                    "lanes": seg.lanes,
                    "road_type": seg.road_type,
                    "baseline_traffic_weight": seg.baseline_traffic_weight,
                    "is_bottleneck": seg.is_bottleneck,
                    "num_covering_sites": len(covering_sites),
                    "covering_sites": ";".join(covering_sites),
                }
            )
        return pd.DataFrame(rows)

    def export_summary_tables(
        self, output_dir: Path | str = DEFAULT_OUTPUT_DIR
    ) -> dict[str, Path]:
        """Export sites, segments, and coverage matrices as CSV files."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        sites_csv = out_path / "camera_network_sites.csv"
        segments_csv = out_path / "camera_network_segments.csv"
        coverage_quality_csv = out_path / "camera_coverage_quality_matrix.csv"
        coverage_binary_csv = out_path / "camera_coverage_binary_matrix.csv"

        self.sites_dataframe().to_csv(sites_csv, index=False)
        self.segments_dataframe().to_csv(segments_csv, index=False)
        self.coverage_matrix(binary=False).to_csv(coverage_quality_csv)
        self.coverage_matrix(binary=True).to_csv(coverage_binary_csv)

        return {
            "sites_csv": sites_csv,
            "segments_csv": segments_csv,
            "coverage_quality_csv": coverage_quality_csv,
            "coverage_binary_csv": coverage_binary_csv,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete camera network configuration."""
        return {
            "name": self.name,
            "is_simulated": self.is_simulated,
            "default_budget": float(self.default_budget),
            "cost_horizon_years": float(self.cost_horizon_years),
            "coverage_threshold": float(self.coverage_threshold),
            "simulation_assumptions": list(self.simulation_assumptions),
            "segments": [seg.to_dict() for seg in self.segments.values()],
            "edges": [[u, v] for u, v in self.edges],
            "sites": [site.to_dict() for site in self.sites.values()],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CameraNetwork:
        """Load a CameraNetwork from a parsed dictionary."""
        segments = {
            item["segment_id"]: RoadSegment.from_dict(item)
            for item in data["segments"]
        }
        edges = [(str(u), str(v)) for u, v in data.get("edges", [])]
        sites = {
            item["site_id"]: CandidateCameraSite.from_dict(item)
            for item in data["sites"]
        }
        return cls(
            name=str(data["name"]),
            segments=segments,
            edges=edges,
            sites=sites,
            default_budget=float(data["default_budget"]),
            cost_horizon_years=float(data.get("cost_horizon_years", 1.0)),
            coverage_threshold=float(data.get("coverage_threshold", 0.5)),
            is_simulated=bool(data.get("is_simulated", True)),
            simulation_assumptions=list(
                data.get("simulation_assumptions", DEFAULT_SIMULATION_ASSUMPTIONS)
            ),
        )

    def to_json(self, path: Path | str) -> Path:
        """Save network configuration to a JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return target

    @classmethod
    def from_json(cls, path: Path | str) -> CameraNetwork:
        """Load network configuration from a JSON file."""
        source = Path(path)
        with source.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)


def build_default_simulated_network() -> CameraNetwork:
    """Build the default simulated 14-segment, 12-site urban road corridor.

    The topology models a synthetic multi-arterial corridor with:
    - Main Eastbound Arterial (SEG_01 -> SEG_02 -> SEG_03 -> SEG_04)
    - Main Westbound Arterial (SEG_05 -> SEG_06 -> SEG_07 -> SEG_08)
    - North-South Cross-Street 1 & 2 (SEG_09..SEG_12)
    - Secondary Bypass / Connector Loop (SEG_13, SEG_14)

    Twelve candidate camera sites span three hardware/cost tiers so placement
    optimization faces realistic budget-vs-coverage trade-offs.
    """
    segments_list = [
        RoadSegment(
            "SEG_01", "Main Arterial EB - West Entry", 320.0, 3, "arterial",
            0.72, False, (0.0, 200.0), (320.0, 200.0),
        ),
        RoadSegment(
            "SEG_02", "Main Arterial EB - Junction 1 Approach", 280.0, 3, "arterial",
            0.92, True, (320.0, 200.0), (600.0, 200.0),
        ),
        RoadSegment(
            "SEG_03", "Main Arterial EB - Central Merge", 300.0, 3, "arterial",
            0.95, True, (600.0, 200.0), (900.0, 200.0),
        ),
        RoadSegment(
            "SEG_04", "Main Arterial EB - East Exit", 320.0, 3, "arterial",
            0.68, False, (900.0, 200.0), (1220.0, 200.0),
        ),
        RoadSegment(
            "SEG_05", "Main Arterial WB - East Entry", 320.0, 3, "arterial",
            0.70, False, (1220.0, 230.0), (900.0, 230.0),
        ),
        RoadSegment(
            "SEG_06", "Main Arterial WB - Junction 2 Approach", 300.0, 3, "arterial",
            0.88, True, (900.0, 230.0), (600.0, 230.0),
        ),
        RoadSegment(
            "SEG_07", "Main Arterial WB - Central Segment", 280.0, 3, "arterial",
            0.80, False, (600.0, 230.0), (320.0, 230.0),
        ),
        RoadSegment(
            "SEG_08", "Main Arterial WB - West Exit", 320.0, 3, "arterial",
            0.62, False, (320.0, 230.0), (0.0, 230.0),
        ),
        RoadSegment(
            "SEG_09", "North Cross St - Junction 1 Southbound", 260.0, 2, "connector",
            0.76, False, (460.0, 460.0), (460.0, 215.0),
        ),
        RoadSegment(
            "SEG_10", "South Cross St - Junction 1 Northbound", 260.0, 2, "connector",
            0.65, False, (460.0, 0.0), (460.0, 215.0),
        ),
        RoadSegment(
            "SEG_11", "North Cross St - Junction 2 Southbound", 260.0, 2, "connector",
            0.84, True, (840.0, 460.0), (840.0, 215.0),
        ),
        RoadSegment(
            "SEG_12", "South Cross St - Junction 2 Northbound", 260.0, 2, "connector",
            0.60, False, (840.0, 0.0), (840.0, 215.0),
        ),
        RoadSegment(
            "SEG_13", "Northern Bypass - West Link", 420.0, 2, "highway_ramp",
            0.55, False, (460.0, 460.0), (650.0, 460.0),
        ),
        RoadSegment(
            "SEG_14", "Northern Bypass - East Link", 420.0, 2, "highway_ramp",
            0.58, False, (650.0, 460.0), (840.0, 460.0),
        ),
    ]
    segments = {seg.segment_id: seg for seg in segments_list}

    edges = [
        ("SEG_01", "SEG_02"),
        ("SEG_02", "SEG_03"),
        ("SEG_03", "SEG_04"),
        ("SEG_05", "SEG_06"),
        ("SEG_06", "SEG_07"),
        ("SEG_07", "SEG_08"),
        ("SEG_09", "SEG_02"),
        ("SEG_09", "SEG_07"),
        ("SEG_10", "SEG_02"),
        ("SEG_10", "SEG_07"),
        ("SEG_11", "SEG_03"),
        ("SEG_11", "SEG_06"),
        ("SEG_12", "SEG_03"),
        ("SEG_12", "SEG_06"),
        ("SEG_09", "SEG_13"),
        ("SEG_13", "SEG_14"),
        ("SEG_14", "SEG_11"),
    ]

    sites_list = [
        CandidateCameraSite(
            "CAM_01", "West Entry Pole", 160.0, 215.0, "standard_fixed",
            2200.0, 350.0, 180.0,
            {"SEG_01": 0.92, "SEG_08": 0.85},
            nominal_reliability=0.98,
        ),
        CandidateCameraSite(
            "CAM_02", "West-Central Mast", 360.0, 215.0, "mid_dual_lane",
            3100.0, 480.0, 220.0,
            {"SEG_01": 0.60, "SEG_02": 0.88, "SEG_07": 0.82},
            nominal_reliability=0.97,
        ),
        CandidateCameraSite(
            "CAM_03", "Junction 1 Gantry (High-Mount)", 460.0, 215.0, "high_mount_4k",
            4800.0, 720.0, 280.0,
            {"SEG_02": 0.95, "SEG_07": 0.90, "SEG_09": 0.86, "SEG_10": 0.84},
            nominal_reliability=0.99,
        ),
        CandidateCameraSite(
            "CAM_04", "South Cross 1 Pole", 460.0, 90.0, "standard_fixed",
            1900.0, 300.0, 150.0,
            {"SEG_10": 0.94},
            nominal_reliability=0.97,
        ),
        CandidateCameraSite(
            "CAM_05", "North Cross 1 Intersection", 460.0, 380.0, "mid_dual_lane",
            2900.0, 440.0, 210.0,
            {"SEG_09": 0.93, "SEG_13": 0.78},
            nominal_reliability=0.98,
        ),
        CandidateCameraSite(
            "CAM_06", "Central Corridor Tower", 630.0, 215.0, "high_mount_4k",
            4600.0, 680.0, 275.0,
            {"SEG_02": 0.72, "SEG_03": 0.94, "SEG_06": 0.92, "SEG_07": 0.68},
            nominal_reliability=0.98,
        ),
        CandidateCameraSite(
            "CAM_07", "Bypass Midpoint Pole", 650.0, 460.0, "mid_dual_lane",
            2700.0, 400.0, 240.0,
            {"SEG_13": 0.91, "SEG_14": 0.90},
            nominal_reliability=0.96,
        ),
        CandidateCameraSite(
            "CAM_08", "Junction 2 Gantry (High-Mount)", 840.0, 215.0, "high_mount_4k",
            4900.0, 740.0, 280.0,
            {"SEG_03": 0.91, "SEG_06": 0.95, "SEG_11": 0.88, "SEG_12": 0.85},
            nominal_reliability=0.99,
        ),
        CandidateCameraSite(
            "CAM_09", "South Cross 2 Pole", 840.0, 90.0, "standard_fixed",
            1950.0, 300.0, 150.0,
            {"SEG_12": 0.93},
            nominal_reliability=0.97,
        ),
        CandidateCameraSite(
            "CAM_10", "North Cross 2 Intersection", 840.0, 380.0, "mid_dual_lane",
            3000.0, 450.0, 210.0,
            {"SEG_11": 0.94, "SEG_14": 0.76},
            nominal_reliability=0.98,
        ),
        CandidateCameraSite(
            "CAM_11", "East-Central Mast", 960.0, 215.0, "mid_dual_lane",
            3150.0, 480.0, 220.0,
            {"SEG_03": 0.65, "SEG_04": 0.86, "SEG_05": 0.84, "SEG_06": 0.58},
            nominal_reliability=0.97,
        ),
        CandidateCameraSite(
            "CAM_12", "East Entry/Exit Pole", 1080.0, 215.0, "standard_fixed",
            2250.0, 350.0, 180.0,
            {"SEG_04": 0.93, "SEG_05": 0.91},
            nominal_reliability=0.98,
        ),
    ]
    sites = {site.site_id: site for site in sites_list}

    return CameraNetwork(
        name="Simulated Urban Corridor Camera Network (12 Sites / 14 Segments)",
        segments=segments,
        edges=edges,
        sites=sites,
        default_budget=18000.0,
        cost_horizon_years=1.0,
        coverage_threshold=0.5,
        is_simulated=True,
        simulation_assumptions=list(DEFAULT_SIMULATION_ASSUMPTIONS),
    )


def load_camera_network(config_path: Path | str | None = None) -> CameraNetwork:
    """Load a CameraNetwork from JSON if given or present, else build default."""
    if config_path is not None:
        return CameraNetwork.from_json(config_path)
    if DEFAULT_CONFIG_PATH.exists():
        return CameraNetwork.from_json(DEFAULT_CONFIG_PATH)
    return build_default_simulated_network()


def main() -> None:
    """CLI entrypoint to validate, summarize, and export the camera network."""
    parser = argparse.ArgumentParser(
        description="Build/load configurable camera network and export Phase 1 tables."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to a camera network JSON config file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where summary CSV tables will be written.",
    )
    parser.add_argument(
        "--write-default-config",
        type=Path,
        default=None,
        help="Optional path to write the default simulated JSON config.",
    )
    args = parser.parse_args()

    network = load_camera_network(args.config)
    if args.write_default_config is not None:
        written = network.to_json(args.write_default_config)
        print(f"Wrote network config JSON to: {written}")

    exported = network.export_summary_tables(args.output_dir)
    all_selected = network.evaluate_selection(network.site_ids)

    print("=" * 60)
    print(f"Network: {network.name}")
    print(f"Simulated Topology: {network.is_simulated}")
    print(
        f"Road Segments: {len(network.segments)} | "
        f"Directed Edges: {len(network.edges)} | "
        f"Candidate Sites: {len(network.sites)}"
    )
    print(
        f"Default Budget (horizon={network.cost_horizon_years} yr): "
        f"${network.default_budget:,.2f}"
    )
    print(
        f"Full-Deployment Cost (all {len(network.sites)} sites): "
        f"${all_selected['total_cost']:,.2f} | "
        f"Coverage: {all_selected['coverage_ratio'] * 100:.1f}%"
    )
    print("Exported Phase 1 summary files:")
    for label, path in exported.items():
        print(f"  - {label}: {path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
