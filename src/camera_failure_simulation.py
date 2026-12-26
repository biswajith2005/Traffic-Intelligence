"""Phase 3 (Part A & D): Camera Failure Simulation and Reusable Dropout Masking.

Simulates realistic camera failure scenarios over a deployed subset of sites
from a ``CameraNetwork`` (Phase 1) and placement selection (Phase 2), measures
coverage degradation, and provides a reusable ``CameraDropoutMasker`` utility
for downstream forecasting models.

IMPORTANT:
    Coverage degradation metrics reflect the configured road network topology
    (simulated by default). Forecasting-model dropout training is **pending**
    Member 2's forecasting model interface; this module provides the masking
    utility without fabricating training or forecasting metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd

from camera_network import CameraNetwork


DEFAULT_DROPOUT_RATES: tuple[float, ...] = (0.10, 0.20, 0.30, 0.50)


@dataclass(frozen=True)
class FailureScenario:
    """Boolean availability schedule across deployed cameras and timesteps.

    Attributes:
        scenario_name: Unique identifier for the failure scenario.
        failure_type: Category (single, multiple, random_dropout, intermittent,
            most_important, all_unavailable).
        deployed_sites: Ordered list of deployed camera site IDs.
        availability_mask: Boolean array of shape ``(num_steps, num_cameras)``
            where ``True`` = camera online and ``False`` = camera failed/missing.
        description: Human-readable summary of the simulated failure mode.
        metadata: Optional structured parameters (seed, outage rate, etc.).
    """

    scenario_name: str
    failure_type: str
    deployed_sites: tuple[str, ...]
    availability_mask: np.ndarray
    description: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        mask = np.asarray(self.availability_mask, dtype=bool)
        if mask.ndim != 2:
            raise ValueError("availability_mask must be a 2D array (T, N_cameras).")
        if mask.shape[1] != len(self.deployed_sites):
            raise ValueError(
                f"availability_mask columns ({mask.shape[1]}) must match "
                f"deployed_sites ({len(self.deployed_sites)})."
            )
        if mask.shape[0] <= 0:
            raise ValueError("availability_mask must have at least 1 timestep.")
        object.__setattr__(self, "availability_mask", mask)

    @property
    def num_steps(self) -> int:
        return int(self.availability_mask.shape[0])

    @property
    def num_cameras(self) -> int:
        return int(self.availability_mask.shape[1])

    @property
    def realized_missing_rate(self) -> float:
        """Fraction of camera-timestep observations that are unavailable."""
        return float(1.0 - np.mean(self.availability_mask))

    def to_dataframe(self) -> pd.DataFrame:
        """Return availability mask as a boolean DataFrame indexed by step."""
        return pd.DataFrame(
            self.availability_mask,
            columns=list(self.deployed_sites),
        )


def _validate_deployed_sites(
    network: CameraNetwork,
    deployed_sites: Iterable[str],
) -> tuple[str, ...]:
    sites = tuple(dict.fromkeys(deployed_sites))
    if not sites:
        raise ValueError("deployed_sites must contain at least one camera site.")
    for sid in sites:
        if sid not in network.sites:
            raise ValueError(f"Unknown camera site '{sid}' not in network.")
    return sites


def rank_deployed_cameras_by_importance(
    network: CameraNetwork,
    deployed_sites: Iterable[str],
) -> list[dict[str, Any]]:
    """Rank deployed cameras by leave-one-out drop in quality_weighted_coverage."""
    sites = _validate_deployed_sites(network, deployed_sites)
    baseline = network.evaluate_selection(sites)
    base_qwc = baseline["quality_weighted_coverage"]
    base_cov = baseline["coverage_ratio"]

    rankings: list[dict[str, Any]] = []
    for sid in sites:
        remaining = [other for other in sites if other != sid]
        reduced = network.evaluate_selection(remaining)
        qwc_drop = base_qwc - reduced["quality_weighted_coverage"]
        cov_drop = base_cov - reduced["coverage_ratio"]
        rankings.append(
            {
                "site_id": sid,
                "quality_weighted_coverage_drop": round(float(qwc_drop), 6),
                "coverage_ratio_drop": round(float(cov_drop), 6),
                "site_cost": network.site_cost(sid),
            }
        )

    rankings.sort(
        key=lambda r: (
            -r["quality_weighted_coverage_drop"],
            -r["coverage_ratio_drop"],
            r["site_id"],
        )
    )
    return rankings


def simulate_single_camera_failure(
    network: CameraNetwork,
    deployed_sites: Iterable[str],
    failed_site: str | None = None,
    num_steps: int = 120,
) -> FailureScenario:
    """Simulate persistent outage of one deployed camera across all timesteps."""
    sites = _validate_deployed_sites(network, deployed_sites)
    if num_steps <= 0:
        raise ValueError("num_steps must be positive.")

    target = sites[0] if failed_site is None else failed_site
    if target not in sites:
        raise ValueError(f"failed_site '{target}' is not in deployed_sites.")

    mask = np.ones((num_steps, len(sites)), dtype=bool)
    mask[:, sites.index(target)] = False
    return FailureScenario(
        scenario_name=f"single_failure_{target}",
        failure_type="single_camera",
        deployed_sites=sites,
        availability_mask=mask,
        description=f"Persistent single-camera failure of {target}.",
        metadata={"failed_sites": [target]},
    )


def simulate_multiple_camera_failure(
    network: CameraNetwork,
    deployed_sites: Iterable[str],
    failed_sites: Iterable[str] | None = None,
    num_failed: int = 2,
    num_steps: int = 120,
) -> FailureScenario:
    """Simulate persistent simultaneous outage of multiple deployed cameras."""
    sites = _validate_deployed_sites(network, deployed_sites)
    if num_steps <= 0:
        raise ValueError("num_steps must be positive.")

    if failed_sites is None:
        if num_failed < 2 or num_failed > len(sites):
            raise ValueError(
                f"num_failed must be between 2 and {len(sites)} for multi-camera failure."
            )
        ranked = rank_deployed_cameras_by_importance(network, sites)
        targets = [r["site_id"] for r in ranked[:num_failed]]
    else:
        targets = list(dict.fromkeys(failed_sites))
        if len(targets) < 2:
            raise ValueError("failed_sites must contain at least 2 distinct cameras.")
        for sid in targets:
            if sid not in sites:
                raise ValueError(f"failed_site '{sid}' is not in deployed_sites.")

    mask = np.ones((num_steps, len(sites)), dtype=bool)
    for sid in targets:
        mask[:, sites.index(sid)] = False

    return FailureScenario(
        scenario_name=f"multi_failure_{len(targets)}cams",
        failure_type="multiple_camera",
        deployed_sites=sites,
        availability_mask=mask,
        description=(
            f"Persistent simultaneous failure of {len(targets)} cameras: "
            f"{', '.join(targets)}."
        ),
        metadata={"failed_sites": targets},
    )


def simulate_random_dropout(
    network: CameraNetwork,
    deployed_sites: Iterable[str],
    dropout_rate: float,
    num_steps: int = 120,
    seed: int = 42,
) -> FailureScenario:
    """Simulate independent random camera dropout at a specified missing rate."""
    sites = _validate_deployed_sites(network, deployed_sites)
    if num_steps <= 0:
        raise ValueError("num_steps must be positive.")
    if not (0.0 <= dropout_rate <= 1.0):
        raise ValueError("dropout_rate must be in [0.0, 1.0].")

    rng = np.random.default_rng(seed)
    mask = rng.random((num_steps, len(sites))) >= dropout_rate
    pct = int(round(dropout_rate * 100))
    return FailureScenario(
        scenario_name=f"random_dropout_{pct}pct",
        failure_type="random_dropout",
        deployed_sites=sites,
        availability_mask=mask,
        description=(
            f"Independent random camera dropout at target rate {pct}% (seed={seed})."
        ),
        metadata={"target_dropout_rate": float(dropout_rate), "seed": int(seed)},
    )


def simulate_intermittent_outages(
    network: CameraNetwork,
    deployed_sites: Iterable[str],
    outage_prob: float = 0.04,
    burst_length: int = 8,
    num_steps: int = 120,
    seed: int = 42,
) -> FailureScenario:
    """Simulate temporary/intermittent contiguous burst outages across cameras."""
    sites = _validate_deployed_sites(network, deployed_sites)
    if num_steps <= 0 or burst_length <= 0:
        raise ValueError("num_steps and burst_length must be positive.")
    if not (0.0 <= outage_prob <= 1.0):
        raise ValueError("outage_prob must be in [0.0, 1.0].")

    rng = np.random.default_rng(seed)
    mask = np.ones((num_steps, len(sites)), dtype=bool)
    for col in range(len(sites)):
        t = 0
        while t < num_steps:
            if rng.random() < outage_prob:
                end = min(num_steps, t + burst_length)
                mask[t:end, col] = False
                t = end + 1  # enforce at least 1 online step between bursts
            else:
                t += 1

    return FailureScenario(
        scenario_name="intermittent_outages",
        failure_type="intermittent",
        deployed_sites=sites,
        availability_mask=mask,
        description=(
            f"Temporary intermittent burst outages (start_prob={outage_prob}, "
            f"burst_len={burst_length}, seed={seed})."
        ),
        metadata={
            "outage_prob": float(outage_prob),
            "burst_length": int(burst_length),
            "seed": int(seed),
        },
    )


def simulate_most_important_camera_failure(
    network: CameraNetwork,
    deployed_sites: Iterable[str],
    num_steps: int = 120,
) -> FailureScenario:
    """Simulate persistent failure of the highest marginal-impact deployed camera."""
    sites = _validate_deployed_sites(network, deployed_sites)
    rankings = rank_deployed_cameras_by_importance(network, sites)
    most_important = rankings[0]["site_id"]
    base = simulate_single_camera_failure(
        network, sites, failed_site=most_important, num_steps=num_steps
    )
    return FailureScenario(
        scenario_name="most_important_camera_failure",
        failure_type="most_important",
        deployed_sites=base.deployed_sites,
        availability_mask=base.availability_mask,
        description=(
            f"Persistent failure of most important selected camera {most_important} "
            f"(marginal QWC drop={rankings[0]['quality_weighted_coverage_drop']:.4f})."
        ),
        metadata={"failed_sites": [most_important], "importance_ranking": rankings},
    )


def simulate_all_cameras_unavailable(
    network: CameraNetwork,
    deployed_sites: Iterable[str],
    num_steps: int = 120,
) -> FailureScenario:
    """Simulate total sensor blackout where all deployed cameras are offline."""
    sites = _validate_deployed_sites(network, deployed_sites)
    if num_steps <= 0:
        raise ValueError("num_steps must be positive.")

    mask = np.zeros((num_steps, len(sites)), dtype=bool)
    return FailureScenario(
        scenario_name="all_cameras_unavailable",
        failure_type="all_unavailable",
        deployed_sites=sites,
        availability_mask=mask,
        description="Total outage: all deployed cameras unavailable.",
        metadata={"failed_sites": list(sites)},
    )


def build_standard_failure_suite(
    network: CameraNetwork,
    deployed_sites: Iterable[str],
    num_steps: int = 120,
    seed: int = 42,
) -> list[FailureScenario]:
    """Build the complete Phase 3 suite of camera failure scenarios."""
    sites = _validate_deployed_sites(network, deployed_sites)
    rankings = rank_deployed_cameras_by_importance(network, sites)
    # Pick a secondary (non-top) camera for single_camera_failure so it contrasts
    # cleanly with most_important_camera_failure when >=2 cameras are deployed.
    secondary_cam = rankings[1]["site_id"] if len(rankings) >= 2 else rankings[0]["site_id"]

    scenarios: list[FailureScenario] = [
        simulate_single_camera_failure(
            network, sites, failed_site=secondary_cam, num_steps=num_steps
        ),
        simulate_most_important_camera_failure(network, sites, num_steps=num_steps),
    ]
    if len(sites) >= 2:
        scenarios.append(
            simulate_multiple_camera_failure(
                network, sites, num_failed=min(2, len(sites)), num_steps=num_steps
            )
        )
    for rate in DEFAULT_DROPOUT_RATES:
        scenarios.append(
            simulate_random_dropout(
                network, sites, dropout_rate=rate, num_steps=num_steps, seed=seed
            )
        )
    scenarios.append(
        simulate_intermittent_outages(
            network, sites, outage_prob=0.05, burst_length=8, num_steps=num_steps, seed=seed
        )
    )
    scenarios.append(
        simulate_all_cameras_unavailable(network, sites, num_steps=num_steps)
    )
    return scenarios


def evaluate_coverage_degradation(
    network: CameraNetwork,
    scenario: FailureScenario,
) -> dict[str, Any]:
    """Measure coverage degradation of a deployed set under a FailureScenario."""
    baseline = network.evaluate_selection(scenario.deployed_sites)
    sites = scenario.deployed_sites
    mask = scenario.availability_mask

    # Cache evaluation per unique active-camera boolean pattern for speed.
    cache: dict[tuple[bool, ...], dict[str, Any]] = {}
    cov_ratios = np.zeros(scenario.num_steps, dtype=float)
    traf_covs = np.zeros(scenario.num_steps, dtype=float)
    qual_covs = np.zeros(scenario.num_steps, dtype=float)
    bn_covs = np.zeros(scenario.num_steps, dtype=float)
    active_counts = np.zeros(scenario.num_steps, dtype=int)

    for t in range(scenario.num_steps):
        pattern = tuple(bool(v) for v in mask[t])
        if pattern not in cache:
            active = [sid for sid, is_up in zip(sites, pattern) if is_up]
            cache[pattern] = network.evaluate_selection(active)
        res = cache[pattern]
        cov_ratios[t] = res["coverage_ratio"]
        traf_covs[t] = res["traffic_weighted_coverage"]
        qual_covs[t] = res["quality_weighted_coverage"]
        bn_covs[t] = res["bottleneck_coverage_ratio"]
        active_counts[t] = res["num_cameras"]

    base_cov = baseline["coverage_ratio"]
    base_traf = baseline["traffic_weighted_coverage"]
    base_qual = baseline["quality_weighted_coverage"]
    base_bn = baseline["bottleneck_coverage_ratio"]

    mean_cov = float(np.mean(cov_ratios))
    mean_traf = float(np.mean(traf_covs))
    mean_qual = float(np.mean(qual_covs))
    mean_bn = float(np.mean(bn_covs))

    return {
        "scenario_name": scenario.scenario_name,
        "failure_type": scenario.failure_type,
        "num_deployed_cameras": len(sites),
        "num_steps": scenario.num_steps,
        "realized_missing_rate": round(scenario.realized_missing_rate, 4),
        "mean_active_cameras": round(float(np.mean(active_counts)), 4),
        "all_offline_steps": int(np.sum(active_counts == 0)),
        "baseline_coverage_ratio": base_cov,
        "mean_coverage_ratio": round(mean_cov, 4),
        "coverage_drop": round(base_cov - mean_cov, 4),
        "coverage_retained_pct": round((mean_cov / base_cov) * 100.0, 2) if base_cov > 0 else 0.0,
        "baseline_traffic_weighted_coverage": base_traf,
        "mean_traffic_weighted_coverage": round(mean_traf, 4),
        "traffic_weighted_retained_pct": (
            round((mean_traf / base_traf) * 100.0, 2) if base_traf > 0 else 0.0
        ),
        "baseline_quality_weighted_coverage": base_qual,
        "mean_quality_weighted_coverage": round(mean_qual, 4),
        "quality_weighted_retained_pct": (
            round((mean_qual / base_qual) * 100.0, 2) if base_qual > 0 else 0.0
        ),
        "baseline_bottleneck_coverage": base_bn,
        "mean_bottleneck_coverage": round(mean_bn, 4),
        "worst_step_coverage_ratio": round(float(np.min(cov_ratios)), 4),
        "description": scenario.description,
    }


@dataclass
class MaskedBatch:
    """Output container from ``CameraDropoutMasker.apply()``."""

    masked_features: np.ndarray
    availability_mask: np.ndarray
    features_with_mask: np.ndarray | None
    effective_dropout_rate: float


class CameraDropoutMasker:
    """Model-agnostic camera masking utility for dropout training & evaluation.

    Designed for integration with Member 2's forecasting model once its tensor
    and feature interface is finalized. Accepts 2D ``(T, N_cam)`` or 3D
    ``(B, T, N_cam)`` or 4D ``(B, T, N_cam, F)`` NumPy arrays (or DataFrames).

    Attributes:
        dropout_probs: Candidate dropout probabilities sampled per batch/window.
        burst_prob: Probability of applying an intermittent contiguous outage.
        burst_length: Contiguous outage window length when burst masking triggers.
        fill_value: Value placed in masked camera entries (default ``0.0``).
        append_mask_indicator: If True, returns ``features_with_mask`` with an
            explicit availability channel (1.0=online, 0.0=offline) appended along
            the feature axis so downstream models distinguish offline cameras
            from zero-traffic observations.
        forecasting_integration_status: Explicit status documenting whether
            Member 2's forecasting model is connected.
    """

    forecasting_integration_status: str = (
        "PENDING_MEMBER2_INTERFACE: Utility tested standalone; no Member 2 "
        "forecasting model is present in this repository yet."
    )

    def __init__(
        self,
        dropout_probs: Iterable[float] = (0.0, 0.10, 0.20, 0.30, 0.50),
        burst_prob: float = 0.0,
        burst_length: int = 4,
        fill_value: float = 0.0,
        append_mask_indicator: bool = True,
        seed: int | None = 42,
    ) -> None:
        probs = tuple(float(p) for p in dropout_probs)
        if not probs or any(p < 0.0 or p > 1.0 for p in probs):
            raise ValueError("dropout_probs must be non-empty with values in [0, 1].")
        if burst_prob < 0.0 or burst_prob > 1.0:
            raise ValueError("burst_prob must be in [0, 1].")
        if burst_length <= 0:
            raise ValueError("burst_length must be positive.")

        self.dropout_probs = probs
        self.burst_prob = float(burst_prob)
        self.burst_length = int(burst_length)
        self.fill_value = float(fill_value)
        self.append_mask_indicator = bool(append_mask_indicator)
        self.rng = np.random.default_rng(seed)

    def sample_mask(
        self,
        num_samples: int,
        num_steps: int,
        num_cameras: int,
        keep_at_least_one_per_sample: bool = False,
    ) -> np.ndarray:
        """Sample boolean availability masks of shape ``(num_samples, num_steps, num_cameras)``."""
        if num_samples <= 0 or num_steps <= 0 or num_cameras <= 0:
            raise ValueError("num_samples, num_steps, and num_cameras must be positive.")

        mask = np.ones((num_samples, num_steps, num_cameras), dtype=bool)
        for b in range(num_samples):
            p = float(self.rng.choice(self.dropout_probs))
            if p > 0.0:
                mask[b] = self.rng.random((num_steps, num_cameras)) >= p

            if self.burst_prob > 0.0 and self.rng.random() < self.burst_prob:
                cam_idx = int(self.rng.integers(0, num_cameras))
                start = int(self.rng.integers(0, num_steps))
                end = min(num_steps, start + self.burst_length)
                mask[b, start:end, cam_idx] = False

            if keep_at_least_one_per_sample and not np.any(mask[b]):
                step_idx = int(self.rng.integers(0, num_steps))
                cam_idx = int(self.rng.integers(0, num_cameras))
                mask[b, step_idx, cam_idx] = True

        return mask

    def apply(
        self,
        features: np.ndarray | pd.DataFrame,
        availability_mask: np.ndarray | None = None,
        training: bool = True,
    ) -> MaskedBatch:
        """Apply camera availability masking to a feature array or DataFrame.

        Supported input shapes:
        - ``(T, N_cam)``: treated as 1 sample with 1 feature per camera, squeezed back.
        - ``(B, T, N_cam)``: batch of camera sequences (1 feature per camera).
        - ``(B, T, N_cam, F)``: batch of multi-feature camera sequences.
        """
        is_dataframe = isinstance(features, pd.DataFrame)
        arr = features.to_numpy(dtype=float) if is_dataframe else np.asarray(features, dtype=float)
        orig_ndim = arr.ndim

        if orig_ndim == 2:
            working = arr[np.newaxis, :, :, np.newaxis]
        elif orig_ndim == 3:
            working = arr[:, :, :, np.newaxis]
        elif orig_ndim == 4:
            working = arr.copy()
        else:
            raise ValueError(
                f"Expected 2D, 3D, or 4D features array; got shape {arr.shape}."
            )

        batch_size, num_steps, num_cameras, num_feats = working.shape

        if availability_mask is not None:
            raw_mask = np.asarray(availability_mask, dtype=bool)
            if raw_mask.ndim == 2 and orig_ndim == 2:
                mask = raw_mask[np.newaxis, :, :]
            elif raw_mask.ndim == 3:
                mask = raw_mask
            else:
                raise ValueError(
                    f"availability_mask shape {raw_mask.shape} incompatible with "
                    f"features shape {arr.shape}."
                )
            if mask.shape != (batch_size, num_steps, num_cameras):
                raise ValueError(
                    f"Expected mask shape {(batch_size, num_steps, num_cameras)}, "
                    f"got {mask.shape}."
                )
        elif training:
            mask = self.sample_mask(batch_size, num_steps, num_cameras)
        else:
            mask = np.ones((batch_size, num_steps, num_cameras), dtype=bool)

        masked = np.where(mask[:, :, :, np.newaxis], working, self.fill_value)

        features_with_mask: np.ndarray | None = None
        if self.append_mask_indicator:
            indicator = mask.astype(float)[:, :, :, np.newaxis]
            combined = np.concatenate([masked, indicator], axis=-1)
            features_with_mask = combined[0] if orig_ndim == 2 else combined

        if orig_ndim == 2:
            out_masked = masked[0, :, :, 0]
            out_mask = mask[0]
        elif orig_ndim == 3:
            out_masked = masked[:, :, :, 0]
            out_mask = mask
        else:
            out_masked = masked
            out_mask = mask

        return MaskedBatch(
            masked_features=out_masked,
            availability_mask=out_mask,
            features_with_mask=features_with_mask,
            effective_dropout_rate=float(1.0 - np.mean(mask)),
        )
