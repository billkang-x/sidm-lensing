"""Residual interface for the external gravothermal calibration target.

The reference matrix is dimensionless and has not converged in its outer
profile.  This module therefore keeps profile and central-history residuals
separate, reports the inner and outer mass-fraction regions independently,
and defaults the provisional objective to the inner region plus the central
history.  A caller must opt in to an outer-profile weight explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Mapping, Sequence


class CalibrationInputError(ValueError):
    """Raised when a local output cannot be compared to the target."""


@dataclass(frozen=True)
class ExternalCalibrationTarget:
    source_shell_count: int
    source_time: float
    status: str
    mass_fraction_grid: tuple[float, ...]
    radii: tuple[float, ...]
    density: tuple[float, ...]
    internal_energy: tuple[float, ...]
    central_history_times: tuple[float, ...]
    central_density: tuple[float, ...]
    central_internal_energy: tuple[float, ...]
    mass_grid: tuple[float, ...]
    fraction_normalization_total_mass: float


def _finite_tuple(values: Sequence[float], name: str) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if not result or any(not math.isfinite(value) for value in result):
        raise CalibrationInputError(f"{name} must be a non-empty finite sequence")
    return result


def _positive_tuple(values: Sequence[float], name: str) -> tuple[float, ...]:
    result = _finite_tuple(values, name)
    if any(value <= 0.0 for value in result):
        raise CalibrationInputError(f"{name} must be strictly positive")
    return result


def _validate_strictly_increasing(values: tuple[float, ...], name: str) -> None:
    if any(right <= left for left, right in zip(values, values[1:])):
        raise CalibrationInputError(f"{name} must be strictly increasing")


def load_calibration_target(path: str | Path) -> ExternalCalibrationTarget:
    """Load and validate ``calibration_targets`` from the audit JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    target = payload.get("calibration_targets")
    if not isinstance(target, Mapping):
        raise CalibrationInputError("audit JSON has no calibration_targets object")
    source_shell_count = int(target["source_shell_count"])
    source_time = float(target["source_time"])
    status = str(target["status"])
    if source_shell_count <= 0 or not math.isfinite(source_time) or source_time <= 0.0:
        raise CalibrationInputError("invalid target source metadata")
    grid = _finite_tuple(target["mass_fraction_grid"], "mass_fraction_grid")
    radii = _positive_tuple(target["radii"], "radii")
    density = _positive_tuple(target["density"], "density")
    internal_energy = _positive_tuple(target["internal_energy"], "internal_energy")
    times = _finite_tuple(target["central_history_times"], "central_history_times")
    central_density = _positive_tuple(target["central_density"], "central_density")
    central_internal_energy = _positive_tuple(target["central_internal_energy"], "central_internal_energy")
    mass_grid = _positive_tuple(target['mass_grid'], 'mass_grid')
    normalization = float(target['fraction_normalization_total_mass'])
    if not math.isfinite(normalization) or normalization <= 0 or len(mass_grid) != len(grid):
        raise CalibrationInputError('invalid common mass coordinate metadata')
    _validate_strictly_increasing(mass_grid, 'mass_grid')
    if any(abs(mass / normalization - fraction) > 1e-12 for mass, fraction in zip(mass_grid, grid)):
        raise CalibrationInputError('mass coordinate and reference normalization disagree')
    if len({len(grid), len(radii), len(density), len(internal_energy)}) != 1:
        raise CalibrationInputError("profile target arrays have different lengths")
    if len({len(times), len(central_density), len(central_internal_energy)}) != 1:
        raise CalibrationInputError("history target arrays have different lengths")
    if any(value < 0.0 or value > 1.0 for value in grid):
        raise CalibrationInputError("mass_fraction_grid must lie in [0, 1]")
    _validate_strictly_increasing(grid, "mass_fraction_grid")
    _validate_strictly_increasing(times, "central_history_times")
    return ExternalCalibrationTarget(
        source_shell_count=source_shell_count,
        source_time=source_time,
        status=status,
        mass_fraction_grid=grid,
        radii=radii,
        density=density,
        internal_energy=internal_energy,
        central_history_times=times,
        central_density=central_density,
        central_internal_energy=central_internal_energy,
        mass_grid=mass_grid,
        fraction_normalization_total_mass=normalization,
    )


def sample_profile_for_target(target, snapshot):
    """Enforce common time and fixed enclosed mass before residual evaluation."""
    from external_gravothermal_reference import resample_by_absolute_mass
    if abs(snapshot.time - target.source_time) > 1e-10 * max(1.0, target.source_time):
        raise CalibrationInputError('snapshot must first be sampled at the common target time')
    return resample_by_absolute_mass(snapshot, target.mass_grid)


def _require_same_length(left: Sequence[float], right: Sequence[float], name: str) -> None:
    if len(left) != len(right):
        raise CalibrationInputError(f"{name} arrays have different lengths")


def _log_rms_ratio(left: Sequence[float], right: Sequence[float], name: str) -> float:
    _require_same_length(left, right, name)
    left_values = _positive_tuple(left, f"{name}.left")
    right_values = _positive_tuple(right, f"{name}.right")
    return math.sqrt(sum(math.log(a / b) ** 2 for a, b in zip(left_values, right_values)) / len(left_values))


def _max_relative_difference(left: Sequence[float], right: Sequence[float], name: str) -> float:
    _require_same_length(left, right, name)
    left_values = _positive_tuple(left, f"{name}.left")
    right_values = _positive_tuple(right, f"{name}.right")
    return max(abs(a / b - 1.0) for a, b in zip(left_values, right_values))


def _linear_interpolate(x: tuple[float, ...], y: tuple[float, ...], target: float) -> float:
    if target < x[0] or target > x[-1]:
        raise CalibrationInputError("history interpolation target lies outside local time range")
    if target == x[-1]:
        return y[-1]
    for index in range(len(x) - 1):
        if target <= x[index + 1]:
            fraction = (target - x[index]) / (x[index + 1] - x[index])
            return y[index] + fraction * (y[index + 1] - y[index])
    return y[-1]


def _interpolate_history(
    local_times: Sequence[float], local_values: Sequence[float], target_times: tuple[float, ...], name: str
) -> tuple[float, ...]:
    times = _finite_tuple(local_times, f"{name}.times")
    values = _positive_tuple(local_values, f"{name}.values")
    _require_same_length(times, values, name)
    _validate_strictly_increasing(times, f"{name}.times")
    return tuple(_linear_interpolate(times, values, target) for target in target_times)


def compare_profile(
    target: ExternalCalibrationTarget,
    local_profile: Mapping[str, Sequence[float]],
    *,
    inner_mass_fraction_max: float = 0.05,
) -> dict[str, object]:
    """Compare a local profile already sampled on the target mass grid."""
    if not math.isfinite(inner_mass_fraction_max) or not 0.0 < inner_mass_fraction_max < 1.0:
        raise CalibrationInputError("inner_mass_fraction_max must lie in (0, 1)")
    expected = len(target.mass_fraction_grid)
    for field in ("radii", "density", "internal_energy"):
        if field not in local_profile:
            raise CalibrationInputError(f"local profile is missing {field}")
        if len(local_profile[field]) != expected:
            raise CalibrationInputError(f"local profile field {field} has the wrong grid length")
    inner = tuple(index for index, fraction in enumerate(target.mass_fraction_grid) if fraction <= inner_mass_fraction_max)
    outer = tuple(index for index, fraction in enumerate(target.mass_fraction_grid) if fraction > inner_mass_fraction_max)
    if not inner or not outer:
        raise CalibrationInputError("target mass grid must contain both inner and outer points")
    result: dict[str, object] = {
        "inner_mass_fraction_max": inner_mass_fraction_max,
        "inner_point_count": len(inner),
        "outer_point_count": len(outer),
        "fields": {},
    }
    fields: dict[str, object] = {}
    for field in ("radii", "density", "internal_energy"):
        local_values = _positive_tuple(local_profile[field], f"local_profile.{field}")
        target_values = getattr(target, field)
        fields[field] = {
            "inner_log_rms_ratio": _log_rms_ratio(
                tuple(local_values[index] for index in inner),
                tuple(target_values[index] for index in inner),
                f"profile.{field}.inner",
            ),
            "inner_max_relative_difference": _max_relative_difference(
                tuple(local_values[index] for index in inner),
                tuple(target_values[index] for index in inner),
                f"profile.{field}.inner",
            ),
            "outer_log_rms_ratio": _log_rms_ratio(
                tuple(local_values[index] for index in outer),
                tuple(target_values[index] for index in outer),
                f"profile.{field}.outer",
            ),
            "outer_max_relative_difference": _max_relative_difference(
                tuple(local_values[index] for index in outer),
                tuple(target_values[index] for index in outer),
                f"profile.{field}.outer",
            ),
        }
    result["fields"] = fields
    return result


def compare_central_history(
    target: ExternalCalibrationTarget,
    local_times: Sequence[float],
    local_density: Sequence[float],
    local_internal_energy: Sequence[float],
) -> dict[str, float]:
    """Interpolate local central histories to the target time grid."""
    density = _interpolate_history(local_times, local_density, target.central_history_times, "central_density")
    internal_energy = _interpolate_history(
        local_times, local_internal_energy, target.central_history_times, "central_internal_energy"
    )
    return {
        "density_log_rms_ratio": _log_rms_ratio(density, target.central_density, "central_density"),
        "density_max_relative_difference": _max_relative_difference(density, target.central_density, "central_density"),
        "internal_energy_log_rms_ratio": _log_rms_ratio(
            internal_energy, target.central_internal_energy, "central_internal_energy"
        ),
        "internal_energy_max_relative_difference": _max_relative_difference(
            internal_energy, target.central_internal_energy, "central_internal_energy"
        ),
    }


def calibration_objective(
    profile_residual: Mapping[str, object],
    history_residual: Mapping[str, float],
    *,
    outer_weight: float = 0.0,
    history_weight: float = 1.0,
) -> dict[str, float]:
    """Return a transparent objective, keeping unresolved outer systematics explicit."""
    if not math.isfinite(outer_weight) or outer_weight < 0.0:
        raise CalibrationInputError("outer_weight must be finite and non-negative")
    if not math.isfinite(history_weight) or history_weight < 0.0:
        raise CalibrationInputError("history_weight must be finite and non-negative")
    fields = profile_residual["fields"]
    inner_terms = []
    outer_terms = []
    for field in ("radii", "density", "internal_energy"):
        metrics = fields[field]
        inner_terms.append(float(metrics["inner_log_rms_ratio"]))
        outer_terms.append(float(metrics["outer_log_rms_ratio"]))
    history_terms = [
        float(history_residual["density_log_rms_ratio"]),
        float(history_residual["internal_energy_log_rms_ratio"]),
    ]
    inner_score = math.sqrt(sum(value * value for value in inner_terms) / len(inner_terms))
    outer_score = math.sqrt(sum(value * value for value in outer_terms) / len(outer_terms))
    history_score = math.sqrt(sum(value * value for value in history_terms) / len(history_terms))
    denominator = 1.0 + outer_weight + history_weight
    objective = (inner_score + outer_weight * outer_score + history_weight * history_score) / denominator
    return {
        "inner_profile_score": inner_score,
        "outer_profile_score": outer_score,
        "central_history_score": history_score,
        "outer_weight": outer_weight,
        "history_weight": history_weight,
        "objective": objective,
    }
