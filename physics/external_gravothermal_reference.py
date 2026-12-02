"""Reader and resolution diagnostics for the independent gravothermal fluid reference.

The reference solver uses dimensionless NFW+Plummer Lagrangian shells.  This
module keeps the data in that normalized system and never silently converts it
to the B1938 physical units used by the local prototype.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class ReferenceProfile:
    shell_count: int
    tag: str
    sigma_hat: float
    mass_norm: float
    scale_norm: float
    radii: tuple[float, ...]
    density: tuple[float, ...]
    mass: tuple[float, ...]
    internal_energy: tuple[float, ...]
    luminosity: tuple[float, ...]
    manifest: dict


@dataclass(frozen=True)
class ReferenceSnapshot:
    time: float
    step: int
    radii: tuple[float, ...]
    density: tuple[float, ...]
    mass: tuple[float, ...]
    internal_energy: tuple[float, ...]
    luminosity: tuple[float, ...]


@dataclass(frozen=True)
class ReferenceCase:
    profile: ReferenceProfile
    snapshots: tuple[ReferenceSnapshot, ...]
    parameters: dict[str, str]


def _read_vector(path: Path, shell_count: int) -> tuple[float, ...]:
    values = tuple(float(token) for token in path.read_text(encoding="utf-8").split())
    if len(values) != shell_count:
        raise ValueError(f"{path} contains {len(values)} values, expected {shell_count}")
    if any(not math.isfinite(value) for value in values):
        raise ValueError(f"{path} contains non-finite values")
    return values


def _parse_basic(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        if "=" in raw:
            key, value = raw.split("=", 1)
            result[key.strip()] = value.strip()
    return result


def load_profile(root: str | Path, shell_count: int) -> ReferenceProfile:
    root = Path(root)
    tag = f"20260828_s{shell_count:03d}_plummer"
    directory = root / "initial_profiles" / tag
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if int(manifest["shell_count"]) != shell_count:
        raise ValueError("manifest shell count mismatch")
    return ReferenceProfile(
        shell_count=shell_count,
        tag=tag,
        sigma_hat=float(manifest["sigma_hat"]),
        mass_norm=float(manifest["mass_norm"]),
        scale_norm=float(manifest["scale_norm"]),
        radii=_read_vector(directory / f"RList-{tag}.txt", shell_count),
        density=_read_vector(directory / f"RhoList-{tag}.txt", shell_count),
        mass=_read_vector(directory / f"MList-{tag}.txt", shell_count),
        internal_energy=_read_vector(directory / f"uList-{tag}.txt", shell_count),
        luminosity=_read_vector(directory / f"LList-{tag}.txt", shell_count),
        manifest=manifest,
    )


def _parse_snapshot_block(lines: list[str], start: int, shell_count: int) -> ReferenceSnapshot:
    if start + 5 >= len(lines):
        raise ValueError("truncated snapshot block")
    time_tokens = lines[start].split()
    if len(time_tokens) != 2:
        raise ValueError(f"invalid time/step line: {lines[start]!r}")
    time = float(time_tokens[0])
    step = int(time_tokens[1])
    arrays = tuple(_read_line(lines[start + offset], shell_count) for offset in range(1, 6))
    if not math.isfinite(time) or time < 0.0:
        raise ValueError("snapshot time must be finite and non-negative")
    return ReferenceSnapshot(time, step, *arrays)


def _read_line(line: str, shell_count: int) -> tuple[float, ...]:
    values = tuple(float(token) for token in line.split())
    if len(values) != shell_count:
        raise ValueError(f"snapshot row has {len(values)} values, expected {shell_count}")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("snapshot row contains non-finite values")
    return values


def load_evolution(path: str | Path, shell_count: int) -> tuple[ReferenceSnapshot, ...]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    marker = next((index for index, line in enumerate(lines) if line.startswith("time, step")), None)
    if marker is None:
        raise ValueError("evolution header not found")
    body = lines[marker + 1 :]
    if len(body) % 6 != 0:
        raise ValueError("evolution body is not a multiple of six rows per snapshot")
    snapshots = tuple(_parse_snapshot_block(body, index, shell_count) for index in range(0, len(body), 6))
    if len(snapshots) < 2:
        raise ValueError("at least two snapshots are required")
    if any(right.time <= left.time for left, right in zip(snapshots, snapshots[1:])):
        raise ValueError("snapshot times must be strictly increasing")
    if any(right.step <= left.step for left, right in zip(snapshots, snapshots[1:])):
        raise ValueError("snapshot steps must be strictly increasing")
    return snapshots


def load_case(root: str | Path, shell_count: int) -> ReferenceCase:
    root = Path(root)
    profile = load_profile(root, shell_count)
    result = root / "matrix" / f"result_s{shell_count:03d}" / f"result_s{shell_count:03d}.txt"
    parameter_file = root / "matrix" / f"result_s{shell_count:03d}" / "parameters.txt"
    parameters = {}
    for raw in parameter_file.read_text(encoding="utf-8").splitlines():
        if "=" in raw:
            key, value = raw.split("=", 1)
            parameters[key.strip()] = value.strip()
    snapshots = load_evolution(result, shell_count)
    return ReferenceCase(profile, snapshots, parameters)


def _linear_interpolate(x: tuple[float, ...], y: tuple[float, ...], target: float) -> float:
    if target < x[0] or target > x[-1]:
        raise ValueError("interpolation target outside range")
    for left in range(len(x) - 1):
        if target <= x[left + 1]:
            fraction = (target - x[left]) / (x[left + 1] - x[left])
            return y[left] + fraction * (y[left + 1] - y[left])
    return y[-1]


def resample_by_mass(snapshot: ReferenceSnapshot, mass_fraction_grid: tuple[float, ...]) -> dict[str, tuple[float, ...]]:
    total_mass = snapshot.mass[-1]
    fractions = tuple(value / total_mass for value in snapshot.mass)
    fields = {"radii": snapshot.radii, "density": snapshot.density, "internal_energy": snapshot.internal_energy}
    return {
        name: tuple(_linear_interpolate(fractions, values, fraction) for fraction in mass_fraction_grid)
        for name, values in fields.items()
    }


def resample_by_absolute_mass(snapshot: ReferenceSnapshot, mass_grid: tuple[float, ...]) -> dict[str, tuple[float, ...]]:
    """Interpolate at fixed dimensionless enclosed mass, independent of Mtot.

    A grid using each run's own total-mass fraction compares different physical
    locations when outer boundaries differ. This helper rejects extrapolation.
    """
    if not mass_grid or any(b <= a for a, b in zip(mass_grid, mass_grid[1:])):
        raise ValueError('mass grid must be nonempty and strictly increasing')
    return {
        name: tuple(_linear_interpolate(snapshot.mass, getattr(snapshot, name), mass) for mass in mass_grid)
        for name in ('radii', 'density', 'internal_energy')
    }


def log_rms_ratio(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if len(left) != len(right) or any(value <= 0.0 for value in left + right):
        raise ValueError("log ratio requires equal positive arrays")
    return math.sqrt(sum(math.log(a / b) ** 2 for a, b in zip(left, right)) / len(left))


def max_relative_difference(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if len(left) != len(right):
        raise ValueError("arrays must have equal length")
    return max(abs(a / b - 1.0) for a, b in zip(left, right))


def interpolate_time_series(snapshots: tuple[ReferenceSnapshot, ...], times: tuple[float, ...], field: str) -> tuple[float, ...]:
    source_times = tuple(snapshot.time for snapshot in snapshots)
    values = tuple(getattr(snapshot, field)[0] for snapshot in snapshots)
    return tuple(_linear_interpolate(source_times, values, time) for time in times)


def sample_snapshot_at_time(snapshots: tuple[ReferenceSnapshot, ...], time: float) -> ReferenceSnapshot:
    """Linearly interpolate a full shell snapshot at a common reference time."""
    source_times = tuple(snapshot.time for snapshot in snapshots)
    if time < source_times[0] or time > source_times[-1]:
        raise ValueError("sample time outside evolution range")
    if time == source_times[-1]:
        return snapshots[-1]
    right = next(index for index, value in enumerate(source_times) if value >= time)
    if right == 0:
        return snapshots[0]
    left = right - 1
    fraction = (time - source_times[left]) / (source_times[right] - source_times[left])

    def blend(name: str) -> tuple[float, ...]:
        a = getattr(snapshots[left], name)
        b = getattr(snapshots[right], name)
        return tuple(x + fraction * (y - x) for x, y in zip(a, b))

    return ReferenceSnapshot(
        time=time,
        step=round(snapshots[left].step + fraction * (snapshots[right].step - snapshots[left].step)),
        radii=blend("radii"),
        density=blend("density"),
        mass=blend("mass"),
        internal_energy=blend("internal_energy"),
        luminosity=blend("luminosity"),
    )

