"""Data contract for replacing the optical q_loss table with a reference run.

The reference can come from a coupled-channel calculation, a direct
two-body scattering solver, or a validated emulator.  The table keeps an
uncertainty per velocity node and makes out-of-range behavior explicit.  A
strict table is the default so a halo evolution cannot silently extrapolate a
calibrated result beyond the reference domain.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from bisect import bisect_right
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class QLossReferencePoint:
    velocity_km_s: float
    q_loss_cm2_g: float
    sigma_q_loss_cm2_g: float

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.velocity_km_s)
            or self.velocity_km_s <= 0.0
            or not math.isfinite(self.q_loss_cm2_g)
            or self.q_loss_cm2_g < 0.0
            or not math.isfinite(self.sigma_q_loss_cm2_g)
            or self.sigma_q_loss_cm2_g < 0.0
        ):
            raise ValueError("q_loss reference values must be finite and non-negative")


@dataclass(frozen=True)
class CalibratedQLossTable:
    """Piecewise-linear calibrated q_loss(v) with uncertainty propagation."""

    points: tuple[QLossReferencePoint, ...]
    source: str
    below_policy: str = "error"
    above_policy: str = "error"

    def __post_init__(self) -> None:
        if len(self.points) < 2:
            raise ValueError("at least two q_loss reference points are required")
        if not self.source:
            raise ValueError("a calibrated q_loss source is required")
        if self.below_policy not in {"error", "zero"}:
            raise ValueError("below_policy must be 'error' or 'zero'")
        if self.above_policy not in {"error", "clamp"}:
            raise ValueError("above_policy must be 'error' or 'clamp'")
        velocities = tuple(point.velocity_km_s for point in self.points)
        if any(right <= left for left, right in zip(velocities, velocities[1:])):
            raise ValueError("q_loss reference velocities must be strictly increasing")

    @property
    def velocities_km_s(self) -> tuple[float, ...]:
        return tuple(point.velocity_km_s for point in self.points)

    @property
    def q_loss_cm2_g(self) -> tuple[float, ...]:
        return tuple(point.q_loss_cm2_g for point in self.points)

    @property
    def sigma_q_loss_cm2_g(self) -> tuple[float, ...]:
        return tuple(point.sigma_q_loss_cm2_g for point in self.points)

    def _interpolate(self, velocity_km_s: float, field: str) -> float:
        if not math.isfinite(velocity_km_s):
            raise ValueError("velocity must be finite")
        if velocity_km_s <= 0.0:
            return 0.0
        velocities = self.velocities_km_s
        values = getattr(self, field)
        if velocity_km_s < velocities[0]:
            if self.below_policy == "zero":
                return 0.0
            raise ValueError("velocity is below calibrated q_loss range")
        if velocity_km_s > velocities[-1]:
            if self.above_policy == "clamp":
                return values[-1]
            raise ValueError("velocity is above calibrated q_loss range")
        if velocity_km_s == velocities[-1]:
            return values[-1]
        index = bisect_right(velocities, velocity_km_s) - 1
        left_v = velocities[index]
        right_v = velocities[index + 1]
        fraction = (velocity_km_s - left_v) / (right_v - left_v)
        return values[index] + fraction * (values[index + 1] - values[index])

    def evaluate(self, velocity_km_s: float) -> float:
        return self._interpolate(velocity_km_s, "q_loss_cm2_g")

    def uncertainty(self, velocity_km_s: float) -> float:
        return self._interpolate(velocity_km_s, "sigma_q_loss_cm2_g")

    def callback(self) -> Callable[[float], float]:
        return self.evaluate

    def uncertainty_callback(self) -> Callable[[float], float]:
        return self.uncertainty

    def shifted_by_sigma(self, direction: int) -> "CalibratedQLossTable":
        """Return a node-wise uncertainty envelope for sensitivity propagation."""
        if direction not in {-1, 1}:
            raise ValueError("direction must be -1 or +1")
        shifted = tuple(
            QLossReferencePoint(
                point.velocity_km_s,
                max(0.0, point.q_loss_cm2_g + direction * point.sigma_q_loss_cm2_g),
                point.sigma_q_loss_cm2_g,
            )
            for point in self.points
        )
        label = "minus_1sigma" if direction < 0 else "plus_1sigma"
        return CalibratedQLossTable(
            shifted,
            source=f"{self.source}; {label} envelope",
            below_policy=self.below_policy,
            above_policy=self.above_policy,
        )

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "below_policy": self.below_policy,
            "above_policy": self.above_policy,
            "points": [asdict(point) for point in self.points],
        }

    @classmethod
    def from_json(cls, path: str | Path) -> "CalibratedQLossTable":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        points = tuple(QLossReferencePoint(**row) for row in payload["points"])
        return cls(
            points,
            source=payload["source"],
            below_policy=payload.get("below_policy", "error"),
            above_policy=payload.get("above_policy", "error"),
        )

    def write_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def compare_reference_to_model(reference: CalibratedQLossTable, model) -> dict:
    """Compare model values at every calibrated node using reference errors."""
    rows = []
    for point in reference.points:
        model_value = model.evaluate(point.velocity_km_s)
        residual = model_value - point.q_loss_cm2_g
        normalized = residual / point.sigma_q_loss_cm2_g if point.sigma_q_loss_cm2_g > 0.0 else 0.0
        rows.append(
            {
                "velocity_km_s": point.velocity_km_s,
                "reference_q_loss_cm2_g": point.q_loss_cm2_g,
                "model_q_loss_cm2_g": model_value,
                "sigma_q_loss_cm2_g": point.sigma_q_loss_cm2_g,
                "residual_cm2_g": residual,
                "normalized_residual": normalized,
            }
        )
    residuals = [row["residual_cm2_g"] for row in rows]
    normalized = [row["normalized_residual"] for row in rows]
    return {
        "n_points": len(rows),
        "rows": rows,
        "mae_cm2_g": sum(abs(value) for value in residuals) / len(residuals),
        "max_abs_cm2_g": max(abs(value) for value in residuals),
        "rms_normalized_residual": math.sqrt(sum(value * value for value in normalized) / len(normalized)),
    }
