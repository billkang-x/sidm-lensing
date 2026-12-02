"""Compressed strong-lensing aperture-mass likelihood interface.

This module keeps the B1938 observable layer explicit. It uses the two
reported aperture masses and their correlation to evaluate a Gaussian
likelihood for any profile exposing ``projected_mass_msun(R_pc)``. It is a
compressed likelihood only; visibility-level source and macro-lens nuisance
parameters belong to phase three.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol


class ProjectedMassProfile(Protocol):
    def projected_mass_msun(self, R_pc: float) -> float: ...


@dataclass(frozen=True)
class ApertureMassObservation:
    R1_pc: float
    M1_msun: float
    sigma1_msun: float
    R2_pc: float
    M2_msun: float
    sigma2_msun: float
    correlation: float

    def __post_init__(self) -> None:
        if not (0 < self.R1_pc < self.R2_pc):
            raise ValueError("aperture radii must be positive and ordered")
        if self.M1_msun <= 0 or self.M2_msun <= 0 or self.sigma1_msun <= 0 or self.sigma2_msun <= 0:
            raise ValueError("masses and uncertainties must be positive")
        if not (-1.0 < self.correlation < 1.0):
            raise ValueError("correlation must lie strictly between -1 and 1")

    @property
    def data(self) -> tuple[float, float]:
        return self.M1_msun, self.M2_msun

    @property
    def covariance(self) -> tuple[tuple[float, float], tuple[float, float]]:
        cross = self.correlation * self.sigma1_msun * self.sigma2_msun
        return ((self.sigma1_msun**2, cross), (cross, self.sigma2_msun**2))

    @property
    def inverse_covariance(self) -> tuple[tuple[float, float], tuple[float, float]]:
        a, b = self.covariance[0]
        _, d = self.covariance[1]
        determinant = a * d - b * b
        return ((d / determinant, -b / determinant), (-b / determinant, a / determinant))


def quadratic_form(vector: tuple[float, float], matrix: tuple[tuple[float, float], tuple[float, float]]) -> float:
    return vector[0] * (matrix[0][0] * vector[0] + matrix[0][1] * vector[1]) + vector[1] * (
        matrix[1][0] * vector[0] + matrix[1][1] * vector[1]
    )


def profile_prediction(profile: ProjectedMassProfile, observation: ApertureMassObservation) -> tuple[float, float]:
    return (
        profile.projected_mass_msun(observation.R1_pc),
        profile.projected_mass_msun(observation.R2_pc),
    )


def chi2(profile: ProjectedMassProfile, observation: ApertureMassObservation) -> float:
    prediction = profile_prediction(profile, observation)
    residual = (prediction[0] - observation.M1_msun, prediction[1] - observation.M2_msun)
    return quadratic_form(residual, observation.inverse_covariance)


def log_likelihood(profile: ProjectedMassProfile, observation: ApertureMassObservation) -> float:
    covariance = observation.covariance
    determinant = covariance[0][0] * covariance[1][1] - covariance[0][1] ** 2
    normalization = math.log(2.0 * math.pi) + 0.5 * math.log(determinant)
    return -0.5 * (chi2(profile, observation) + 2.0 * normalization)


def best_rho_s_for_rs(
    rs_pc: float,
    observation: ApertureMassObservation,
    projected_mass_per_rho_s: tuple[float, float],
) -> float:
    """Weighted least-squares normalization for a fixed scale radius."""
    inv = observation.inverse_covariance
    a0, a1 = projected_mass_per_rho_s
    y0, y1 = observation.data
    numerator = a0 * (inv[0][0] * y0 + inv[0][1] * y1) + a1 * (inv[1][0] * y0 + inv[1][1] * y1)
    denominator = a0 * (inv[0][0] * a0 + inv[0][1] * a1) + a1 * (inv[1][0] * a0 + inv[1][1] * a1)
    return numerator / denominator

