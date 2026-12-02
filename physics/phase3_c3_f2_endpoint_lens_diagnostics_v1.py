"""Physical lens diagnostics for the accepted C3 F2 endpoints.

The finite C3 forward model already contains an exact projected enclosed-mass
lookup.  This module evaluates that same lookup at fixed physical radii and
reports M2D, reduced deflection, projected slope, and axisymmetric halo-only
critical-structure diagnostics for the last completed endpoint of each eta
branch.  It does not refit the data or create a mass posterior.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import contourpy

from phase3_c3_finite_forward_core_v1 import FiniteLens
from phase3_gm068_elastic_shape_visibility import component_fields

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "observation_products/phase3_c3_f2_boundary_resolution_v1"
OUT = ROOT / "observation_products/phase3_c3_f2_endpoint_lens_diagnostics_v1"
GEOMETRY = ROOT / "observation_products/phase3_gm068_causal_direct_uv_v3"
PHYSICAL = ROOT / "phase3_elastic_gm068_aperture_scale_v2.json"
PILOT = ROOT / "phase3_gm068_source_pilot_design.json"
GEOM_DESIGN = ROOT / "phase3_gm068_causal_direct_uv_v3_design.json"
SELECTED = ROOT / "observation_products/phase3_gm068_elastic_shape_visibility_v1/selected_data.npz"
PROFILE = GEOMETRY / "physical_profiles.npz"
TABLES = GEOMETRY / "profile_tables.npz"

RADII_PC = np.array([0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0,
                     20.0, 90.0, 150.0], dtype=float)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def endpoint_records() -> dict[int, dict]:
    """Return the latest completed refit record for eta 0 and eta 1."""
    cycles_path = RUN / "cycles.json"
    if not cycles_path.exists():
        raise FileNotFoundError(cycles_path)
    history = read(cycles_path)
    # A refit can pass its audit before the coordinator publishes its gradient.
    # Resolve that endpoint through the registered release and the gradient design.
    final_path = RUN / "comparison.json"
    if final_path.exists():
        history = read(final_path)["history"]
    else:
        for cycle in range(1, read(RUN / "registration.json")["maximum_cycles_per_eta"] + 1):
            for eta in (0, 1):
                release = RUN / f"r{cycle}e{eta}_release.json"
                if not release.exists():
                    continue
                digest = read(release)["design_sha256"]
                gradient = (RUN.parent / "phase3_c3_refitted_physical_gradient_v1"
                            / digest[:16] / f"eta{eta}" / "design.json")
                if not gradient.exists():
                    continue
                refit = Path(read(gradient)["source_refit_design"])
                if sha(refit) != digest:
                    raise ValueError("Refit differs from the registered release")
                history.append(dict(eta=eta, cycle=cycle, refit=str(refit)))
    history.sort(key=lambda row: row["cycle"])
    records: dict[int, dict] = {}
    for row in history:
        eta = int(row["eta"])
        refit = Path(row["refit"])
        result = refit.with_name("refit.json")
        if not result.exists():
            continue
        audit = read(result)
        if not audit.get("all_checks_passed", False):
            continue
        if (int(audit["eta"]) != eta or audit["design_sha256"] != sha(refit)
                or audit["coordinates"] != read(refit)["finite_coordinates"]):
            raise ValueError("Refit audit differs from registered lens coordinates")
        records[eta] = {
            "eta": eta,
            "cycle": int(row["cycle"]),
            "refit_design": str(refit),
            "refit_sha256": sha(refit),
            "refit_record": str(result),
            "coordinates": audit["coordinates"],
            "held_out_Q": audit["data_Q_by_fold"][1],
        }
    if set(records) != {0, 1}:
        raise RuntimeError("Both completed eta endpoints are required")
    if records[0]["cycle"] != records[1]["cycle"] and not (RUN / "comparison.json").exists():
        raise RuntimeError("Await matched endpoint cycles")
    return records


def load_lens(coordinates: np.ndarray) -> tuple[FiniteLens, float]:
    physical = read(PHYSICAL)
    pilot = read(PILOT)
    geom = read(GEOM_DESIGN)
    with np.load(SELECTED) as z:
        # The selected data file is part of the registered geometry contract.
        if "source_centre" not in z:
            raise ValueError("Registered selected-data geometry is incomplete")
    with np.load(PROFILE) as z:
        edges = z["p3_fine_ref_r"] * geom["physical_units"]["scale_radius_pc"]
        dm = z["dm"] * geom["physical_units"]["mass_unit_msun"]
    with np.load(TABLES) as z:
        entry = tuple(z["p3_fine_ref_r_" + key] for key in ("radius", "mass"))
    lens = FiniteLens(
        pilot,
        float(physical["pc_per_arcsec"]),
        float(physical["sigma_critical_msun_arcsec2"]),
        entry,
        edges,
        dm,
        coordinates,
    )
    return lens, float(physical["pc_per_arcsec"])


def roots_on_grid(x: np.ndarray, y: np.ndarray) -> list[float]:
    roots = []
    for i in range(len(x) - 1):
        if not np.isfinite(y[i:i + 2]).all():
            continue
        if y[i] == 0:
            roots.append(float(x[i]))
        if y[i] * y[i + 1] < 0:
            # Linear interpolation in log radius is stable for narrow roots.
            lx = np.log(x[i:i + 2])
            t = -y[i] / (y[i + 1] - y[i])
            roots.append(float(np.exp(lx[0] + t * (lx[1] - lx[0]))))
    if y[-1] == 0:
        roots.append(float(x[-1]))
    return sorted({round(v, 12) for v in roots})


def effective_mass(lens, radius):
    return np.exp(.01 * lens.c[6]) * lens.mass(np.asarray(radius) * np.exp(-.01 * lens.c[7]))


def annular_slope(lens, radius, width):
    """Log slope of local surface density from two equal-log-width annuli."""
    edges = radius * np.exp(np.array([-width, 0., width]))
    sigma = np.diff(effective_mass(lens, edges)) / (np.pi * np.diff(edges**2))
    if np.any(sigma <= 0):
        raise ValueError("Undefined log slope at nonpositive annular density")
    return float(np.log(sigma[1] / sigma[0]) / width)


def jacobian_contours(lens, half_width, n):
    """Sample the complete lens map in the halo neighbourhood, in sky arcsec."""
    axis = np.linspace(-half_width, half_width, n)
    dx = axis[1] - axis[0]
    xx, yy = np.meshgrid(axis, axis)
    sky = np.column_stack((xx.ravel(), yy.ravel()))
    # Even grids avoid the legacy point-mass subtraction at the exact origin.
    beta = np.concatenate([lens.beta(sky[i:i+2048]) for i in range(0, len(sky), 2048)])
    by, bx = np.gradient(beta.reshape(n, n, 2), dx, axis=(0, 1), edge_order=2)
    det = bx[:, :, 0]*by[:, :, 1] - bx[:, :, 1]*by[:, :, 0]
    if not np.isfinite(det).all():
        raise ValueError("Non-finite full lens Jacobian")
    contours = contourpy.contour_generator(x=axis, y=axis, z=det).lines(0.)
    curves = []
    for curve in contours:
        radius = np.hypot(curve[:, 0], curve[:, 1])
        closed = bool(np.linalg.norm(curve[0] - curve[-1]) < 1e-6*dx)
        arc = dict(closed=closed, min_radius_mas=1000*float(radius.min()),
                   max_radius_mas=1000*float(radius.max()))
        if closed:
            x, y = (1000 * curve).T
            arc["enclosed_area_mas2"] = float(abs(np.dot(x[:-1], y[1:]) - np.dot(y[:-1], x[1:])) / 2)
        curves.append(arc)
    return dict(half_width_mas=half_width*1000, grid=n, spacing_mas=dx*1000,
                det_min=float(det.min()), det_max=float(det.max()), curves=curves)


def profile(lens: FiniteLens, pc_per_arcsec: float) -> dict:
    radii_pc = np.geomspace(0.001, 300.0, 6000)
    theta = radii_pc / pc_per_arcsec
    mass = effective_mass(lens, radii_pc)
    if np.any(~np.isfinite(mass)) or np.any(mass <= 0):
        raise ValueError("Finite positive M2D profile required")
    dlnm = np.gradient(np.log(mass), np.log(radii_pc), edge_order=2)
    kbar = mass / (np.pi * lens.sigma * theta ** 2)
    kappa = 0.5 * kbar * dlnm
    gamma = dlnm - 2.0
    tangential = roots_on_grid(radii_pc, kbar - 1.0)
    radial = roots_on_grid(radii_pc, 2.0 * kappa - kbar - 1.0)
    values = []
    selected = np.asarray(RADII_PC)
    selected_mass = effective_mass(lens, selected)
    selected_alpha = selected_mass / (np.pi * lens.sigma * (selected / pc_per_arcsec))
    sky = np.column_stack((selected / lens.pc, np.zeros_like(selected)))
    base, main = component_fields(sky, lens.pilot, lens.sigma)
    dx, dy = (sky - lens.pilot["main_centre_UV_arcsec"]).T
    macro = base + np.expm1(.01*lens.c[8])*main + .001*(
        lens.c[11]*np.column_stack((dx, -dy)) + lens.c[12]*np.column_stack((dy, dx)))
    if not np.allclose((sky - macro - lens.beta(sky))[:, 0], selected_alpha, rtol=1e-8, atol=1e-14):
        raise ValueError("Aperture deflection differs from the actual ray tracer")
    for r, m, a in zip(selected, selected_mass, selected_alpha):
        j = int(np.argmin(abs(radii_pc - r)))
        values.append({
            "radius_pc": float(r),
            "radius_mas": float(1000.0 * r / pc_per_arcsec),
            "M2D_msun": float(m),
            "reduced_deflection_mas": float(1000.0 * a),
            "gamma_2D": float(gamma[j]),
            "local_surface_density_log_slope": annular_slope(lens, r, .05),
            "local_surface_density_log_slope_width_010": annular_slope(lens, r, .10),
            "kappa_bar": float(kbar[j]),
            "kappa_local": float(kappa[j]),
        })
    jmax = int(np.nanargmax(kbar))
    return {
        "values": values,
        "macro_plus_halo_local": [jacobian_contours(lens, half, n)
                                 for half in (.025, .003125, .00075) for n in (128, 256)],
        "halo_only_axisymmetric": {
            "tangential_critical_radii_pc": tangential,
            "radial_critical_radii_pc": radial,
            "maximum_kappa_bar": float(kbar[jmax]),
            "radius_of_maximum_kappa_bar_pc": float(radii_pc[jmax]),
            "maximum_kappa_local": float(np.nanmax(kappa)),
            "critical_structure_exists": bool(tangential or radial),
        },
    }


def plot_final_summary(result, path):
    from matplotlib.figure import Figure
    from phase3_c3_fixed_fit_diagnostic_core_v1 import UV_EDGES

    comparison = result["comparison"]
    rows = list(comparison["by_radius"].values())
    radius = [r["radius_pc"] for r in rows]
    fig = Figure(figsize=(9.4, 6.4), layout="constrained")
    mass, slope, curve, baseline = fig.subplots(2, 2).ravel()
    color, control = "#225d82", "#b65c32"
    for ax in (mass, slope, baseline):
        ax.axhline(0, color="#777777", lw=.8)
    mass.semilogx(radius, [100*r["fractional_M2D_change"] for r in rows], "o-", color=color)
    mass.set(ylabel="Aperture mass change (%)", xlabel="Radius (pc)")
    for width, key, marker, c in (
        ("0.05", "delta_local_surface_density_log_slope", "o-", color),
        ("0.10", "delta_local_surface_density_log_slope_width_010", "x--", control),
    ):
        slope.semilogx(radius, [r[key] for r in rows], marker, color=c, label=width)
    slope.set(ylabel="Change in local log slope", xlabel="Radius (pc)")
    slope.legend(title="Annular log width", frameon=False, fontsize=9)

    sequence = [result["endpoints"][e]["macro_plus_halo_local"][-1] for e in ("0", "1")]
    sequence.append(comparison["shell_only_at_eta0_nuisance"])
    rings = [[r for r in g["curves"] if r["closed"]] for g in sequence]
    if all(len(rs) == 1 for rs in rings):
        for i, label, c, offset in ((1, "Fitted endpoints", color, -.18),
                                    (2, "Shell swap at fixed nuisance", control, .18)):
            shifts = [1000*(rings[i][0][k] - rings[0][0][k]) for k in ("min_radius_mas", "max_radius_mas")]
            curve.bar(np.arange(2) + offset, shifts, width=.34, label=label, color=c)
        curve.set_xticks([0, 1], ["Minimum radius", "Maximum radius"])
        curve.set_ylabel("Critical-curve shift (μas)")
        curve.legend(frameon=False, fontsize=8)
    else:
        curve.set_axis_off()
        curve.text(.5, .5, "See critical curves by window in the table", ha="center", transform=curve.transAxes)
    bins = comparison["held_out_delta_Q_by_bin"]["uv"]
    edges = UV_EDGES/1e6
    labels = [f"{a:g}–{b:g}" if np.isfinite(b) else f"≥{a:g}" for a, b in zip(edges, edges[1:])]
    baseline.bar(np.arange(len(bins)), bins, color=[color if v < 0 else control for v in bins])
    baseline.set_xticks(np.arange(len(bins)), labels, rotation=32, ha="right")
    baseline.set(xlabel="Projected baseline (million wavelengths)", ylabel="Held-out ΔQ")
    for ax, title in zip((mass, slope, curve, baseline),
            ("Projected mass", "Projected density slope", "Central closed critical curve", "Visibility bins")):
        ax.set_title(title, loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("F2 endpoints  ·  η = +1 relative to η = 0", fontsize=14)
    fig.savefig(path, dpi=180)


def run() -> dict:
    records = endpoint_records()
    output = {}
    for eta in (0, 1):
        coordinates = np.asarray(records[eta]["coordinates"], dtype=float)
        if coordinates.shape != (13,):
            raise ValueError("Endpoint coordinates must have the registered 13-component layout")
        lens, pc_per_arcsec = load_lens(coordinates)
        output[str(eta)] = {
            **records[eta],
            "pc_per_arcsec": pc_per_arcsec,
            "sigma_critical_msun_arcsec2": lens.sigma,
            **profile(lens, pc_per_arcsec),
        }
    if any(output["0"][key] != output["1"][key]
           for key in ("pc_per_arcsec", "sigma_critical_msun_arcsec2")):
        raise ValueError("Cannot compare endpoints with different distance or critical density")
    by_radius = {}
    for i, r in enumerate(RADII_PC):
        a = output["0"]["values"][i]
        b = output["1"]["values"][i]
        by_radius[str(float(r))] = {
            "radius_pc": float(r),
            "delta_M2D_msun_eta1_minus_eta0": b["M2D_msun"] - a["M2D_msun"],
            "fractional_M2D_change": b["M2D_msun"] / a["M2D_msun"] - 1.0,
            "delta_gamma_2D": b["gamma_2D"] - a["gamma_2D"],
            "delta_local_surface_density_log_slope": b["local_surface_density_log_slope"] - a["local_surface_density_log_slope"],
            "delta_local_surface_density_log_slope_width_010": b["local_surface_density_log_slope_width_010"] - a["local_surface_density_log_slope_width_010"],
            "delta_kappa_bar": b["kappa_bar"] - a["kappa_bar"],
            "delta_deflection_mas": b["reduced_deflection_mas"] - a["reduced_deflection_mas"],
        }
    comparison = {
        "held_out_delta_Q_eta1_minus_eta0": records[1]["held_out_Q"] - records[0]["held_out_Q"],
        "score_source": "audited refits",
        "coherent_positive_mass_shift": bool(all(
            by_radius[str(float(r))]["fractional_M2D_change"] > 0 for r in RADII_PC
        )),
        "coherent_negative_mass_shift": bool(all(
            by_radius[str(float(r))]["fractional_M2D_change"] < 0 for r in RADII_PC
        )),
        "critical_structure_changed": (
            output["0"]["halo_only_axisymmetric"]["tangential_critical_radii_pc"]
            != output["1"]["halo_only_axisymmetric"]["tangential_critical_radii_pc"]
            or output["0"]["halo_only_axisymmetric"]["radial_critical_radii_pc"]
            != output["1"]["halo_only_axisymmetric"]["radial_critical_radii_pc"]
        ),
        "critical_topology_same": all(
            len(output["0"]["halo_only_axisymmetric"][key]) == len(output["1"]["halo_only_axisymmetric"][key])
            for key in ("tangential_critical_radii_pc", "radial_critical_radii_pc")),
        "by_radius": by_radius,
    }
    # Isolate the finite shell perturbation at exactly the eta=0 nuisance state.
    controlled = np.array(records[0]["coordinates"])
    controlled[:6] = records[1]["coordinates"][:6]
    hybrid, _ = load_lens(controlled)
    comparison["shell_only_at_eta0_nuisance"] = jacobian_contours(hybrid, .00075, 256)
    comparison["shell_only_at_eta0_nuisance"]["fractional_M2D_change"] = (
        effective_mass(hybrid, RADII_PC) / np.array([r["M2D_msun"] for r in output["0"]["values"]]) - 1
    ).tolist()
    comparison_path = RUN / "comparison.json"
    if comparison_path.exists():
        comparison_data = read(comparison_path)
        for eta in (0, 1):
            final_record = comparison_data["end_records"][str(eta)]
            if (final_record["coordinates"] != records[eta]["coordinates"]
                    or final_record["design_sha256"] != records[eta]["refit_sha256"]):
                raise ValueError("Final score and geometric endpoint differ")
        if abs(comparison["held_out_delta_Q_eta1_minus_eta0"] - comparison_data["held_out_delta_Q"]) > 2e-5:
            raise ValueError("Independent held-out bin totals differ from the audited fits")
        comparison["held_out_delta_Q_eta1_minus_eta0"] = float(comparison_data["held_out_delta_Q"])
        comparison["score_source"] = "independently binned held-out rows"
        comparison["held_out_delta_Q_by_bin"] = comparison_data["held_out_delta_Q_by_bin"]
        comparison["terminal_status"] = comparison_data["terminal_status"]
        comparison["registered_decision"] = comparison_data["decision"]
        comparison["comparison_sha256"] = sha(comparison_path)
    result = {
        "name": "phase3_c3_f2_endpoint_lens_diagnostics_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "strategic_step": 3,
        "inputs": {
            "cycles": sha(RUN / "cycles.json"),
            "finite_forward_core": sha(ROOT / "phase3_c3_finite_forward_core_v1.py"),
            "finite_structure_core": sha(ROOT / "phase3_c3_finite_structure_core_v1.py"),
            "profile": sha(PROFILE),
            "profile_tables": sha(TABLES),
        },
        "equations": {
            "M2D": "exp(.01*c6) * FiniteLens.mass(R*exp(-.01*c7)), as used by FiniteLens.beta",
            "gamma_2D": "d ln mean_Sigma / d ln R = d ln M2D / d ln R - 2",
            "local_surface_density_log_slope": "log ratio of adjacent annular densities divided by annular log width, 0.05 and 0.10",
            "macro_plus_halo_local": "det(d beta/d theta)=0 on centred square windows, 128 and 256 samples per axis",
            "kappa_bar": "M2D / (pi Sigma_crit theta^2)",
            "kappa_local": "0.5 kappa_bar d ln M2D / d ln R",
            "tangential_critical": "kappa_bar = 1",
            "radial_critical": "2 kappa_local - kappa_bar = 1",
        },
        "endpoints": output,
        "comparison": comparison,
        "checks": {
            "both_endpoints_completed": True,
            "finite_positive_mass": True,
            "same_geometry_and_sigma_crit": True,
            "halo_only_critical_structure_labeled": True,
            "no_mass_posterior": True,
        },
        "all_checks_passed": True,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    if "registered_decision" in comparison:
        plot_final_summary(result, OUT / "endpoint_summary.png")
    (OUT / "diagnostics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# C3 F2 端点透镜结构诊断",
        "",
        "该诊断复用 F2 FiniteLens 的注册 M2D 查找表和有限径向壳层修正。端点的源、增益和数据目标没有重新拟合。",
        "",
        "## 固定半径结果",
        "",
        f"两端点分别来自第 {records[0]['cycle']} 和第 {records[1]['cycle']} 轮。质量包含实际射线追踪所用的振幅与尺度修正。斜率差按 η=+1 减 η=0 计算。",
        "",
        "|R (pc)|M2D eta=0 (Msun)|M2D eta=+1 (Msun)|相对变化|平均面密度斜率差|局域面密度斜率差¹|Δα (mas)|",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(RADII_PC):
        a = output["0"]["values"][i]
        row = by_radius[str(float(r))]
        lines.append(
            f"|{r:g}|{a['M2D_msun']:.6g}|{output['1']['values'][i]['M2D_msun']:.6g}|"
            f"{row['fractional_M2D_change']:+.4%}|{row['delta_gamma_2D']:+.5f}|"
            f"{row['delta_local_surface_density_log_slope']:+.5f}|{row['delta_deflection_mas']:+.6g}|"
        )
    lines += [
        "",
        "¹ 局域面密度由相邻的两个环带估计，每个环带的对数宽度为 0.05。JSON 同时给出宽度 0.10 的复核结果。",
        "",
        "## 临界结构",
        "",
        "|端点|最大平均收敛|所在半径 (pc)|切向临界半径 (pc)|径向临界半径 (pc)|",
        "|---|---:|---:|---|---|",
    ]
    for eta in (0, 1):
        c = output[str(eta)]["halo_only_axisymmetric"]
        lines.append(
            f"|eta={eta}|{c['maximum_kappa_bar']:.6g}|{c['radius_of_maximum_kappa_bar_pc']:.6g}|"
            f"{c['tangential_critical_radii_pc']}|{c['radial_critical_radii_pc']}|"
        )
    lines += [
        "",
        f"留出 Q 差（η=+1 减 η=0）为 {comparison['held_out_delta_Q_eta1_minus_eta0']:.5f}。"
        + ("该值已经独立逐行分箱核验。" if "registered_decision" in comparison else "该值取自两个端点的拟合审计，逐行分箱待核验。"),
        "",
        "上表搜索孤立晕在 0.001–300 pc 的轴对称临界半径。下表在扰动晕中心附近，直接从完整宏透镜加晕的射线映射计算二维 Jacobian 的零行列式等值线。开放曲线穿过窗口边界。半径范围为各闭合曲线到晕中心的最小和最大角距离。",
        "",
        "|端点|窗口半宽 (mas)|网格边长|开放曲线数|闭合曲线半径范围 (mas)|",
        "|---|---:|---:|---:|---|",
    ]
    for eta in (0, 1):
        for grid in output[str(eta)]["macro_plus_halo_local"]:
            rings = [r for r in grid["curves"] if r["closed"]]
            ranges = ", ".join(f"{r['min_radius_mas']:.6f}–{r['max_radius_mas']:.6f}" for r in rings)
            lines.append(f"|η={eta}|{grid['half_width_mas']:g}|{grid['grid']}|{len(grid['curves'])-len(rings)}|{ranges or '无'}|")
    lines += ["", "几何交叉检查固定 η=0 的全部七个干扰参数，只换入 η=+1 的六个壳层系数。其结果保存在 JSON 的 shell_only_at_eta0_nuisance 中。"]
    (OUT / "diagnostics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "all_checks_passed": True,
                      "coherent_positive_mass_shift": comparison["coherent_positive_mass_shift"],
                      "coherent_negative_mass_shift": comparison["coherent_negative_mass_shift"],
                      "critical_structure_changed": comparison["critical_structure_changed"]}, ensure_ascii=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run"])
    parser.parse_args()
    run()
