"""Pilot long-window scan of velocity scale, LMFP coefficient, and closure power."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from external_gravothermal_calibration import (
    calibration_objective,
    compare_central_history,
    compare_profile,
    load_calibration_target,
    sample_profile_for_target,
)
from external_gravothermal_reference import load_case
from external_local_gravothermal import _luminosity, evolve, initial_state
from gravothermal_numerical_diagnostics import EvolutionTrace
from heat_transport_closure import A_MAXWELL, B_CHAPMAN_ENSKOG, TwoStateHeatMoments
from microphysics_interface import G_CGS, KM_S_TO_CM_S, PC_TO_CM
from two_state_elastic_transport import TwoStateElasticTransport
from external_transport_bridge import make_dimensionless_scale


ROOT = Path(__file__).resolve().parent
TABLE_PATH = ROOT / "two_state_heat_transport_reference.json"
TARGET_PATH = ROOT / "phase3_external_gravothermal_reference_audit.json"
OUTPUT_JSON = ROOT / "phase3_transport_calibration_scan.json"
OUTPUT_MD = ROOT / "phase3_transport_calibration_scan.md"
DEFAULT_VELOCITY_SCALE = 0.038107641908205786


def parse_csv(text: str) -> tuple[float, ...]:
    values = tuple(float(item.strip()) for item in text.split(",") if item.strip())
    if not values or any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("comma-separated values must be finite and positive")
    return values


def make_local_callback(moments, scale, c_lmfp: float, velocity_power: int):
    if c_lmfp <= 0.0 or velocity_power not in (3, 5):
        raise ValueError("invalid transport parameters")

    def callback(rho_norm, u):
        values = []
        radius_velocity = scale.radius_scale_pc * PC_TO_CM * scale.velocity_scale_km_s * KM_S_TO_CM_S
        for rho_n, energy in zip(rho_norm, u):
            speed_norm = math.sqrt(2.0 * float(energy) / 3.0)
            speed_phys = scale.velocity_scale_km_s * speed_norm
            speed_cgs = speed_phys * KM_S_TO_CM_S
            rho_phys = float(rho_n) * scale.density_scale_g_cm3
            p3 = moments.evaluate(speed_phys, 0.0, 3).mixture_effective_cm2_g
            p5 = moments.evaluate(speed_phys, 0.0, 5).mixture_effective_cm2_g
            sigma_lmfp = p3 if velocity_power == 3 else p5
            smfp = B_CHAPMAN_ENSKOG * speed_cgs / (rho_phys * p5)
            lmfp = A_MAXWELL * c_lmfp * sigma_lmfp * speed_cgs**3 / (4.0 * math.pi * G_CGS)
            effective = smfp * lmfp / (smfp + lmfp)
            values.append(effective / radius_velocity)
        return np.asarray(values, dtype=float)

    return callback


def speed_domain(state, scale, table) -> dict[str, object]:
    speeds = [
        scale.velocity_scale_km_s * math.sqrt(2.0 * value / 3.0)
        for value in state.internal_energy
    ]
    return {
        "min_km_s": min(speeds),
        "max_km_s": max(speeds),
        "table_min_km_s": table.rows[0].velocity_relative_km_s,
        "table_max_km_s": table.rows[-1].velocity_relative_km_s,
        "inside_table": (
            table.rows[0].velocity_relative_km_s <= min(speeds)
            and max(speeds) <= table.rows[-1].velocity_relative_km_s
        ),
    }


def run_candidate(case, moments, table, target, velocity_scale, c_lmfp, power, epsilon,
                  *, max_dt=math.inf, align_save_times=False, relaxation_steps=10,
                  diagnostic_stride=0, max_steps=150000, conservative_geometry=False):
    scale = make_dimensionless_scale(case.profile, moments, velocity_scale, pivot_p=5)
    callback = make_local_callback(moments, scale, c_lmfp, power)
    initial = initial_state(case.profile)
    initial_luminosity = _luminosity(
        np.asarray(initial.radii),
        np.asarray(initial.density),
        np.asarray(initial.internal_energy),
        callback,
    )
    initial = replace(initial, luminosity=tuple(float(value) for value in initial_luminosity))
    trace = EvolutionTrace(initial, stride=diagnostic_stride, max_dt=max_dt) if diagnostic_stride else None
    final, snapshots = evolve(
        initial,
        callback,
        max_steps=max_steps,
        epsilon=epsilon,
        t_end=target.source_time,
        save_times=target.central_history_times,
        use_stored_initial_luminosity=True,
        max_dt=max_dt,
        align_save_times=align_save_times,
        relaxation_steps=relaxation_steps,
        step_observer=trace,
        conservative_geometry=conservative_geometry,
    )
    states = (initial,) + tuple(s for s in snapshots if s.time > initial.time)
    local_profile = sample_profile_for_target(target, final)
    profile_residual = compare_profile(target, local_profile)
    history_residual = compare_central_history(
        target,
        tuple(state.time for state in states),
        tuple(state.density[0] for state in states),
        tuple(state.internal_energy[0] for state in states),
    )
    objective = calibration_objective(profile_residual, history_residual)
    return {
        "velocity_scale_km_s": velocity_scale,
        "c_lmfp": c_lmfp,
        "velocity_power": power,
        "epsilon": epsilon,
        "integration_controls": {
            "max_dt": max_dt if math.isfinite(max_dt) else None,
            "align_save_times": align_save_times, "relaxation_steps": relaxation_steps,
            "diagnostic_stride": diagnostic_stride, "max_steps": max_steps,
            "conservative_geometry": conservative_geometry,
        },
        "numerical_trace": trace.finish(final) if trace else None,
        "central_history": {"time": [s.time for s in states],
                            "density": [s.density[0] for s in states],
                            "internal_energy": [s.internal_energy[0] for s in states]},
        "scale": scale.__dict__,
        "steps": final.step,
        "time": final.time,
        "speed_domain": speed_domain(final, scale, table),
        "central_density_final": final.density[0],
        "central_internal_energy_final": final.internal_energy[0],
        "mass_conservation_max_relative": float(
            max(abs(a / b - 1.0) for a, b in zip(final.mass, initial.mass))
        ),
        "positive_state": bool(
            np.all(np.asarray(final.density) > 0.0)
            and np.all(np.asarray(final.internal_energy) > 0.0)
            and np.all(np.asarray(final.radii) > 0.0)
        ),
        "profile_residual": profile_residual,
        "history_residual": history_residual,
        "objective": objective,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shell-count", type=int, default=96)
    parser.add_argument("--velocity-scales", default=str(DEFAULT_VELOCITY_SCALE))
    parser.add_argument("--c-values", default="0.5,0.7071067811865478,1.0")
    parser.add_argument("--powers", default="3,5")
    parser.add_argument("--epsilon", type=float, default=0.001)
    parser.add_argument("--max-dt", type=float, default=math.inf)
    parser.add_argument("--align-save-times", action="store_true")
    parser.add_argument("--relaxation-steps", type=int, default=10)
    parser.add_argument("--diagnostic-stride", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=150000)
    parser.add_argument("--conservative-geometry", action="store_true")
    parser.add_argument("--output-json", default=str(OUTPUT_JSON))
    parser.add_argument("--output-md", default=str(OUTPUT_MD))
    args = parser.parse_args()

    output_json = Path(args.output_json)
    output_md = Path(args.output_md)

    velocity_scales = parse_csv(args.velocity_scales)
    c_values = parse_csv(args.c_values)
    powers = tuple(int(item.strip()) for item in args.powers.split(",") if item.strip())
    if any(power not in (3, 5) for power in powers):
        raise ValueError("powers must contain only 3 or 5")
    table = TwoStateElasticTransport.from_dict(json.loads(TABLE_PATH.read_text(encoding="utf-8")))
    moments = TwoStateHeatMoments(table)
    case = load_case("external_reference", args.shell_count)
    target = load_calibration_target(TARGET_PATH)
    runtime_paths = [ROOT/name for name in (
        "phase3_transport_calibration_scan.py", "external_local_gravothermal.py",
        "gravothermal_numerical_diagnostics.py", "external_gravothermal_reference.py",
        "external_gravothermal_calibration.py", "external_transport_bridge.py", "heat_transport_closure.py",
        "two_state_elastic_transport.py", "microphysics_interface.py", TABLE_PATH.name, TARGET_PATH.name)]
    profile_dir = ROOT/"external_reference"/"initial_profiles"/case.profile.tag
    runtime_paths.extend(profile_dir/name for name in case.profile.manifest["files"])
    runtime_paths.append(profile_dir/"manifest.json")
    runtime_hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in runtime_paths}

    results = []
    failures = []
    for velocity_scale in velocity_scales:
        for c_lmfp in c_values:
            for power in powers:
                label = f"v{velocity_scale:.8g}_c{c_lmfp:.8g}_p{power}"
                try:
                    result = run_candidate(
                        case, moments, table, target, velocity_scale, c_lmfp, power, args.epsilon,
                        max_dt=args.max_dt, align_save_times=args.align_save_times,
                        relaxation_steps=args.relaxation_steps, diagnostic_stride=args.diagnostic_stride,
                        max_steps=args.max_steps,
                        conservative_geometry=args.conservative_geometry,
                    )
                    result["label"] = label
                    results.append(result)
                    print(json.dumps({"completed": label, "objective": result["objective"]["objective"]}))
                except Exception as exc:
                    failures.append({"label": label, "error": repr(exc)})
                    print(json.dumps({"failed": label, "error": repr(exc)}))

    valid = [
        result
        for result in results
        if result["positive_state"]
        and result["speed_domain"]["inside_table"]
        and result["mass_conservation_max_relative"] < 1.0e-13
        and math.isfinite(result["objective"]["objective"])
    ]
    valid.sort(key=lambda result: result["objective"]["objective"])
    checks = {
        "at_least_one_candidate_completed": bool(results),
        "all_completed_candidates_reach_target": all(
            abs(result["time"] - target.source_time) < 1.0e-12 for result in results
        ),
        "all_completed_candidates_positive": all(result["positive_state"] for result in results),
        "all_completed_candidates_inside_table": all(
            result["speed_domain"]["inside_table"] for result in results
        ),
        "all_completed_candidates_conserve_mass": all(
            result["mass_conservation_max_relative"] < 1.0e-13 for result in results
        ),
        "at_least_one_valid_candidate": bool(valid),
        "target_objective_finite": all(math.isfinite(result["objective"]["objective"]) for result in valid),
    }
    payload = {
        "audit_name": "phase3_transport_calibration_scan",
        "status": "pilot_scan_passed" if all(checks.values()) else "pilot_scan_incomplete",
        "all_checks_passed": all(checks.values()),
        "production_calibrated": False,
        "runtime_source_sha256": runtime_hashes,
        "runtime_environment": {"python": sys.version, "numpy": np.__version__,
                                "platform": platform.platform(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                                "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID")},
        "scan_design": {
            "shell_count": args.shell_count,
            "velocity_scales_km_s": velocity_scales,
            "c_lmfp_values": c_values,
            "velocity_powers": powers,
            "epsilon": args.epsilon,
            "max_dt": args.max_dt if math.isfinite(args.max_dt) else None,
            "align_save_times": args.align_save_times,
            "relaxation_steps": args.relaxation_steps,
            "conservative_geometry": args.conservative_geometry,
            "target_source_time": target.source_time,
            "target_status": target.status,
        },
        "checks": checks,
        "results": results,
        "failures": failures,
        "best_candidate": valid[0] if valid else None,
        "runner_up": valid[1] if len(valid) > 1 else None,
        "source_sha256": {
            str(path.name): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (TABLE_PATH, TARGET_PATH)
        },
        "scientific_scope": (
            "This is a provisional numerical calibration scan against the external reference target. "
            "It does not calibrate the microphysical Hamiltonian, establish a physical halo history, "
            "or authorize a GM068 observational posterior."
        ),
    }
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    lines = [
        "# 输运桥接长窗参数扫描",
        "",
        f"壳层数：{args.shell_count}；目标时间：{target.source_time:.11g}；目标状态：{target.status}。",
        "本扫描只用于在 provisional 外部目标上筛选速度尺度、LMFP 系数和 p=3/p=5 闭合的候选；不产生生产标定或 GM068 后验。",
        "",
        "| label | v-scale | C_lmfp | p | steps | objective | central density |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in valid:
        lines.append(
            f"| {result['label']} | {result['velocity_scale_km_s']:.8g} | "
            f"{result['c_lmfp']:.8g} | {result['velocity_power']} | {result['steps']} | "
            f"{result['objective']['objective']:.8g} | {result['central_density_final']:.8g} |"
        )
    if failures:
        lines.extend(["", "失败候选："])
        lines.extend(f"- {item['label']}: {item['error']}" for item in failures)
    if valid:
        lines.extend(
            [
                "",
                f"最佳候选：{valid[0]['label']}，目标函数 {valid[0]['objective']['objective']:.8g}。",
                "该排序只表示对当前 provisional 外部目标的数值匹配优先级；必须在 192 壳层、固定外边界、时间步减半和独立流体/N-body 目标下复核后，才能讨论生产输运。",
            ]
        )
    lines.extend(["", "| check | passed |", "|---|---:|"])
    lines.extend(f"| {name} | {str(value).lower()} |" for name, value in checks.items())
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"], "all_checks_passed": payload["all_checks_passed"], "valid": len(valid), "failures": len(failures)}))
    if not payload["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
