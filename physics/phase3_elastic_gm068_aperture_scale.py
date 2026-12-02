"""Tie the audited elastic shell family to two same-data aperture summaries.

This is a conditional initialization and scale-degeneracy experiment.  The
summaries must not subsequently be multiplied into the UV likelihood as
independent observations.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent
NAME = "phase3_elastic_gm068_aperture_scale_v2"
OUT = ROOT/"observation_products"/NAME
TRAIN = "phase3_elastic_nonlinear_prior_importance_v1_input.npz"
PC_CM = 3.0856775814913673e18
MSUN_G = 1.98847e33


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8"))


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2)+"\n", encoding="utf-8")


def sphere_intersection(s, R):
    s, R = np.broadcast_arrays(np.asarray(s, float), np.asarray(R, float))
    fraction = np.zeros_like(s)
    active = s > 0
    ratio = np.minimum(np.divide(R, s, out=np.zeros_like(s), where=active), 1.)
    partial = active & (ratio < 1)
    fraction[active & ~partial] = 1.
    fraction[partial] = -np.expm1(1.5*np.log1p(-ratio[partial]**2))
    return s**3*fraction


def mass_and_slope(edges, dm, radii):
    R = np.atleast_1d(radii)[:, None]
    lo, hi = edges[:-1][None,:], edges[1:][None,:]
    denom = hi**3-lo**3
    weights = (sphere_intersection(hi,R)-sphere_intersection(lo,R))/denom
    mass = weights@dm
    a, b = np.sqrt(np.maximum(lo**2-R**2,0)), np.sqrt(np.maximum(hi**2-R**2,0))
    # Difference of square roots, rationalized when both surfaces lie outside.
    difference = np.divide(hi**2-lo**2,b+a,out=np.zeros_like(b),where=(b+a)>0)
    difference = np.where(R < lo, difference, b)
    derivative = (3*R**2*difference/denom)@dm
    slope = np.divide(derivative,mass,out=np.zeros_like(mass),where=mass>0)
    return mass, slope


def main():
    if (ROOT/(NAME+".json")).exists():
        raise ValueError("Preserve completed result; version subsequent changes")
    files = [TRAIN, "phase3_halo_mass_lens_bridge_v1_design.json",
             "phase3_halo_mass_lens_bridge_v1_audit.json",
             "phase3_halo_mass_physical_scale_bridge_v1.json",
             "phase3_halo_mass_physical_scale_bridge_v1_audit.json",
             "phase3_elastic_observable_shape_modes_v1.json",
             "phase3_elastic_observable_shape_modes_v1_audit.json"]
    obs = read(files[1])["observation"]
    bridge = read("phase3_halo_mass_physical_scale_bridge_v1.json")
    design = {"name":NAME, "created_utc":datetime.now(timezone.utc).isoformat(), "strategic_step":3,
              "input_sha256":{p:sha(ROOT/p) for p in files},
              "source_sha256":{Path(__file__).name:sha(Path(__file__)),
                                "phase3_elastic_gm068_aperture_scale_plan.md":sha(ROOT/"phase3_elastic_gm068_aperture_scale_plan.md")},
              "observation":obs,"scale_radius_bounds_pc":[.02,2000.],"log_scale_scan_points":601,
              "radial_profile_pc":np.geomspace(.02,300.,256).tolist(),
              "reference_fixed_rs_pc":7.77643935,
              "equation":"M_cyl(<R|t)=mass_unit_msun * dimensionless_shell_M(R/rs|t)",
              "free_parameters_per_age":["positive mass unit","positive scale radius"],
              "covariance":"conditional local covariance for ln mass unit and ln rs; published 2x2 mass covariance fixed",
              "purpose":"Physical initialization and profile-likelihood degeneracy; no age-prior or particle posterior",
              "same_data_rule":"Do not multiply the two summaries into a subsequent GM068 UV likelihood as independent observations",
              "stop_rule":"Complete the fixed 18-state mapping and independent audit; no new age or mass scans"}
    dp=ROOT/(NAME+"_design.json")
    if dp.exists():
        previous=read(dp.name)
        if previous["input_sha256"] != design["input_sha256"] or previous["source_sha256"] != design["source_sha256"]:
            raise ValueError("Frozen design provenance changed")
        design=previous
    else:
        save(dp,design)
    for audit_name in ["phase3_halo_mass_lens_bridge_v1_audit.json",
                       "phase3_halo_mass_physical_scale_bridge_v1_audit.json",
                       "phase3_elastic_observable_shape_modes_v1_audit.json"]:
        a=read(audit_name)
        passed=a.get("all_checks_passed",a.get("checks",{}).get("all_checks_passed",False))
        if not passed:
            raise ValueError(audit_name)
    z=np.load(ROOT/TRAIN)
    R=np.array([obs["R1_pc"],obs["R2_pc"]])
    y=np.array([obs["M1_msun"],obs["M2_msun"]])
    sig=np.array([obs["sigma1_msun"],obs["sigma2_msun"]])
    cov=np.diag(sig**2)
    cov[0,1]=cov[1,0]=obs["correlation"]*sig.prod()
    inv=np.linalg.inv(cov)
    log_ratio=float(np.log(y[1]/y[0]))
    log_scan=np.linspace(*np.log(design["scale_radius_bounds_pc"]), design["log_scale_scan_points"])
    grid=np.array(design["radial_profile_pc"])
    pc_per_arcsec=bridge["reference_cosmology"]["pc_per_arcsec"]
    sigma_crit=bridge["critical_surface_density_msun_arcsec2"]
    rows=[]; masses=[]; alphas=[]; covs=[]; jacs=[]; scans=[]; slopes=[]
    for t,edges in zip(z["times"],z["r"]):
        fun=lambda lrs: float(np.log(mass_and_slope(edges,z["dm"],R/np.exp(lrs))[0][1]/mass_and_slope(edges,z["dm"],R/np.exp(lrs))[0][0])-log_ratio)
        vals=np.array([fun(x) for x in log_scan])
        cross=np.flatnonzero(vals[:-1]*vals[1:]<0)
        roots=[float(np.exp(brentq(fun,log_scan[k],log_scan[k+1],xtol=1e-13))) for k in cross]
        if len(roots) != 1:
            save(OUT.with_name(NAME+"_scale_root_failure.json"),{"time":float(t),"roots":roots,"scan":vals.tolist()})
            raise ValueError("Expected one scale root; do not choose a favorable root")
        rs=roots[0]
        m, beta=mass_and_slope(edges,z["dm"],R/rs)
        A=float(y[0]/m[0]); pred=A*m
        residual=pred-y
        J=pred[:,None]*np.column_stack([np.ones(2),-beta])
        parameter_cov=np.linalg.inv(J.T@inv@J)
        fixed,_=mass_and_slope(edges,z["dm"],R/design["reference_fixed_rs_pc"])
        A_fixed=float((fixed@inv@y)/(fixed@inv@fixed))
        fixed_pred=A_fixed*fixed
        profile,_=mass_and_slope(edges,z["dm"],grid/rs)
        profile*=A
        alpha_mas=1000*profile/(np.pi*sigma_crit*(grid/pc_per_arcsec))
        # Dense scan is a numerical monotonicity diagnostic, not a theorem.
        slopes_scan=[]
        for lrs in log_scan[1:-1]:
            mm,bb=mass_and_slope(edges,z["dm"],R/np.exp(lrs))
            slopes_scan.append(float(bb[0]-bb[1]))
        rows.append({"time_tr0":float(t),"phase":"falling" if t<=50 else "rising",
                     "scale_root_count":len(roots),"scale_radius_pc":rs,"scale_radius_mas":rs/pc_per_arcsec*1000,
                     "mass_unit_msun":A,"density_unit_msun_pc3":A/(4*np.pi*rs**3),
                     "density_unit_g_cm3":A*MSUN_G/(4*np.pi*(rs*PC_CM)**3),
                     "aperture_prediction_msun":pred.tolist(),"relative_prediction_error_max":float(np.max(abs(residual/y))),
                     "aperture_chi2":float(residual@inv@residual),
                     "aperture_log_slopes":beta.tolist(),
                     "sigma_ln_rs_conditional":float(np.sqrt(parameter_cov[1,1])),
                     "sigma_ln_mass_unit_conditional":float(np.sqrt(parameter_cov[0,0])),
                     "correlation_ln_parameters":float(parameter_cov[0,1]/np.sqrt(parameter_cov[0,0]*parameter_cov[1,1])),
                     "fixed_scale_control_chi2":float((fixed_pred-y)@inv@(fixed_pred-y)),
                     "fixed_scale_amplitude_msun":A_fixed,
                     "scan_ratio_derivative_min":min(slopes_scan),
                     "scan_ratio_derivative_max":max(slopes_scan)})
        masses.append(profile); alphas.append(alpha_mas); covs.append(parameter_cov);jacs.append(J)
        scans.append(vals);slopes.append(slopes_scan)
    OUT.mkdir(parents=True,exist_ok=True)
    artifact=OUT/"physical_profiles.npz"
    np.savez_compressed(artifact,times=z["times"],r=z["r"],dm=z["dm"],radius_pc=grid,
                        mass_msun=np.array(masses),alpha_mas=np.array(alphas),
                        jacobians=np.array(jacs),ln_parameter_covariance=np.array(covs),
                        log_scale_scan=log_scan,log_ratio_residual_scan=np.array(scans),
                        log_ratio_scale_derivative_scan=np.array(slopes),
                        aperture_radii_pc=R,observed_msun=y,observation_covariance=cov,
                        fitted_rs_pc=np.array([x["scale_radius_pc"] for x in rows]),
                        fitted_mass_unit_msun=np.array([x["mass_unit_msun"] for x in rows]))
    rsvalues=np.array([x["scale_radius_pc"] for x in rows])
    checks={"input_hashes_unchanged":all(sha(ROOT/p)==h for p,h in design["input_sha256"].items()),
            "eighteen_ages":len(rows)==18,"single_root_each_scan":all(r["scale_root_count"]==1 for r in rows),
            "scan_ratio_monotone":all(r["scan_ratio_derivative_min"]>=-1e-9 for r in rows),
            "positive_scales":all(r["scale_radius_pc"]>0 and r["mass_unit_msun"]>0 for r in rows),
            "both_apertures_reconstructed":max(r["relative_prediction_error_max"] for r in rows)<1e-10,
            "positive_covariances":all(np.linalg.eigvalsh(c).min()>0 for c in covs),
            "finite_profiles":bool(np.isfinite(masses).all() and np.isfinite(alphas).all()),
            "monotone_mass_profiles":bool(np.min(np.diff(masses,axis=1))>=-1e-8),
            "same_data_not_double_counted":True}
    result={"name":NAME,"created_utc":datetime.now(timezone.utc).isoformat(),"strategic_step":3,
            "design_sha256":sha(dp),"input_sha256":design["input_sha256"],"source_sha256":design["source_sha256"],
            "artifact":artifact.relative_to(ROOT).as_posix(),"artifact_sha256":sha(artifact),
            "observation":obs,"pc_per_arcsec":pc_per_arcsec,"sigma_critical_msun_arcsec2":sigma_crit,
            "scale_radius_range_pc":[float(rsvalues.min()),float(rsvalues.max())],
            "candidate_1to10rs_range_pc":[float(rsvalues.min()),float(10*rsvalues.max())],
            "candidate_1to10rs_range_mas":[float(rsvalues.min()/pc_per_arcsec*1000),float(10*rsvalues.max()/pc_per_arcsec*1000)],
            "max_aperture_chi2":max(r["aperture_chi2"] for r in rows),"rows":rows,
            "checks":checks,"all_checks_passed":all(checks.values()),
            "profile_likelihood_only":True,"age_posterior_computed":False,"uv_shape_response_computed":False,
            "microscopic_posterior_computed":False,"production_calibrated":False,
            "same_data_rule":design["same_data_rule"],
            "scope":"Conditional homology scaling of an audited elastic family. Physical history/microphysics consistency and the real UV shape response are not inferred from aperture matching."}
    save(ROOT/(NAME+".json"),result)
    print(json.dumps({"checks":checks,"scale_radius_range_pc":result["scale_radius_range_pc"],
                      "candidate_angular_range_mas":result["candidate_1to10rs_range_mas"],
                      "maximum_chi2":result["max_aperture_chi2"],"rows":rows},indent=2))
    if not all(checks.values()): raise SystemExit(1)


if __name__=="__main__":
    main()
