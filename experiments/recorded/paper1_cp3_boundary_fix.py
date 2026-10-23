"""Boundary-only circle lifting and an explicit repair of Green surface evaluation.

The accepted runs and fitted coefficients are immutable. This supplement keeps
the failed inward-difference route as evidence, rather than relabeling it.
"""
from pathlib import Path
import argparse
import math
import shutil
import time

import numpy as np
import pandas as pd
import torch

import paper1_checkpoint2 as cp
import paper1_checkpoint3 as cp3
from paper1_cp3_dirichlet_diagnosis import harmonic, integrate_exact


def circle_poisson_lift(target, boundary_values, domain):
    """Integrate the disk Poisson kernel against a boundary trig interpolant.

    Only boundary samples enter this function. No interior reference values,
    numerical normal differences, or target-dependent boundary masks are used.
    Samples must be real and at theta=2*pi*j/N, as in sample_boundary().
    """
    target = np.asarray(target, dtype=np.float64).reshape(-1, 2)
    values = np.asarray(boundary_values, dtype=np.float64)
    if values.ndim != 1 or len(values) < 3 or not np.isfinite(values).all():
        raise ValueError("Provide at least three finite, real boundary samples.")
    relative = (target - np.asarray(domain.center)) / float(domain.radius)
    z = relative[:, 0] + 1j * relative[:, 1]
    if not np.isfinite(z).all() or np.any(np.abs(z) > 1 + 32*np.finfo(float).eps):
        raise ValueError("Poisson lifting is defined on the closed physical disk.")
    coefficients = np.fft.rfft(values) / len(values)
    result = np.full(len(target), coefficients[0].real)
    power = np.ones(len(target), dtype=np.complex128)
    for mode in range(1, len(coefficients)):
        power *= z
        nyquist = len(values) % 2 == 0 and mode == len(values)//2
        result += (1 if nyquist else 2) * np.real(coefficients[mode] * power)
    return result


def free_boundary_lift(target, boundary_values, domain):
    """Exact product integration of -d_n Phi on a circle.

    -d_n Phi = 1/(4*pi*R) + P/2, with P the dimensional Poisson kernel.
    """
    values = np.asarray(boundary_values, dtype=np.float64)
    return 0.5 * (values.mean() + circle_poisson_lift(target, values, domain))


@torch.inference_mode()
def learned_image_normal_derivative(ns, model, target, sources, normals):
    """Analytic source-normal derivative of the moving-image corrector.

    Cell coefficients are held constant inside each source cell. This does not
    enforce reciprocity or include distributional jumps of cell coefficients.
    """
    domain = model.domain
    device = ns["DEVICE"]
    src = torch.as_tensor(domain.normalize(sources), device=device, dtype=torch.float64)
    scaled = model.q * src
    cell = scaled.floor().long().clamp(0, model.q-1)
    local = scaled-cell
    lattice = ns["lattice_metadata_qK"](
        model.q, model.K, device=device, domain=domain
    )["m"]
    even = (lattice[None]-cell[:, None]).remainder(2) == 0
    images = torch.where(even, lattice[None]+local[:, None],
                         lattice[None]+1-local[:, None])/model.q
    jacobian_sign = torch.where(even, 1.0, -1.0)
    alpha = model._image_alpha_cell[cell[:, 1], cell[:, 0]]
    length = src.new_tensor(domain.L)
    normal = src.new_tensor(normals)
    receiver = src.new_tensor(domain.normalize(target))
    values = []
    for first in range(0, len(target), 1024):
        diff = (receiver[first:first+1024][None, :, None]-images[:, None])*length
        numerator = (diff*jacobian_sign[:, None]*normal[:, None, None]).sum(-1)
        derivative = numerator/(2*math.pi*(diff*diff).sum(-1))
        values.append(torch.einsum("sti,si->st", derivative, alpha).cpu().numpy().T)
    return np.concatenate(values, axis=0)


@torch.inference_mode()
def learned_green_product_lift(ns, model, target, boundary_values):
    """Repair source differentiation and the known singular free-space part.

    Integrate -d_n(Ghat)= -d_n(Phi)-d_n(Hhat). The first term uses analytic
    circle product integration; the image term uses analytic derivatives and
    periodic trapezoidal quadrature. The saved Green model is unchanged.
    """
    domain = model.domain
    values = np.asarray(boundary_values, dtype=np.float64)
    boundary, normals, _ = domain.sample_boundary(len(values))
    ds = 2*math.pi*float(domain.radius)/len(values)
    result = free_boundary_lift(target, values, domain)
    for first in range(0, len(values), 8):
        derivative = learned_image_normal_derivative(
            ns, model, target, boundary[first:first+8], normals[first:first+8]
        )
        result -= derivative @ (values[first:first+8]*ds)
    return result


def unknown_boundary(theta):
    """Smooth nonpolynomial boundary input; no interior solution supplied."""
    return 1 + 0.3*np.exp(12*(np.cos(theta-0.8)-1)) + 0.2*np.sin(7*theta)


def run(directory, levels=(128, 256, 512, 1024)):
    directory = Path(directory)
    output = directory/"dirichlet_repair"
    output.mkdir(exist_ok=True)
    from audit_dirichlet_exact_boundary import run as audit_exact_boundary
    audit_exact_boundary(output/"exact_G_verification")
    ns = cp.load_scope(directory)
    domain = ns["DOMAINS"]["circle"]
    target, mask = cp.point_grid(ns, domain, 128)
    exact_w = harmonic(target)
    fields = cp3.fields(directory, ns, "circle", 128)
    exact_v = np.asarray(fields["u"])[:, mask]
    original_models = {
        q: cp.digest(cp.model_path(directory, "circle", q, 3)) for q in (4, 16)
    }
    original_diagnostic = directory/"dirichlet_diagnosis/dirichlet_decomposition.csv"
    old_hash = cp.digest(original_diagnostic)
    rows, per_query, checks = [], [], []

    def record(route, count, lifting, q=None, prediction_v=None, case="archived_polynomial", elapsed=None):
        reference = exact_w if case == "archived_polynomial" else unknown_reference
        error = lifting-reference
        row = dict(route=route, case=case, domain="circle", M=128, q=q,
                   K=3 if q is not None else None, boundary_points=count,
                   receiver_points=len(target), E_w=np.linalg.norm(error)/np.linalg.norm(reference),
                   max_abs_w_error=np.max(np.abs(error)), lift_wall_s=elapsed,
                   masks="physical disk only; no source or boundary exclusion")
        if prediction_v is not None:
            denominator = np.linalg.norm(exact_v+reference[None], axis=1)
            errors = np.linalg.norm(prediction_v+lifting[None]-exact_v-reference[None], axis=1)/denominator
            v_errors = np.linalg.norm(prediction_v-exact_v, axis=1)/np.linalg.norm(exact_v, axis=1)
            row.update(samples=len(errors), E_mean=errors.mean(), E_median=np.median(errors),
                       E_max=errors.max(), E_v_mean=v_errors.mean(),
                       v_over_u_norm_mean=np.mean(np.linalg.norm(exact_v, axis=1)/denominator))
            for i, (e, ev) in enumerate(zip(errors, v_errors)):
                per_query.append(dict(route=route, case=case, q=q, K=3, M=128,
                                      boundary_points=count, query_id=i, E_u=e, E_v=ev))
        rows.append(row)
        pd.DataFrame(rows).to_csv(output/"boundary_repair_summary.csv", index=False)
        print(row, flush=True)

    # The reference for the extra nonpolynomial case also uses boundary samples
    # only, with a separate 4096/8192 refinement consistency check.
    unknown_reference = circle_poisson_lift(
        target, unknown_boundary(np.arange(4096)*(2*math.pi/4096)), domain
    )
    fine_reference = circle_poisson_lift(
        target, unknown_boundary(np.arange(8192)*(2*math.pi/8192)), domain
    )
    reference_gap = np.linalg.norm(unknown_reference-fine_reference)/np.linalg.norm(fine_reference)
    assert reference_gap < 1e-12
    checks.append(dict(check="Nonpolynomial boundary reference 4096 vs 8192", value=reference_gap, status="pass"))
    for count in levels:
        boundary, _, _ = domain.sample_boundary(count)
        theta = np.arange(count)*(2*math.pi/count)
        start = time.perf_counter()
        lifting = circle_poisson_lift(target, harmonic(boundary), domain)
        elapsed = time.perf_counter()-start
        record("boundary_only_Poisson_product_integration", count, lifting, elapsed=elapsed)
        assert np.linalg.norm(lifting-exact_w)/np.linalg.norm(exact_w) < 1e-13
        record("boundary_only_Poisson_product_integration", count,
               circle_poisson_lift(target, unknown_boundary(theta), domain), case="nonpolynomial_boundary")
    checks.append(dict(check="Polynomial reproduced using boundary values only", value=max(
        r["E_w"] for r in rows if r["case"] == "archived_polynomial"), status="pass"))

    old = pd.read_csv(original_diagnostic)
    selected = old[(old.route == "learned_G_finite_difference") &
                   (old.boundary_points == 128) & np.isclose(old.step, 500/128/4)]
    selected.to_csv(output/"historical_failed_surface_route.csv", index=False)
    for q in (4, 16):
        spec = dict(domain="circle", q=q, K=3, M=128)
        model = cp3.model_data(directory, spec, ns)
        plan = cp3.make_plan(ns, model, spec, cp3.MERGED)
        prediction_v = cp3.apply(ns, model, plan,
            torch.as_tensor(fields["f"], dtype=torch.float64), cp3.MERGED).numpy()[:, mask]
        del plan
        cp.release()
        angle = np.array([0.7, 1.1, 2.3])
        normal = np.column_stack((np.cos(angle), np.sin(angle)))
        source = np.asarray(domain.center)+float(domain.radius)*normal
        probe = np.asarray(domain.center)+np.array([[0, 0], [-50, -50], [50, -50]])
        from paper1_cp3_dirichlet_diagnosis import free_normal_derivative
        analytic = free_normal_derivative(probe, source, normal)+learned_image_normal_derivative(
            ns, model, probe, source, normal)
        eps = 0.01
        plus = cp.lgnn_points(ns, model, probe, source+eps*normal, batch=3).numpy().T
        minus = cp.lgnn_points(ns, model, probe, source-eps*normal, batch=3).numpy().T
        derivative_gap = np.linalg.norm(analytic-(plus-minus)/(2*eps))/np.linalg.norm(analytic)
        assert derivative_gap < 1e-5, derivative_gap
        checks.append(dict(check=f"Analytic source derivative vs safe central differences q={q}",
                           value=derivative_gap, status="pass"))
        for count in (128, 512, 1024):
            boundary, _, _ = domain.sample_boundary(count)
            start = time.perf_counter()
            learned = learned_green_product_lift(ns, model, target, harmonic(boundary))
            cp.sync()
            record("learned_G_analytic_derivative_free_product", count, learned,
                   q, prediction_v, elapsed=time.perf_counter()-start)
            if count <= 512:
                # Independent equivalence to the old analytic derivative control,
                # with its free-space trapezoid replaced algebraically.
                saved = np.load(directory/"dirichlet_diagnosis"/
                    f"learned_G_analytic_source_derivative_q{q}_nb{count}_stepNone_harmonic.npy")
                saved_poisson = np.load(directory/"dirichlet_diagnosis"/
                    f"exact_Poisson_kernel_qNone_nb{count}_stepNone_harmonic.npy")
                alternate = saved + 0.5*(circle_poisson_lift(target, harmonic(boundary), domain)-saved_poisson)
                gap = np.linalg.norm(learned-alternate)/np.linalg.norm(exact_w)
                assert gap < 1e-10
                checks.append(dict(check=f"Analytic image derivative independent check q={q}, Nb={count}", value=gap, status="pass"))
        boundary, _, _ = domain.sample_boundary(128)
        lifting = circle_poisson_lift(target, harmonic(boundary), domain)
        record("LGNN_volume_plus_boundary_only_Poisson_lift", 128, lifting, q, prediction_v)
        record("known_harmonic_lifting_control", 0, exact_w, q, prediction_v)
        record("LGNN_volume_plus_boundary_only_Poisson_lift", 128,
               circle_poisson_lift(target, unknown_boundary(np.arange(128)*2*math.pi/128), domain),
               q, prediction_v, case="nonpolynomial_boundary")
        del model
        cp.release()
    for q, digest in original_models.items():
        assert cp.digest(cp.model_path(directory, "circle", q, 3)) == digest
        checks.append(dict(check=f"Frozen model bytes unchanged q={q}", value=digest, status="pass"))
    assert cp.digest(original_diagnostic) == old_hash
    checks.append(dict(check="Historical failed diagnostic unchanged", value=old_hash, status="pass"))
    pd.DataFrame(per_query).to_csv(output/"boundary_repair_per_query.csv", index=False)
    pd.DataFrame(checks).to_csv(output/"boundary_repair_checks.csv", index=False)
    cp3.dump(output/"protocol.json", dict(
        M=128, receiver_points=len(target), queries=50, q=[4, 16], K=3,
        loads_sha256=cp.digest(directory/"inputs/cp1/loads_circle.json"),
        source="frozen original LGNN coefficients; no refitting; merged FFT volume evaluation",
        g="x^2-y^2+0.3*x*y+5 evaluated on boundary only for the numerical lift",
        additional_boundary="1+0.3*exp(12*(cos(theta-0.8)-1))+0.2*sin(7*theta)",
        circle_solver="Exact Poisson-kernel product integration against a boundary trigonometric interpolant",
        learned_route="Analytic moving-image source derivative plus exact free-space circle product integration",
        component_policy="E_v, E_w and full-field E_u reported separately",
        model_note="Circle-specific harmonic lifting is not claimed as learned-Green derivative accuracy",
        reference_policy="Polynomial interior used only for validation; nonpolynomial reference from 4096 boundary samples, checked at 8192",
        masks="All physical-domain cell centres; no source or boundary mask",
        timing="Lift wall times are diagnostic single CPU/GPU wall measurements, not benchmark A/b",
        historical_diagnostic_sha256=old_hash, models_sha256=original_models))
    for name in (Path(__file__).name, "audit_dirichlet_exact_boundary.py",
                 "test_paper1_cp3_boundary_fix.py"):
        shutil.copy2(cp3.ROOT/name, directory/name)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path)
    args = parser.parse_args()
    run(args.directory or Path(cp3.read(cp3.LATEST)["directory"]))
