"""Independent checks of the archived circle Green boundary implementation.

No fitting, GPU work, notebook edits, or archived-result replacement.
"""
from pathlib import Path
import argparse
import json
import math
import numpy as np
import pandas as pd
from paper1_cp3_dirichlet_diagnosis import exact_green, integrate_exact


class Circle:
    center = np.array([250.0, 250.0])
    radius = 250.0

    def sample_boundary(self, count):
        angle = np.arange(count) * (2 * math.pi / count)
        normal = np.column_stack((np.cos(angle), np.sin(angle)))
        return self.center + self.radius * normal, normal, None


def harmonic(points):
    x, y = np.asarray(points).T
    return x * x - y * y + 0.3 * x * y + 5.0


def poisson_apply(target, boundary, values, domain, chunk=256):
    result = np.zeros(len(target))
    numerator = domain.radius**2 - np.sum((target - domain.center)**2, axis=1)
    ds = 2 * math.pi * domain.radius / len(boundary)
    for first in range(0, len(boundary), chunk):
        b = boundary[first:first + chunk]
        distance2 = np.sum((target[:, None] - b[None])**2, axis=-1)
        kernel = numerator[:, None] / (2 * math.pi * domain.radius * distance2)
        result += kernel @ (values[first:first + chunk] * ds)
    return result


def fourier_boundary_lift(target, boundary_values, domain):
    """Harmonic extension of the boundary trigonometric interpolant, not an interior oracle."""
    count = len(boundary_values)
    coefficients = np.fft.rfft(boundary_values) / count
    z = ((target[:, 0] - domain.center[0])
         + 1j * (target[:, 1] - domain.center[1])) / domain.radius
    result = np.full(len(target), coefficients[0].real)
    for mode in range(1, len(coefficients)):
        weight = 1 if count % 2 == 0 and mode == count // 2 else 2
        result += weight * np.real(coefficients[mode] * z**mode)
    return result


def constant_fd_limit(target, domain, step):
    """Exact angular integral of the original FD kernel for g=1."""
    r = np.linalg.norm(target - domain.center, axis=1)
    logs = [np.log(np.maximum(r, domain.radius - k * step) / domain.radius)
            for k in (1, 2, 3)]
    return domain.radius * (5 * logs[0] - 8 * logs[1] + 3 * logs[2]) / (2 * step)


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    domain = Circle()
    M = 128
    h = 500.0 / M
    axis = (np.arange(M) + 0.5) * h
    X, Y = np.meshgrid(axis, axis)
    target = np.column_stack((X.ravel(), Y.ravel()))
    target = target[np.linalg.norm(target - domain.center, axis=1) < domain.radius]
    distance = domain.radius - np.linalg.norm(target - domain.center, axis=1)
    reference = harmonic(target)
    rows = []

    def record(route, count, step, pred, exact):
        diff = pred - exact
        row = dict(route=route, boundary_points=count, step=step,
                   receiver_points=len(target),
                   relative_l2=float(np.linalg.norm(diff) / np.linalg.norm(exact)),
                   maximum_absolute_error=float(np.max(np.abs(diff))))
        rows.append(row)
        print(json.dumps(row), flush=True)

    b, n, _ = domain.sample_boundary(128)
    samples = target[::400]
    reciprocal_gap = np.max(np.abs(exact_green(samples, samples + [0.2, 0.1], domain)
                                   - exact_green(samples + [0.2, 0.1], samples, domain).T))
    boundary_gap = np.max(np.abs(exact_green(samples, b, domain)))
    assert boundary_gap < 1e-11
    assert reciprocal_gap < 1e-12

    stencil_moments = [sum(a * k**power for a, k in zip((5, -8, 3), (1, 2, 3))) / 2
                       for power in range(4)]
    assert stencil_moments[:3] == [0.0, -1.0, 0.0]

    for count in (128, 512):
        b, _, _ = domain.sample_boundary(count)
        ones = poisson_apply(target, b, np.ones(count), domain)
        polynomial = poisson_apply(target, b, harmonic(b), domain)
        record("exact_Poisson_periodic_trapezoid_constant", count, None,
               ones, np.ones(len(target)))
        record("exact_Poisson_periodic_trapezoid_polynomial", count, None,
               polynomial, reference)
        z = ((target[:, 0] - 250) + 1j * (target[:, 1] - 250)) / 250
        closed_mass = (1 - np.abs(z)**(2 * count)) / np.abs(1 - z**count)**2
        assert np.max(np.abs(ones - closed_mass)) < 1e-8
        reconstructed = fourier_boundary_lift(target, harmonic(b), domain)
        record("boundary_only_Fourier_Poisson_polynomial", count, None,
               reconstructed, reference)
        assert np.linalg.norm(reconstructed - reference) / np.linalg.norm(reference) < 1e-13

    for count, step in ((128, h / 4), (512, h / 4)):
        pred = integrate_exact(target, domain, count, step)
        record("exact_G_original_FD_polynomial", count, step, pred, reference)

    step = h / 4
    limiting_constant = constant_fd_limit(target, domain, step)
    record("exact_G_original_FD_constant_infinite_quadrature", 0, step,
           limiting_constant, np.ones(len(target)))
    assert np.max(np.abs(limiting_constant[distance < step])) < 1e-11

    # A generic interior target checks the normal-derivative sign and second order.
    point = np.array([[300.0, 310.0]])
    b, n, _ = domain.sample_boundary(128)
    exact_derivative = -(domain.radius**2 - np.sum((point - domain.center)**2, axis=1))[:, None]
    exact_derivative = exact_derivative / (2 * math.pi * domain.radius
                                         * np.sum((point[:, None] - b[None])**2, axis=-1))
    derivative_rows = []
    for eps in (8.0, 4.0, 2.0, 1.0, 0.5):
        values = [exact_green(point, b - k * eps * n, domain) for k in (1, 2, 3)]
        computed = (5 * values[0] - 8 * values[1] + 3 * values[2]) / (2 * eps)
        error = float(np.linalg.norm(computed - exact_derivative) / np.linalg.norm(exact_derivative))
        derivative_rows.append(dict(step=eps, relative_l2_derivative=error))
    assert derivative_rows[-1]["relative_l2_derivative"] < derivative_rows[0]["relative_l2_derivative"] / 100

    near = domain.center + np.array([[domain.radius - 0.1, 0.0]])
    b, n, _ = domain.sample_boundary(131072)
    values = [exact_green(near, b - k * step * n, domain) for k in (1, 2, 3)]
    dense_constant = float(-(5 * values[0] - 8 * values[1] + 3 * values[2]).sum()
                           * (2 * math.pi * domain.radius / len(b)) / (2 * step))
    assert abs(dense_constant) < 1e-8

    protocol = dict(M=M, h=h, epsilon=step, receiver_points=len(target),
                    minimum_boundary_distance=float(distance.min()),
                    points_in_invalid_FD_collar=int(np.count_nonzero(distance < 3 * step)),
                    points_with_constant_FD_limit_zero=int(np.count_nonzero(distance < step)),
                    exact_green_boundary_maximum=boundary_gap,
                    exact_green_reciprocity_maximum=float(reciprocal_gap),
                    stencil_moments=stencil_moments,
                    constant_boundary_dense_FD_at_distance_0_1=dense_constant,
                    exact_constant_boundary_solution=1.0,
                    Fourier_input="boundary samples only; no interior values used",
                    fitting="none", original_results="retained unchanged")
    pd.DataFrame(rows).to_csv(output / "boundary_route_checks.csv", index=False)
    pd.DataFrame(derivative_rows).to_csv(output / "derivative_convergence.csv", index=False)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps(protocol, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/dirichlet_exact_boundary_audit_20261005"))
    run(parser.parse_args().output)
