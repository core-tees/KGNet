"""Section 4.6: two MOOSE-audited 3D screened-Poisson cases.

The mixed mechanics and Gaussian-modulated Dirichlet MMS configurations retain
their original q=1, K=2, physical grid, and reference definitions. The
image-coefficient solve uses the current GPU MFS-SVD/Arnoldi-TSQR path.
Volume and top-flux integrals each merge all mirror charges before one
convolution; the old unused clipped Yukawa poles are not Fourier transformed.
Both comparisons are rendered on genuine 3D axes using orthogonal surfaces.
"""

from pathlib import Path

SECTION46_VERSION = "two_cases_case1_analytic_only_dpi600_v3"
SECTION46_CASE_NAMES = (
    "3d_screened_poisson_mixed_DN",
    "3d_screened_poisson_dirichlet_gaussian_MMS",
)
SECTION46_FIGURE_SUBDIR = Path("section4_lgnn_outputs") / "figures"
SECTION46_Q = 1
SECTION46_K = 2
SECTION46_GRID = (50, 50, 25)  # Nx, Ny, Nz
SECTION46_LENGTHS = (10.0, 10.0, 10.0)
SECTION46_KAPPA = 0.5
SECTION46_FACE_SIDE = 20
SECTION46_SOURCE_SHAPE = (10, 10, 5)
SECTION46_SOURCE_BATCH = 8
SECTION46_IMAGE_CHUNK = 8
SECTION46_RCOND = 1.0e-12
SECTION46_FIGURE_DPI = 600
SECTION46_CALIBRATION_SOURCES = 12
SECTION46_BODY_FORCE = -10.0
SECTION46_TOP_FLUX = -2.0
SECTION46_CASE1_MOOSE_FILENAME = "moose_truth_2.csv"
SECTION46_CASE1_FIGURE_FILENAME = "case1_lgnn_vs_analytical.png"
SECTION46_MOOSE_MIXED_CSV = str((Path.cwd() / SECTION46_CASE1_MOOSE_FILENAME).resolve())
SECTION46_MOOSE_MIXED_LEGACY_PATH = SECTION46_MOOSE_MIXED_CSV
SECTION46_MOOSE_MMS_CSV = "moose/moose_mms3d_dirichlet_csv_out_nodal_vals_0002.csv"
SECTION46_MOOSE_MMS_LEGACY_PATH = r"D:\\博士\\research\\Green_function\\code\\moose\\moose_mms3d_dirichlet_csv_out_nodal_vals_0002.csv"


def _s46_yukawa(r, kappa=SECTION46_KAPPA):
    r = torch.clamp(r, min=1.0e-14)
    return torch.exp(-float(kappa) * r) / (4.0 * math.pi * r)


def _s46_yukawa_normal_derivative(diff, normal, kappa=SECTION46_KAPPA):
    """Return n_x dot grad_x Phi_kappa(|x-xi|)."""
    radius = torch.clamp(torch.linalg.vector_norm(diff, dim=-1), min=1.0e-14)
    factor = -torch.exp(-float(kappa) * radius) * (1.0 + float(kappa) * radius)
    factor = factor / (4.0 * math.pi * radius**3)
    return factor * torch.sum(diff * normal, dim=-1)


def _s46_exterior_cells(q=SECTION46_Q, K=SECTION46_K):
    values = torch.arange(-int(K), int(q) + int(K), device=DEVICE, dtype=torch.long)
    mx, my, mz = torch.meshgrid(values, values, values, indexing="ij")
    cells = torch.stack([mx.reshape(-1), my.reshape(-1), mz.reshape(-1)], dim=1)
    inside = torch.all((cells >= 0) & (cells < int(q)), dim=1)
    return cells[~inside]


def _s46_images(sources, lengths, q=SECTION46_Q, K=SECTION46_K):
    """Current Section 3 image rule, vectorized for a batch of 3D sources."""
    lengths_t = torch.as_tensor(lengths, device=sources.device, dtype=sources.dtype)
    source_hat = sources / lengths_t
    refined = int(q) * source_hat
    source_cell = torch.floor(refined).to(torch.long).clamp(0, int(q) - 1)
    theta = refined - source_cell.to(refined.dtype)
    exterior = _s46_exterior_cells(q, K)
    delta = exterior[None] - source_cell[:, None]
    even = torch.remainder(delta, 2) == 0
    image_refined = torch.where(
        even,
        exterior[None].to(sources.dtype) + theta[:, None],
        exterior[None].to(sources.dtype) + 1.0 - theta[:, None],
    )
    return image_refined / float(q) * lengths_t, source_cell


def _s46_tau_signs(lengths, q=SECTION46_Q, K=SECTION46_K):
    """Affine shifts and signs for the only q=1 source cell."""
    if int(q) != 1:
        raise ValueError("Section 4.6 keeps the original q=1 configuration.")
    exterior = _s46_exterior_cells(q, K)
    source_cell = torch.zeros((1, 3), device=DEVICE, dtype=torch.long)
    delta = exterior - source_cell
    even = torch.remainder(delta, 2) == 0
    signs = torch.where(even, 1.0, -1.0).to(DTYPE)
    tau = torch.where(
        even,
        (exterior - source_cell).to(DTYPE) / float(q),
        (exterior + source_cell + 1).to(DTYPE) / float(q),
    )
    lengths_t = torch.as_tensor(lengths, device=DEVICE, dtype=DTYPE)
    return tau * lengths_t, signs


def _s46_face(axis, side, lengths, n_side=SECTION46_FACE_SIDE):
    axes = []
    for direction, length in enumerate(lengths):
        if direction == int(axis):
            axes.append(torch.tensor([float(side) * float(length)], device=DEVICE, dtype=DTYPE))
        else:
            axes.append(
                (torch.arange(int(n_side), device=DEVICE, dtype=DTYPE) + 0.5)
                * float(length) / int(n_side)
            )
    gx, gy, gz = torch.meshgrid(*axes, indexing="ij")
    points = torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], dim=1)
    normal = torch.zeros_like(points)
    normal[:, int(axis)] = -1.0 if int(side) == 0 else 1.0
    return points, normal


def _s46_boundary_operator(mode, lengths, n_side=SECTION46_FACE_SIDE):
    points, normals, kinds = [], [], []
    for axis in range(3):
        for side in (0, 1):
            face_points, face_normals = _s46_face(axis, side, lengths, n_side)
            is_dirichlet = mode == "dirichlet" or (mode == "mixed" and axis == 2 and side == 0)
            points.append(face_points)
            normals.append(face_normals)
            kinds.append(
                torch.zeros(face_points.shape[0], device=DEVICE, dtype=torch.long)
                if is_dirichlet
                else torch.ones(face_points.shape[0], device=DEVICE, dtype=torch.long)
            )
    points = torch.cat(points)
    normals = torch.cat(normals)
    kinds = torch.cat(kinds)
    weights = torch.ones(points.shape[0], device=DEVICE, dtype=DTYPE)
    if mode == "mixed":
        n_dirichlet = int(torch.sum(kinds == 0).item())
        n_neumann = int(torch.sum(kinds == 1).item())
        weights[kinds == 0] = math.sqrt(n_neumann / max(n_dirichlet, 1))
    return {
        "mode": str(mode),
        "points": points,
        "normals": normals,
        "kinds": kinds,
        "weights": weights,
    }


def _s46_source_grid(lengths, shape, offset=0.5):
    axes = [
        (torch.arange(int(count), device=DEVICE, dtype=DTYPE) + float(offset))
        * float(length) / int(count)
        for length, count in zip(lengths, shape)
    ]
    gx, gy, gz = torch.meshgrid(*axes, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], dim=1)


def _s46_basis_rhs(sources, boundary, lengths, q=SECTION46_Q, K=SECTION46_K):
    images, _ = _s46_images(sources, lengths, q=q, K=K)
    points = boundary["points"]
    normals = boundary["normals"]
    kinds = boundary["kinds"]
    weights = boundary["weights"]
    n_sources = int(sources.shape[0])
    n_boundary = int(points.shape[0])

    source_diff = points[None] - sources[:, None]
    source_value = _s46_yukawa(torch.linalg.vector_norm(source_diff, dim=-1))
    source_normal = _s46_yukawa_normal_derivative(
        source_diff, normals[None].expand(n_sources, -1, -1)
    )
    source_trace = torch.where(kinds[None] == 0, source_value, source_normal)

    image_blocks = []
    for j0 in range(0, images.shape[1], int(SECTION46_IMAGE_CHUNK)):
        j1 = min(j0 + int(SECTION46_IMAGE_CHUNK), images.shape[1])
        diff = points[None, :, None] - images[:, None, j0:j1]
        image_value = _s46_yukawa(torch.linalg.vector_norm(diff, dim=-1))
        image_normal = _s46_yukawa_normal_derivative(
            diff,
            normals[None, :, None].expand(n_sources, -1, j1 - j0, -1),
        )
        image_blocks.append(
            torch.where(kinds[None, :, None] == 0, image_value, image_normal)
        )
    matrix = torch.cat(image_blocks, dim=2)
    matrix = matrix * weights[None, :, None]
    rhs = -source_trace * weights[None]
    return matrix.reshape(n_sources * n_boundary, -1), rhs.reshape(-1, 1)


def _s46_mfs_rebasis(calibration_matrix, rcond=SECTION46_RCOND):
    """Sampled trace QR followed by MFS-SVD; retained span is unchanged."""
    column_norm = torch.linalg.vector_norm(calibration_matrix, dim=0)
    column_safe = torch.where(column_norm > 0.0, column_norm, torch.ones_like(column_norm))
    scaled = calibration_matrix / column_safe
    _, triangular = torch.linalg.qr(scaled, mode="reduced")
    left, singular, right_h = torch.linalg.svd(triangular, full_matrices=False)
    keep = singular > float(rcond) * singular[0]
    rank = int(torch.sum(keep).item())
    if rank == 0:
        raise RuntimeError("Section 4.6 MFS-SVD calibration has zero effective rank.")
    transform = (
        right_h[:rank].T / singular[:rank][None]
    ) / column_safe[:, None]
    raw_condition = float((singular[0] / singular[rank - 1]).item())
    return transform, rank, raw_condition


def _s46_fit_green(
    mode,
    lengths,
    source_shape=SECTION46_SOURCE_SHAPE,
    face_side=SECTION46_FACE_SIDE,
):
    boundary = _s46_boundary_operator(mode, lengths, n_side=int(face_side))
    sources = _s46_source_grid(lengths, source_shape, offset=0.5)
    n_calibration = min(int(SECTION46_CALIBRATION_SOURCES), int(sources.shape[0]))
    calibration_index = torch.linspace(
        0, sources.shape[0] - 1, n_calibration, device=DEVICE
    ).round().to(torch.long).unique(sorted=True)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    calibration_matrix, _ = _s46_basis_rhs(
        sources.index_select(0, calibration_index), boundary, lengths
    )
    transform, calibration_rank, raw_condition = _s46_mfs_rebasis(calibration_matrix)
    del calibration_matrix

    reduced_augmented = None
    for i0 in range(0, sources.shape[0], int(SECTION46_SOURCE_BATCH)):
        matrix, rhs = _s46_basis_rhs(
            sources[i0:i0 + int(SECTION46_SOURCE_BATCH)], boundary, lengths
        )
        reduced = matrix @ transform
        augmented = torch.cat([reduced, rhs], dim=1)
        if reduced_augmented is not None:
            augmented = torch.cat([reduced_augmented, augmented], dim=0)
        _, reduced_augmented = torch.linalg.qr(augmented, mode="reduced")
        del matrix, rhs, reduced, augmented

    reduced_columns = int(transform.shape[1])
    reduced_matrix = reduced_augmented[:reduced_columns, :reduced_columns]
    reduced_rhs = reduced_augmented[:reduced_columns, reduced_columns:]
    left, singular, right_h = torch.linalg.svd(reduced_matrix, full_matrices=False)
    keep = singular > float(SECTION46_RCOND) * singular[0]
    effective_rank = int(torch.sum(keep).item())
    coefficient_rebased = right_h[:effective_rank].T @ (
        (left[:, :effective_rank].T @ reduced_rhs) / singular[:effective_rank, None]
    )
    alpha = transform @ coefficient_rebased
    rebased_condition = float((singular[0] / singular[effective_rank - 1]).item())

    numerator2 = torch.zeros((), device=DEVICE, dtype=DTYPE)
    denominator2 = torch.zeros((), device=DEVICE, dtype=DTYPE)
    for i0 in range(0, sources.shape[0], int(SECTION46_SOURCE_BATCH)):
        matrix, rhs = _s46_basis_rhs(
            sources[i0:i0 + int(SECTION46_SOURCE_BATCH)], boundary, lengths
        )
        residual = matrix @ alpha - rhs
        numerator2 += torch.sum(residual * residual)
        denominator2 += torch.sum(rhs * rhs)
        del matrix, rhs, residual
    epsilon_T = float(torch.sqrt(numerator2 / torch.clamp(denominator2, min=1.0e-300)).item())
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    train_time = time.perf_counter() - start

    validation_sources = _s46_source_grid(lengths, (4, 4, 3), offset=0.27)
    val_matrix, val_rhs = _s46_basis_rhs(validation_sources, boundary, lengths)
    val_residual = val_matrix @ alpha - val_rhs
    validation_epsilon_T = float(
        torch.linalg.vector_norm(val_residual)
        / torch.clamp(torch.linalg.vector_norm(val_rhs), min=1.0e-300)
    )
    max_boundary_residual = float(torch.max(torch.abs(val_residual)).item())
    del val_matrix, val_rhs, val_residual
    return {
        "mode": str(mode),
        "q": int(SECTION46_Q),
        "K": int(SECTION46_K),
        "alpha": alpha[:, 0].detach(),
        "N_qK": int(alpha.shape[0]),
        "n_columns": int(alpha.shape[0]),
        "uses_alpha0": False,
        "solver": "gpu_box_mfs_svd_arnoldi_tsqr",
        "calibration_rank": int(calibration_rank),
        "effective_rank": int(effective_rank),
        "raw_effective_condition": raw_condition,
        "rebased_effective_condition": rebased_condition,
        "epsilon_T": epsilon_T,
        "validation_epsilon_T": validation_epsilon_T,
        "max_boundary_residual": max_boundary_residual,
        "train_time_s": float(train_time),
        "boundary": boundary,
    }


def _s46_cell_grid(lengths, grid):
    nx, ny, nz = map(int, grid)
    lx, ly, lz = map(float, lengths)
    x = (torch.arange(nx, device=DEVICE, dtype=DTYPE) + 0.5) * lx / nx
    y = (torch.arange(ny, device=DEVICE, dtype=DTYPE) + 0.5) * ly / ny
    z = (torch.arange(nz, device=DEVICE, dtype=DTYPE) + 0.5) * lz / nz
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    return x, y, z, xx, yy, zz


def _s46_virtual_3d(field, signs, padded_shape):
    """Legacy 2Nx x 2Ny x 4Nz cell-centred routing used by the MOOSE study."""
    if field.ndim == 3:
        field = field[None]
    batch, nz, ny, nx = field.shape
    pz, py, px = map(int, padded_shape)
    if px < 2 * nx or py < 2 * ny or pz < 2 * nz:
        raise ValueError("The padded grid is too small for linear convolution.")
    output = torch.zeros((batch, pz, py, px), device=field.device, dtype=field.dtype)
    block = field
    if int(signs[0]) < 0:
        block = torch.flip(block, dims=(-1,))
    if int(signs[1]) < 0:
        block = torch.flip(block, dims=(-2,))
    if int(signs[2]) < 0:
        block = torch.flip(block, dims=(-3,))
    sx = slice(0, nx) if int(signs[0]) > 0 else slice(px - nx, px)
    sy = slice(0, ny) if int(signs[1]) > 0 else slice(py - ny, py)
    sz = slice(0, nz) if int(signs[2]) > 0 else slice(pz - nz, pz)
    output[:, sz, sy, sx] = block
    return output

def _s46_virtual_2d(field, signs):
    if field.ndim == 2:
        field = field[None]
    batch, ny, nx = field.shape
    output = torch.zeros((batch, 2 * ny, 2 * nx), device=field.device, dtype=field.dtype)
    block = field
    if int(signs[0]) < 0:
        block = torch.flip(block, dims=(-1,))
    if int(signs[1]) < 0:
        block = torch.flip(block, dims=(-2,))
    sx = slice(0, nx) if int(signs[0]) > 0 else slice(nx, 2 * nx)
    sy = slice(0, ny) if int(signs[1]) > 0 else slice(ny, 2 * ny)
    output[:, sy, sx] = block
    return output


def _s46_self_average(cell_volume, kappa=SECTION46_KAPPA):
    """Unchanged equivalent-sphere self term from the original MOOSE study."""
    radius = (3.0 * float(cell_volume) / (4.0 * math.pi)) ** (1.0 / 3.0)
    return (
        (1.0 / (4.0 * math.pi))
        * (3.0 / (2.0 * radius))
        * math.exp(-float(kappa) * radius)
    )


def _s46_merged_plan(model, lengths, grid, top_flux=False, z_padding_factor=2):
    if int(model["q"]) != 1:
        raise ValueError("Section 4.6 retains its existing q=1 configuration.")
    nx, ny, nz = map(int, grid)
    K = int(model["K"])
    spacing = tuple(float(L) / n for L, n in zip(lengths, grid))
    sx, sy, sz = K * nx, K * ny, K * nz
    px, py = 2 * (nx + sx), 2 * (ny + sy)
    pz = max(2 * (nz + sz), int(z_padding_factor) * nz)
    itemsize = 8 if DTYPE == torch.float64 else 4
    real_bytes = px * py * pz * itemsize
    complex_bytes = (px // 2 + 1) * py * pz * 2 * itemsize
    estimate = 4 * real_bytes + 4 * complex_bytes
    budget = int(0.65 * _merged_available_bytes(DEVICE))
    if estimate > budget:
        raise MemoryError(f"3D all-image FFT estimated peak {estimate/1024**3:.2f} GiB exceeds budget {budget/1024**3:.2f} GiB.")
    tick = time.perf_counter()
    axes = []
    for count, step in zip((px, py, pz), spacing):
        a = torch.arange(count, device=DEVICE, dtype=DTYPE)
        axes.append(torch.where(a < count // 2, a, a - count) * step)
    # Top sources are on integer z nodes, targets on cell centers. Keep this
    # half-cell shift in the kernel rather than interpolating boundary sources.
    if top_flux:
        axes[2] = axes[2] + 0.5 * spacing[2]
    kernel = _s46_yukawa(torch.sqrt(
        axes[2][:, None, None]**2 + axes[1][None, :, None]**2 + axes[0][None, None, :]**2
    ))
    if not top_flux:
        kernel[0, 0, 0] = _s46_self_average(math.prod(spacing))
    kernel_hat = torch.fft.rfftn(kernel)
    del kernel, axes
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return {"backend": "all-images-merged-v1", "grid": (nx, ny, nz),
            "padded_shape": (pz, py, px), "shift": (sx, sy, sz),
            "spacing": spacing, "z_padding_factor": int(z_padding_factor),
            "kernel_hat": kernel_hat, "image_cells": _s46_exterior_cells(1, K),
            "alpha": model["alpha"], "top_flux": bool(top_flux),
            "estimated_peak_bytes": estimate, "build_time_s": time.perf_counter() - tick}

def _s46_build_volume_plan(model, lengths, grid, z_padding_factor=2):
    return _s46_merged_plan(model, lengths, grid, z_padding_factor=z_padding_factor)


@torch.inference_mode()
def _s46_apply_volume_plan(plan, source):
    if source.ndim == 3:
        source = source[None]
    nx, ny, nz = plan["grid"]
    sx, sy, sz = plan["shift"]
    pz, py, px = plan["padded_shape"]
    zz, yy, xx = torch.meshgrid(
        torch.arange(nz, device=DEVICE), torch.arange(ny, device=DEVICE),
        torch.arange(nx, device=DEVICE), indexing="ij"
    )
    outputs = []
    n_t = torch.tensor((nx, ny, nz), device=DEVICE)
    shift_t = torch.tensor((sx, sy, sz), device=DEVICE)
    coordinates = torch.stack((xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)))
    for f in source:
        rho = f.new_zeros((pz, py, px))
        rho[sz:sz+nz, sy:sy+ny, sx:sx+nx] = f
        for j0 in range(0, len(plan["image_cells"]), 8):
            m = plan["image_cells"][j0:j0+8]
            index = (m * n_t + shift_t)[:, :, None] + torch.where(
                (m % 2 == 0)[:, :, None], coordinates[None],
                n_t[None, :, None] - 1 - coordinates[None],
            )
            dest = index[:, 2] * py * px + index[:, 1] * px + index[:, 0]
            charge = plan["alpha"][j0:j0+8, None] * f.reshape(1, -1)
            rho.reshape(-1).scatter_add_(0, dest.reshape(-1), charge.reshape(-1))
        spectrum = torch.fft.rfftn(rho)
        spectrum.mul_(plan["kernel_hat"])
        potential = torch.fft.irfftn(spectrum, s=(pz, py, px))
        outputs.append(potential[sz:sz+nz, sy:sy+ny, sx:sx+nx].contiguous() * math.prod(plan["spacing"]))
    return torch.stack(outputs)


@torch.inference_mode()
def _s46_top_flux_field(model, lengths, grid, flux):
    plan = _s46_merged_plan(model, lengths, grid, top_flux=True)
    nx, ny, nz = plan["grid"]
    sx, sy, sz = plan["shift"]
    pz, py, px = plan["padded_shape"]
    yy, xx = torch.meshgrid(torch.arange(ny, device=DEVICE), torch.arange(nx, device=DEVICE), indexing="ij")
    rho = torch.zeros((pz, py, px), device=DEVICE, dtype=DTYPE)
    rho[sz+nz, sy:sy+ny, sx:sx+nx] = float(flux)
    for j0 in range(0, len(plan["image_cells"]), 8):
        m = plan["image_cells"][j0:j0+8]
        ix = m[:, 0, None] * nx + sx + torch.where(
            m[:, 0, None] % 2 == 0, xx.reshape(1, -1), nx - 1 - xx.reshape(1, -1))
        iy = m[:, 1, None] * ny + sy + torch.where(
            m[:, 1, None] % 2 == 0, yy.reshape(1, -1), ny - 1 - yy.reshape(1, -1))
        iz = (m[:, 2, None] + (m[:, 2, None] % 2 == 0)) * nz + sz
        dest = iz * py * px + iy * px + ix
        charge = (plan["alpha"][j0:j0+8, None] * float(flux)).expand_as(dest)
        rho.reshape(-1).scatter_add_(0, dest.reshape(-1), charge.reshape(-1))
    spectrum = torch.fft.rfftn(rho)
    spectrum.mul_(plan["kernel_hat"])
    field = torch.fft.irfftn(spectrum, s=(pz, py, px))
    dx, dy, _ = plan["spacing"]
    return field[sz:sz+nz, sy:sy+ny, sx:sx+nx].contiguous() * (dx * dy)


def _s46_case1_exact_reference(grid, lengths, body_force, top_flux, kappa=SECTION46_KAPPA):
    """Case-1 analytical reference, matching the original mechanics code exactly."""
    nx, ny, nz = map(int, grid)
    _, _, length_z = map(float, lengths)
    kappa = float(kappa)
    dz = length_z / nz
    z_cell = (torch.arange(nz, device=DEVICE, dtype=DTYPE) + 0.5) * dz
    coefficient_a = -float(body_force) / (kappa * kappa)
    coefficient_b = (
        float(top_flux)
        - coefficient_a * kappa * math.sinh(kappa * length_z)
    ) / (kappa * math.cosh(kappa * length_z))
    exact_z = (
        coefficient_a * torch.cosh(kappa * z_cell)
        + coefficient_b * torch.sinh(kappa * z_cell)
        + float(body_force) / (kappa * kappa)
    )
    return exact_z[:, None, None].expand(nz, ny, nx)


def _s46_mms_exact_rhs(x, y, z, lengths, kappa=SECTION46_KAPPA):
    lx, ly, lz = map(float, lengths)
    ax, ay, az = math.pi / lx, math.pi / ly, math.pi / lz
    sx, sy, sz = torch.sin(ax * x), torch.sin(ay * y), torch.sin(az * z)
    cx, cy, cz = torch.cos(ax * x), torch.cos(ay * y), torch.cos(az * z)
    centre = (0.30 * lx, 0.40 * ly, 0.60 * lz)
    sigma = 1.2
    dx, dy, dz = x - centre[0], y - centre[1], z - centre[2]
    radius2 = dx * dx + dy * dy + dz * dz
    gaussian = torch.exp(-radius2 / (2.0 * sigma * sigma))
    exact = sx * sy * sz * gaussian
    base = (
        ax * ax + ay * ay + az * az + float(kappa) ** 2
        + 3.0 / sigma**2 - radius2 / sigma**4
    )
    cross = (
        2.0 * ax * cx * sy * sz * dx / sigma**2
        + 2.0 * ay * sx * cy * sz * dy / sigma**2
        + 2.0 * az * sx * sy * cz * dz / sigma**2
    )
    rhs = gaussian * (sx * sy * sz * base + cross)
    return exact, rhs


def _s46_relative_l2(prediction, reference):
    return float(
        torch.linalg.vector_norm(prediction - reference)
        / torch.clamp(torch.linalg.vector_norm(reference), min=1.0e-300)
    )



def _s46_resolve_reference_path(requested, legacy_path):
    from pathlib import Path

    requested_path = Path(requested).expanduser() if requested is not None else None
    candidates = []
    if requested_path is not None:
        candidates.extend([requested_path, Path.cwd() / requested_path])
    candidates.append(Path(legacy_path))
    unique = []
    for candidate in candidates:
        resolved = candidate.resolve(strict=False)
        if resolved not in unique:
            unique.append(resolved)
    selected = next((candidate for candidate in unique if candidate.is_file()), None)
    return selected, unique


def _s46_load_moose_cell_reference(grid, moose_csv):
    """Load the mixed-BC MOOSE field already sampled at LGNN cell centres."""
    selected, searched = _s46_resolve_reference_path(
        moose_csv, SECTION46_MOOSE_MIXED_LEGACY_PATH
    )
    if selected is None:
        print("[4.6/MOOSE mixed] CSV not found; analytical validation will continue.")
        print("[4.6/MOOSE mixed] searched: " + "; ".join(map(str, searched)))
        return None, None
    table = pd.read_csv(selected)
    value_column = next(
        (name for name in ("u_truth", "u", "solution", "value") if name in table.columns),
        None,
    )
    if value_column is None:
        raise ValueError(f"Mixed MOOSE CSV {selected} has no recognized solution column.")
    # Case 1 follows the validated MOOSE export convention exactly: the CSV
    # is already flattened in (z, y, x) order and is reshaped without sorting.
    values = table[value_column].to_numpy(dtype=np.float64, copy=True)
    nx, ny, nz = map(int, grid)
    expected = nx * ny * nz
    if values.size != expected:
        raise ValueError(
            f"Mixed MOOSE CSV has {values.size} values; expected {expected} for "
            f"the unchanged {nx}x{ny}x{nz} cell-centred grid."
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("Mixed MOOSE CSV contains non-finite values.")
    field = torch.as_tensor(values.reshape(nz, ny, nx), device=DEVICE, dtype=DTYPE)
    metadata = {
        "path": str(selected),
        "sampling": "cell_centered",
        "value_column": str(value_column),
        "n_values": int(values.size),
    }
    print(f"[4.6/MOOSE mixed] loaded {selected}")
    return field, metadata


def _s46_load_moose_nodal_reference(grid, moose_csv):
    """Map the Hex8 nodal MOOSE MMS field to LGNN cell centres by eight-node averaging."""
    selected, searched = _s46_resolve_reference_path(
        moose_csv, SECTION46_MOOSE_MMS_LEGACY_PATH
    )
    if selected is None:
        print("[4.6/MOOSE MMS] nodal CSV not found; analytical validation will continue.")
        print("[4.6/MOOSE MMS] searched: " + "; ".join(map(str, searched)))
        return None, None
    table = pd.read_csv(selected)
    required = {"x", "y", "z", "u"}
    if not required.issubset(table.columns):
        raise ValueError(f"MMS MOOSE CSV {selected} must contain columns x, y, z, u.")
    x_values = np.unique(np.round(table["x"].to_numpy(dtype=np.float64), 12))
    y_values = np.unique(np.round(table["y"].to_numpy(dtype=np.float64), 12))
    z_values = np.unique(np.round(table["z"].to_numpy(dtype=np.float64), 12))
    x_values.sort()
    y_values.sort()
    z_values.sort()
    nx, ny, nz = map(int, grid)
    expected_shape = (nz + 1, ny + 1, nx + 1)
    nodal = np.full(expected_shape, np.nan, dtype=np.float64)
    ix = np.searchsorted(x_values, np.round(table["x"].to_numpy(dtype=np.float64), 12))
    iy = np.searchsorted(y_values, np.round(table["y"].to_numpy(dtype=np.float64), 12))
    iz = np.searchsorted(z_values, np.round(table["z"].to_numpy(dtype=np.float64), 12))
    if (len(z_values), len(y_values), len(x_values)) != expected_shape:
        raise ValueError(
            f"Unexpected MMS MOOSE nodal shape {(len(z_values), len(y_values), len(x_values))}; "
            f"expected {expected_shape}."
        )
    nodal[iz, iy, ix] = table["u"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(nodal)):
        raise ValueError("MMS MOOSE nodal grid is incomplete or contains non-finite values.")
    cell = 0.125 * (
        nodal[:-1, :-1, :-1]
        + nodal[1:, :-1, :-1]
        + nodal[:-1, 1:, :-1]
        + nodal[:-1, :-1, 1:]
        + nodal[1:, 1:, :-1]
        + nodal[1:, :-1, 1:]
        + nodal[:-1, 1:, 1:]
        + nodal[1:, 1:, 1:]
    )
    field = torch.as_tensor(cell, device=DEVICE, dtype=DTYPE)
    metadata = {
        "path": str(selected),
        "sampling": "Hex8_nodal_to_cell_center",
        "nodal_shape": expected_shape,
        "cell_shape": tuple(cell.shape),
    }
    print(f"[4.6/MOOSE MMS] loaded and mapped {selected}")
    return field, metadata


def _s46_plot_case1_fancy_3d(case_name, prediction, exact, moose, lengths):
    """Plot case 1 as one row: LGNN, analytical truth, and relative error."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    prediction_np = npack(prediction).astype(np.float64)
    exact_np = npack(exact).astype(np.float64)
    nz, ny, nx = prediction_np.shape
    lx, ly, lz = map(float, lengths)
    exact_scale = max(float(np.max(np.abs(exact_np))), 1.0e-30)
    relative_error = np.abs(prediction_np - exact_np) / exact_scale
    rel_l2 = _s46_relative_l2(prediction, exact)

    field_max = max(float(np.max(np.abs(prediction_np))), float(np.max(np.abs(exact_np))))
    field_max = max(field_max, 1.0e-12)
    field_norm = Normalize(vmin=-field_max, vmax=0.0)
    error_max = max(float(np.max(relative_error)), 1.0e-10)
    error_norm = Normalize(vmin=0.0, vmax=error_max)
    x = np.linspace(0.0, lx, nx)
    y = np.linspace(0.0, ly, ny)
    z = np.linspace(0.0, lz, nz)

    def draw_block(axis, field, cmap_name, norm, is_error=False):
        cmap = plt.get_cmap(cmap_name)
        alpha = 0.90 if is_error else 0.85
        xs, ys = np.meshgrid(x, y, indexing="xy")
        axis.plot_surface(
            xs, ys, np.full_like(xs, lz), facecolors=cmap(norm(field[-1])),
            alpha=alpha, shade=False, linewidth=0, antialiased=False,
        )
        axis.plot_surface(
            xs, ys, np.zeros_like(xs), facecolors=cmap(norm(field[0])),
            alpha=alpha, shade=False, linewidth=0, antialiased=False,
        )
        xs, zs = np.meshgrid(x, z, indexing="xy")
        axis.plot_surface(
            xs, np.zeros_like(xs), zs, facecolors=cmap(norm(field[:, 0, :])),
            alpha=alpha, shade=False, linewidth=0, antialiased=False,
        )
        axis.plot_surface(
            xs, np.full_like(xs, ly), zs, facecolors=cmap(norm(field[:, -1, :])),
            alpha=alpha, shade=False, linewidth=0, antialiased=False,
        )
        ys, zs = np.meshgrid(y, z, indexing="xy")
        axis.plot_surface(
            np.zeros_like(ys), ys, zs, facecolors=cmap(norm(field[:, :, 0])),
            alpha=alpha, shade=False, linewidth=0, antialiased=False,
        )
        axis.plot_surface(
            np.full_like(ys, lx), ys, zs, facecolors=cmap(norm(field[:, :, -1])),
            alpha=alpha, shade=False, linewidth=0, antialiased=False,
        )
        edges = (
            ((0, 0, 0), (lx, 0, 0)), ((0, ly, 0), (lx, ly, 0)),
            ((0, 0, lz), (lx, 0, lz)), ((0, ly, lz), (lx, ly, lz)),
            ((0, 0, 0), (0, ly, 0)), ((lx, 0, 0), (lx, ly, 0)),
            ((0, 0, lz), (0, ly, lz)), ((lx, 0, lz), (lx, ly, lz)),
            ((0, 0, 0), (0, 0, lz)), ((lx, 0, 0), (lx, 0, lz)),
            ((0, ly, 0), (0, ly, lz)), ((lx, ly, 0), (lx, ly, lz)),
        )
        for first, second in edges:
            axis.plot3D(*zip(first, second), color="#bbbbbb", lw=0.6, alpha=0.5)
        axis.set_xlim(0.0, lx)
        axis.set_ylim(0.0, ly)
        axis.set_zlim(0.0, lz)
        axis.set_box_aspect((lx, ly, lz))
        axis.view_init(elev=28, azim=130)
        axis.axis("off")

    fig = plt.figure(figsize=(18, 5.8), facecolor="white")
    axes = [fig.add_subplot(1, 3, index + 1, projection="3d") for index in range(3)]
    draw_block(axes[0], prediction_np, "RdYlBu_r", field_norm)
    axes[0].set_title("LGNN Result", fontsize=16, pad=-2)
    draw_block(axes[1], exact_np, "RdYlBu_r", field_norm)
    axes[1].set_title("Analytical Truth", fontsize=16, pad=-2)
    draw_block(axes[2], relative_error, "magma", error_norm, is_error=True)
    axes[2].set_title(f"Relative L2 Error = {rel_l2:.2e}", fontsize=15, pad=-2)

    field_axis = fig.add_axes([0.18, 0.075, 0.28, 0.022])
    field_scalar = ScalarMappable(cmap="RdYlBu_r", norm=field_norm)
    field_scalar.set_array([])
    field_bar = fig.colorbar(
        field_scalar,
        cax=field_axis,
        orientation="horizontal",
        ticks=[-field_max, -field_max / 2.0, 0.0],
    )
    field_bar.ax.set_xticklabels([f"{-field_max:.1f}", f"{-field_max / 2.0:.1f}", "0 (m)"])
    field_bar.set_label("Displacement u")
    field_bar.outline.set_visible(False)
    error_axis = fig.add_axes([0.71, 0.075, 0.16, 0.022])
    error_scalar = ScalarMappable(cmap="magma", norm=error_norm)
    error_scalar.set_array([])
    error_bar = fig.colorbar(error_scalar, cax=error_axis, orientation="horizontal", format="%.1e")
    error_bar.set_label("Pointwise Relative Error")
    error_bar.outline.set_visible(False)
    fig.subplots_adjust(
        left=0.03, right=0.97, top=0.95, bottom=0.20, wspace=0.04
    )

    output_path = (
        Path.cwd() / SECTION46_FIGURE_SUBDIR / SECTION46_CASE1_FIGURE_FILENAME
    ).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_path,
        dpi=int(SECTION46_FIGURE_DPI),
        bbox_inches="tight",
        facecolor="white",
    )
    print(f"[4.6/case1] saved 3-panel figure ({SECTION46_FIGURE_DPI} dpi): {output_path}")
    plt.show()
    figure_data = {
        "reference_definition": "case1_1d_screened_poisson_exact",
        "LGNN_rel_l2": float(rel_l2),
        "LGNN_boundary_faces": {
            "z_min": prediction_np[0].copy(), "z_max": prediction_np[-1].copy(),
            "y_min": prediction_np[:, 0, :].copy(), "y_max": prediction_np[:, -1, :].copy(),
            "x_min": prediction_np[:, :, 0].copy(), "x_max": prediction_np[:, :, -1].copy(),
        },
        "analytical_boundary_faces": {
            "z_min": exact_np[0].copy(), "z_max": exact_np[-1].copy(),
            "y_min": exact_np[:, 0, :].copy(), "y_max": exact_np[:, -1, :].copy(),
            "x_min": exact_np[:, :, 0].copy(), "x_max": exact_np[:, :, -1].copy(),
        },
    }
    return fig, figure_data, output_path


def _s46_plot_case_3d(case_name, prediction, exact, moose, lengths):
    """Render case 2 with orthogonal solution surfaces on genuine 3D axes."""
    if case_name.endswith("mixed_DN"):
        return _s46_plot_case1_fancy_3d(case_name, prediction, exact, moose, lengths)
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    prediction_np = npack(prediction).astype(np.float64)
    exact_np = npack(exact).astype(np.float64)
    moose_np = None if moose is None else npack(moose).astype(np.float64)
    nz, ny, nx = prediction_np.shape
    lx, ly, lz = map(float, lengths)
    x_grid = (np.arange(nx) + 0.5) * lx / nx
    y_grid = (np.arange(ny) + 0.5) * ly / ny
    z_grid = (np.arange(nz) + 0.5) * lz / nz
    peak_z, peak_y, peak_x = np.unravel_index(
        np.nanargmax(np.abs(exact_np)), exact_np.shape
    )
    if case_name.endswith("mixed_DN"):
        z_index, y_index, x_index = int(peak_z), ny // 2, nx // 2
    else:
        z_index, y_index, x_index = int(peak_z), int(peak_y), int(peak_x)
    exact_scale = max(float(np.max(np.abs(exact_np))), 1.0e-14)
    lgnn_error = np.abs(prediction_np - exact_np) / exact_scale
    moose_error = None if moose_np is None else np.abs(moose_np - exact_np) / exact_scale
    rel_l2_lgnn = _s46_relative_l2(prediction, exact)
    rel_l2_moose = np.nan if moose is None else _s46_relative_l2(moose, exact)

    field_arrays = [prediction_np, exact_np] + ([] if moose_np is None else [moose_np])
    field_min = min(float(np.nanmin(value)) for value in field_arrays)
    field_max = max(float(np.nanmax(value)) for value in field_arrays)
    if abs(field_max - field_min) < 1.0e-14:
        field_min -= 1.0
        field_max += 1.0
    error_arrays = [lgnn_error] + ([] if moose_error is None else [moose_error])
    finite_error = np.concatenate([value[np.isfinite(value)].reshape(-1) for value in error_arrays])
    error_max = max(float(np.percentile(finite_error, 99.5)), 1.0e-12)
    field_norm = Normalize(vmin=field_min, vmax=field_max)
    error_norm = Normalize(vmin=0.0, vmax=error_max)

    def draw_box(axis):
        edges = (
            ((0, 0, 0), (lx, 0, 0)), ((0, ly, 0), (lx, ly, 0)),
            ((0, 0, lz), (lx, 0, lz)), ((0, ly, lz), (lx, ly, lz)),
            ((0, 0, 0), (0, ly, 0)), ((lx, 0, 0), (lx, ly, 0)),
            ((0, 0, lz), (0, ly, lz)), ((lx, 0, lz), (lx, ly, lz)),
            ((0, 0, 0), (0, 0, lz)), ((lx, 0, 0), (lx, 0, lz)),
            ((0, ly, 0), (0, ly, lz)), ((lx, ly, 0), (lx, ly, lz)),
        )
        for first, second in edges:
            axis.plot3D(*zip(first, second), color="#777777", lw=0.65, alpha=0.65)

    def style_axis(axis):
        axis.set_xlim(0.0, lx)
        axis.set_ylim(0.0, ly)
        axis.set_zlim(0.0, lz)
        axis.set_box_aspect((lx, ly, lz))
        axis.view_init(elev=24, azim=132)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_zlabel("z")
        axis.grid(False)

    def draw_orthogonal_surfaces(axis, field, cmap_name, norm):
        cmap = plt.get_cmap(cmap_name)
        x_surface, y_surface = np.meshgrid(x_grid, y_grid, indexing="xy")
        axis.plot_surface(
            x_surface,
            y_surface,
            np.full_like(x_surface, z_grid[z_index]),
            facecolors=cmap(norm(field[z_index])),
            shade=False,
            linewidth=0,
            antialiased=False,
            alpha=0.96,
        )
        x_surface, z_surface = np.meshgrid(x_grid, z_grid, indexing="xy")
        axis.plot_surface(
            x_surface,
            np.full_like(x_surface, y_grid[y_index]),
            z_surface,
            facecolors=cmap(norm(field[:, y_index, :])),
            shade=False,
            linewidth=0,
            antialiased=False,
            alpha=0.96,
        )
        y_surface, z_surface = np.meshgrid(y_grid, z_grid, indexing="xy")
        axis.plot_surface(
            np.full_like(y_surface, x_grid[x_index]),
            y_surface,
            z_surface,
            facecolors=cmap(norm(field[:, :, x_index])),
            shade=False,
            linewidth=0,
            antialiased=False,
            alpha=0.96,
        )
        draw_box(axis)
        style_axis(axis)

    def missing_panel(axis, title):
        draw_box(axis)
        style_axis(axis)
        axis.text2D(0.5, 0.5, "MOOSE CSV not found", transform=axis.transAxes, ha="center")
        axis.set_title(title, fontsize=14)

    fig = plt.figure(figsize=(18, 12))
    panels = [fig.add_subplot(2, 3, index + 1, projection="3d") for index in range(6)]
    draw_orthogonal_surfaces(panels[0], prediction_np, "RdYlBu_r", field_norm)
    panels[0].set_title("LGNN", fontsize=15, pad=8)
    draw_orthogonal_surfaces(panels[1], exact_np, "RdYlBu_r", field_norm)
    panels[1].set_title("Analytical Truth", fontsize=15, pad=8)
    draw_orthogonal_surfaces(panels[2], lgnn_error, "magma", error_norm)
    panels[2].set_title(f"LGNN Rel L2 = {rel_l2_lgnn:.2e}", fontsize=14, pad=8)
    if moose_np is None:
        missing_panel(panels[3], "MOOSE")
        draw_orthogonal_surfaces(panels[4], exact_np, "RdYlBu_r", field_norm)
        panels[4].set_title("Analytical Truth", fontsize=15, pad=8)
        missing_panel(panels[5], "MOOSE Error")
    else:
        draw_orthogonal_surfaces(panels[3], moose_np, "RdYlBu_r", field_norm)
        panels[3].set_title("MOOSE", fontsize=15, pad=8)
        draw_orthogonal_surfaces(panels[4], exact_np, "RdYlBu_r", field_norm)
        panels[4].set_title("Analytical Truth", fontsize=15, pad=8)
        draw_orthogonal_surfaces(panels[5], moose_error, "magma", error_norm)
        panels[5].set_title(f"MOOSE Rel L2 = {rel_l2_moose:.2e}", fontsize=14, pad=8)

    field_scalar = ScalarMappable(norm=field_norm, cmap="RdYlBu_r")
    error_scalar = ScalarMappable(norm=error_norm, cmap="magma")
    field_scalar.set_array([])
    error_scalar.set_array([])
    fig.subplots_adjust(
        left=0.02, right=0.98, top=0.90, bottom=0.15, wspace=0.08, hspace=0.18
    )
    field_axis = fig.add_axes([0.17, 0.065, 0.30, 0.020])
    error_axis = fig.add_axes([0.57, 0.065, 0.30, 0.020])
    field_bar = fig.colorbar(field_scalar, cax=field_axis, orientation="horizontal")
    field_bar.set_label("Solution u")
    error_bar = fig.colorbar(error_scalar, cax=error_axis, orientation="horizontal")
    error_bar.set_label("Pointwise error / max|u_exact|")
    display_title = (
        "3D Screened-Poisson: Mixed Dirichlet-Neumann"
        if case_name.endswith("mixed_DN")
        else "3D Screened-Poisson: Dirichlet Gaussian MMS"
    )
    fig.suptitle(display_title, fontsize=18, y=0.97)
    output_path = (
        Path.cwd() / SECTION46_FIGURE_SUBDIR / f"section46_{case_name}.png"
    ).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_path,
        dpi=int(SECTION46_FIGURE_DPI),
        bbox_inches="tight",
        facecolor="white",
    )
    print(f"[4.6] saved 3D figure ({SECTION46_FIGURE_DPI} dpi): {output_path}")
    plt.show()

    figure_data = {
        "cut_indices_zyx": (int(z_index), int(y_index), int(x_index)),
        "cut_coordinates_xyz": (
            float(x_grid[x_index]), float(y_grid[y_index]), float(z_grid[z_index])
        ),
        "x_grid": x_grid,
        "y_grid": y_grid,
        "z_grid": z_grid,
        "LGNN_xy": prediction_np[z_index].copy(),
        "LGNN_xz": prediction_np[:, y_index, :].copy(),
        "LGNN_yz": prediction_np[:, :, x_index].copy(),
        "analytical_xy": exact_np[z_index].copy(),
        "analytical_xz": exact_np[:, y_index, :].copy(),
        "analytical_yz": exact_np[:, :, x_index].copy(),
    }
    if moose_np is not None:
        figure_data.update(
            {
                "MOOSE_xy": moose_np[z_index].copy(),
                "MOOSE_xz": moose_np[:, y_index, :].copy(),
                "MOOSE_yz": moose_np[:, :, x_index].copy(),
            }
        )
    print(
        f"Section 4.6 3D figure data: {case_name}, "
        f"cuts at x={x_grid[x_index]:.4f}, y={y_grid[y_index]:.4f}, z={z_grid[z_index]:.4f}"
    )
    return fig, figure_data, output_path

def run_section_46_mechanics_extension(
    grid=SECTION46_GRID,
    source_shape=SECTION46_SOURCE_SHAPE,
    face_side=SECTION46_FACE_SIDE,
    moose_mixed_csv=SECTION46_MOOSE_MIXED_CSV,
    moose_mms_csv=SECTION46_MOOSE_MMS_CSV,
):
    if DEVICE.type != "cuda":
        raise RuntimeError("Section 4.6 is configured for the GPU MFS-SVD/FFT path.")
    if tuple(map(int, grid)) != tuple(SECTION46_GRID):
        print(f"[4.6 diagnostic] overriding the published grid with {tuple(grid)}")
    lengths = tuple(map(float, SECTION46_LENGTHS))
    figure_dir = (Path.cwd() / SECTION46_FIGURE_SUBDIR).resolve()
    figure_dir.mkdir(parents=True, exist_ok=True)
    print(f"[4.6] VERSION={SECTION46_VERSION}")
    print(f"[4.6] cases={list(SECTION46_CASE_NAMES)}")
    print(f"[4.6] 600-dpi figure directory: {figure_dir}")
    print("[4.6/case1] analytical reference only; MOOSE comparison omitted")
    print(f"[4.6/case1] PNG filename: {SECTION46_CASE1_FIGURE_FILENAME}")
    expected_images = (SECTION46_Q + 2 * SECTION46_K) ** 3 - SECTION46_Q**3
    actual_images = int(_s46_exterior_cells().shape[0])
    if actual_images != expected_images or actual_images != 124:
        raise RuntimeError(
            f"Section 4.6 image count mismatch: actual={actual_images}, expected={expected_images}."
        )
    print(
        f"[4.6] two 3D cases: q={SECTION46_Q}, K={SECTION46_K}, N_qK={actual_images}, "
        f"grid={tuple(grid)}, kappa={SECTION46_KAPPA}, alpha0=omitted"
    )

    models = {
        "3d_screened_poisson_mixed_DN": _s46_fit_green(
            "mixed", lengths, source_shape=source_shape, face_side=int(face_side)
        ),
        "3d_screened_poisson_dirichlet_gaussian_MMS": _s46_fit_green(
            "dirichlet", lengths, source_shape=source_shape, face_side=int(face_side)
        ),
    }
    _, _, z, xx, yy, zz = _s46_cell_grid(lengths, grid)
    rows, figures, details = [], {}, {}

    for case_name, model in models.items():
        is_mixed = case_name.endswith("mixed_DN")
        z_padding_factor = 4 if is_mixed else 2
        plan = _s46_build_volume_plan(
            model, lengths, grid, z_padding_factor=z_padding_factor
        )
        if is_mixed:
            source = torch.full_like(xx, float(SECTION46_BODY_FORCE))
            exact = _s46_case1_exact_reference(
                grid, lengths, SECTION46_BODY_FORCE, SECTION46_TOP_FLUX
            )
            moose, moose_metadata = None, None
        else:
            exact, source = _s46_mms_exact_rhs(xx, yy, zz, lengths)
            moose, moose_metadata = _s46_load_moose_nodal_reference(
                grid, moose_mms_csv
            )

        _ = _s46_apply_volume_plan(plan, source)[0]
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        prediction = _s46_apply_volume_plan(plan, source)[0]
        if is_mixed:
            prediction = prediction + _s46_top_flux_field(
                model, lengths, grid, SECTION46_TOP_FLUX
            )
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        inference_time = time.perf_counter() - start

        lgnn_vs_exact = _s46_relative_l2(prediction, exact)
        moose_vs_exact = np.nan if moose is None else _s46_relative_l2(moose, exact)
        lgnn_vs_moose = np.nan if moose is None else _s46_relative_l2(prediction, moose)
        rows.append(
            {
                "case": case_name,
                "operator": "-Delta + kappa^2",
                "boundary_operator": model["mode"],
                "solver": model["solver"],
                "grid": f"{int(grid[0])}x{int(grid[1])}x{int(grid[2])}",
                "fft_padding": "x".join(map(str, reversed(plan["padded_shape"]))),
                "q": model["q"],
                "K": model["K"],
                "N_qK": model["N_qK"],
                "model_columns": model["n_columns"],
                "uses_alpha0": model["uses_alpha0"],
                "effective_rank": model["effective_rank"],
                "raw_effective_condition": model["raw_effective_condition"],
                "rebased_effective_condition": model["rebased_effective_condition"],
                "epsilon_T": model["epsilon_T"],
                "validation_epsilon_T": model["validation_epsilon_T"],
                "max_boundary_residual": model["max_boundary_residual"],
                "lgnn_rel_l2_vs_analytical": lgnn_vs_exact,
                "moose_rel_l2_vs_analytical": moose_vs_exact,
                "lgnn_rel_l2_vs_moose": lgnn_vs_moose,
                "train_time_s": model["train_time_s"],
                "kernel_build_time_s": plan["build_time_s"],
                "inference_time_s": float(inference_time),
                "moose_reference_path": None if moose_metadata is None else moose_metadata["path"],
            }
        )
        figure, figure_data, figure_path = _s46_plot_case_3d(
            case_name, prediction, exact, moose, lengths
        )
        rows[-1]["figure_path"] = str(figure_path)
        figures[case_name] = figure
        details[case_name] = {
            "model": model,
            "prediction": npack(prediction),
            "analytical": npack(exact),
            "moose": None if moose is None else npack(moose),
            "moose_metadata": moose_metadata,
            "source": npack(source),
            "figure_data": figure_data,
            "figure_path": str(figure_path),
            "invariants": {
                "domain": lengths,
                "grid": tuple(map(int, grid)),
                "kappa": float(SECTION46_KAPPA),
                "q": int(SECTION46_Q),
                "K": int(SECTION46_K),
                "z_padding_factor": int(z_padding_factor),
            },
        }
        del plan, prediction, exact, source
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    print_df("Section 4.6 two-case MOOSE-audited 3D results", df, max_rows=100)
    return df, figures, details

df_46, figs_46, details_46 = run_section_46_mechanics_extension()
