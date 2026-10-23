SECTION43_ENGINE_FEM_LEVELS = tuple(globals().get('SECTION43_ENGINE_FEM_LEVELS', (3, 4, 5, 6, 7)))
SECTION43_ENGINE_FEM_REFERENCE_LEVEL = int(globals().get('SECTION43_ENGINE_FEM_REFERENCE_LEVEL', max(SECTION43_ENGINE_FEM_LEVELS)))
SECTION43_ENGINE_FEM_CONVERGENCE_TOL = float(globals().get('SECTION43_ENGINE_FEM_CONVERGENCE_TOL', 0.002))
SECTION43_ENGINE_REFERENCE_METHOD = 'fdm'
SECTION43_GREEN_FDM_LEVELS = tuple(globals().get('SECTION43_GREEN_FDM_LEVELS', tuple(range(100, 1001, 100))))
SECTION43_FDM_REFERENCE_M = dict(globals().get('SECTION43_FDM_REFERENCE_M', {'heptagon': 600}))
SECTION43_FDM_REFERENCE_M['engine_bracket'] = 500
try:
    from scipy.sparse import coo_matrix as _section43_coo_matrix
    from scipy.sparse.linalg import spsolve as _section43_spsolve
except Exception:
    _section43_coo_matrix = None
    _section43_spsolve = None
_POINT_GREEN_REFERENCE_CACHE = {}

def _polygon_edge_distance_coeffs(vertices):
    """Return inward unit-distance coefficients d_i(x,y)=a_i x+b_i y+c_i for a convex polygon."""
    verts = np.asarray(vertices, dtype=np.float64)
    area2 = np.sum(verts[:, 0] * np.roll(verts[:, 1], -1) - np.roll(verts[:, 0], -1) * verts[:, 1])
    if area2 < 0.0:
        verts = verts[::-1].copy()
    centroid = np.mean(verts, axis=0)
    coeffs = []
    for i in range(len(verts)):
        p0 = verts[i]
        p1 = verts[(i + 1) % len(verts)]
        e = p1 - p0
        length = np.linalg.norm(e)
        if length <= 0.0:
            raise ValueError('Degenerate polygon edge.')
        normal = np.array([-e[1], e[0]], dtype=np.float64) / length
        c = -float(np.dot(normal, p0))
        if float(np.dot(normal, centroid) + c) < 0.0:
            normal = -normal
            c = -c
        coeffs.append([normal[0], normal[1], c])
    return np.asarray(coeffs, dtype=np.float64)

def _polygon_distance_product_mms(domain, X, Y):
    """Manufactured zero-Dirichlet solution u=prod_i d_i and analytic f=-Delta u."""
    coeffs = tpack(_polygon_edge_distance_coeffs(domain.vertices))
    X_t = tpack(X)
    Y_t = tpack(Y)
    a = coeffs[:, 0].view(-1, 1, 1)
    b = coeffs[:, 1].view(-1, 1, 1)
    c = coeffs[:, 2].view(-1, 1, 1)
    d = a * X_t.unsqueeze(0) + b * Y_t.unsqueeze(0) + c
    u = torch.prod(d, dim=0)
    lap_u = torch.zeros_like(u)
    n_edges = d.shape[0]
    for i in range(n_edges):
        for j in range(i + 1, n_edges):
            prod_others = torch.ones_like(u)
            for k in range(n_edges):
                if k != i and k != j:
                    prod_others = prod_others * d[k]
            grad_dot = coeffs[i, 0] * coeffs[j, 0] + coeffs[i, 1] * coeffs[j, 1]
            lap_u = lap_u + 2.0 * grad_dot * prod_others
    f = -lap_u
    return (npack(u), npack(f))

def manufactured_solution(domain, X, Y):
    """Domain-aware manufactured solution for Section 4.4.

    Returns (u_exact, f) for -Delta u = f with zero Dirichlet data on the tested domain.
    The implementation is vectorized with torch tensors on DEVICE and returns NumPy arrays
    because the existing plotting/error code expects NumPy-compatible arrays.
    """
    X_t = tpack(X)
    Y_t = tpack(Y)
    if domain.name == 'square':
        Lx, Ly = (float(domain.L[0]), float(domain.L[1]))
        xhat = (X_t - float(domain.bbox_min[0])) / Lx
        yhat = (Y_t - float(domain.bbox_min[1])) / Ly
        u = torch.sin(math.pi * xhat) * torch.sin(math.pi * yhat)
        f = ((math.pi / Lx) ** 2 + (math.pi / Ly) ** 2) * u
        return (npack(u), npack(f))
    if domain.name == 'circle':
        cx, cy = (float(domain.center[0]), float(domain.center[1]))
        R = float(domain.radius)
        r2 = (X_t - cx) ** 2 + (Y_t - cy) ** 2
        rho2 = r2 / (R * R)
        u = (1.0 - rho2) ** 2
        f = 8.0 / (R * R) - 16.0 * r2 / R ** 4
        return (npack(u), npack(f))
    if domain.name in ('triangle', 'heptagon'):
        return _polygon_distance_product_mms(domain, X, Y)
    raise ValueError(f'Unknown domain for manufactured solution: {domain.name}')

def _cellwise_point_model(domain, q, K, source, boundary):
    source = np.asarray(source, dtype=np.float64).reshape(1, 2)
    source_hat = domain.normalize(source)[0]
    r_cell = np.floor(int(q) * source_hat).astype(np.int64)
    r_cell = np.clip(r_cell, 0, int(q) - 1)
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    basis_start = time.perf_counter()
    B, rhs = build_cell_basis_rhs_torch(source, boundary, domain, q, K, r_cell)
    A = torch.cat([torch.ones_like(rhs), B], dim=1)
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    basis_build_time = time.perf_counter() - basis_start
    diagnostic_start = time.perf_counter()
    raw = raw_matrix_spectrum_diagnostics(A, RANK_TOL)
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    rank_diagnostic_time = time.perf_counter() - diagnostic_start
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    solver_start = time.perf_counter()
    if S_STAR == 'box_mfs_svd_arnoldi':
        solved = solve_box_mfs_svd_arnoldi(A, rhs, domain, boundary, rcond=BOX_MFS_RCOND)
        local_alpha = solved['alpha']
        retained_modes = solved['rank']
        mfs_eff_cond = solved['eff_cond']
        residual = A @ local_alpha - rhs[:, 0]
        point_solver_backend = solved['solver_backend']
        stable_transform = solved['stable_transform']
        stable_beta = solved['stable_beta']
        projected_raw_condition = solved.get('raw_eff_cond', np.nan)
        projection_error = solved.get('box_projection_error', np.nan)
    else:
        local_alpha, retained_modes, mfs_eff_cond, residual = gpu_qr_svd_dense(A, rhs, rcond=GPU_BLOCK_RCOND)
        point_solver_backend = 'gpu_qr_svd'
        stable_transform = None
        stable_beta = None
        projected_raw_condition = np.nan
        projection_error = np.nan
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    solve_time = time.perf_counter() - solver_start
    packing_start = time.perf_counter()
    n_img = count_images_qK(q, K, domain=domain)
    alpha = torch.zeros(1 + q * q * n_img, device=DEVICE, dtype=DTYPE)
    alpha[0] = local_alpha[0]
    block_id = int(r_cell[1] * q + r_cell[0])
    col0 = 1 + block_id * n_img
    alpha[col0:col0 + n_img] = local_alpha[1:]
    model = LGNNModel2D(domain, q, K, alpha, use_a0=True, alpha_mode='cellwise')
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    coefficient_pack_time = time.perf_counter() - packing_start
    algorithm_train_time = basis_build_time + solve_time + coefficient_pack_time
    train_residual = torch.linalg.norm(residual) / torch.clamp(torch.linalg.norm(rhs), min=1e-300)
    return {'model': model, 'rank': int(raw['rank']), 'raw_numerical_rank': int(raw['rank']), 'raw_eff_cond': float(raw['eff_cond']), 'mfs_retained_modes': int(retained_modes), 'mfs_eff_cond': float(mfs_eff_cond), 'mfs_projected_raw_eff_cond': float(projected_raw_condition), 'mfs_projection_error': float(projection_error), 'eff_cond': float(mfs_eff_cond), 'train_residual': float(train_residual.detach().cpu()), 'train_time': float(algorithm_train_time), 'basis_build_time': float(basis_build_time), 'solver_time': float(solve_time), 'coefficient_pack_time': float(coefficient_pack_time), 'rank_diagnostic_time': float(rank_diagnostic_time), 'N_qK': n_img, 'N_auxiliary': int(model.n_auxiliary), 'n_columns': model.n_columns, 'active_columns': 1 + n_img, 'active_cell_x': int(r_cell[0]), 'active_cell_y': int(r_cell[1]), 'max_abs_alpha': float(torch.max(torch.abs(alpha)).detach().cpu()), 'solver_backend': point_solver_backend, 'stable_transform': stable_transform, 'stable_beta': stable_beta}

def _single_fft_lag_axes(domain, M, pid, device, dtype):
    """Return one-dimensional lag axes to avoid two full meshgrid tensors."""
    pad = 2 * int(M)
    dx_hat = 1.0 / float(M)
    axis_signed = torch.fft.fftfreq(pad, d=1.0 / pad).to(device=device, dtype=dtype) * dx_hat
    axis_positive = torch.arange(pad, device=device, dtype=dtype) * dx_hat
    sx = 1 if pid in (0, 2) else -1
    sy = 1 if pid in (0, 1) else -1
    x_axis = axis_signed if sx == 1 else axis_positive
    y_axis = axis_signed if sy == 1 else axis_positive
    return (x_axis, y_axis, (sx, sy))

def evaluate_distributed_source_fft_streaming(model, domain, M, progress=False, work_dtype=DTYPE, reference_data=None):
    """Chunk image-charge assembly, not the convolution or the coefficients."""
    if work_dtype != DTYPE:
        raise TypeError('The notebook LGNN precision policy is unchanged.')
    return evaluate_distributed_source_fft(model, domain, int(M), grid_mode=FFT_GRID_MODE, reference_data=reference_data)

def estimate_cellwise_kernel_bank_bytes(model, M, complex_bytes=16):
    """Compatibility estimate for the new single extended-grid kernel."""
    M, q, K = (int(M), int(model.q), int(model.K))
    fine_side = M if M % q == 0 else 2 * math.lcm(M, q)
    pad = 2 * (fine_side + K * (fine_side // q))
    return int(pad * (pad // 2 + 1) * int(complex_bytes))

def evaluate_distributed_source_fft_auto(model, domain, M, progress=False, reference_data=None):
    """Exact merged FFT; no parity or reduced-precision fallback."""
    evaluate_distributed_source_fft_auto.last_mode = 'all-images-merged-f64'
    try:
        return evaluate_distributed_source_fft(model, domain, int(M), grid_mode=FFT_GRID_MODE, reference_data=reference_data)
    except torch.OutOfMemoryError as exc:
        raise MemoryError(f'All-image float64 FFT exhausted device memory for {domain.name}, M={M}, q={model.q}, K={model.K}. No method substitution was made.') from exc
_POINT_GREEN_REFERENCE_CACHE = {}

def _domain_area_from_grid(domain, M=256):
    _, _, _, mask, _ = cell_centered_grid(domain, int(M))
    return float(np.mean(mask)) * float(np.prod(domain.L))

def _rectangle_green_series_accurate(eigen_coordinate, transverse_coordinate, source_eigen, source_transverse, eigen_length, transverse_length, terms, mode_chunk=128, target_chunk=32768):
    """Exponentially convergent separated rectangle Green-function series."""
    eigen_coordinate = np.asarray(eigen_coordinate, dtype=np.float64).reshape(-1)
    transverse_coordinate = np.asarray(transverse_coordinate, dtype=np.float64).reshape(-1)
    result = np.zeros_like(eigen_coordinate)
    for point0 in range(0, eigen_coordinate.size, int(target_chunk)):
        point1 = min(point0 + int(target_chunk), eigen_coordinate.size)
        target_eigen = eigen_coordinate[point0:point1]
        target_transverse = transverse_coordinate[point0:point1]
        lower = np.minimum(target_transverse, float(source_transverse))
        upper = np.maximum(target_transverse, float(source_transverse))
        gap = upper - lower
        block = np.zeros(point1 - point0, dtype=np.float64)
        for mode0 in range(1, int(terms) + 1, int(mode_chunk)):
            mode1 = min(mode0 + int(mode_chunk), int(terms) + 1)
            mode = np.arange(mode0, mode1, dtype=np.float64)[:, None]
            wave = math.pi * mode / float(eigen_length)
            sine_source = np.sin(math.pi * mode[:, 0] * float(source_eigen) / float(eigen_length))[:, None]
            sine_target = np.sin(math.pi * mode * target_eigen[None, :] / float(eigen_length))
            left = -np.expm1(-2.0 * wave * lower[None, :])
            right = -np.expm1(-2.0 * wave * (float(transverse_length) - upper[None, :]))
            denominator = -np.expm1(-2.0 * wave * float(transverse_length))
            hyperbolic_ratio = 0.5 * np.exp(-wave * gap[None, :]) * left * right / denominator
            block += 2.0 / float(eigen_length) * np.sum(sine_source * sine_target * hyperbolic_ratio / wave, axis=0)
        result[point0:point1] = block
    return result

def accurate_rectangle_green(domain, X, Y, source, terms=SECTION43_GREEN_SERIES_TERMS):
    """Accurate zero-Dirichlet Green function on the normalized bounding box."""
    source = np.asarray(source, dtype=np.float64).reshape(2)
    x = np.asarray(X, dtype=np.float64).reshape(-1) - float(domain.bbox_min[0])
    y = np.asarray(Y, dtype=np.float64).reshape(-1) - float(domain.bbox_min[1])
    source_x = float(source[0] - domain.bbox_min[0])
    source_y = float(source[1] - domain.bbox_min[1])
    length_x, length_y = map(float, domain.L)
    use_x_modes = np.abs(y - source_y) >= np.abs(x - source_x)
    values = np.zeros_like(x)
    if np.any(use_x_modes):
        values[use_x_modes] = _rectangle_green_series_accurate(x[use_x_modes], y[use_x_modes], source_x, source_y, length_x, length_y, terms)
    if np.any(~use_x_modes):
        values[~use_x_modes] = _rectangle_green_series_accurate(y[~use_x_modes], x[~use_x_modes], source_y, source_x, length_y, length_x, terms)
    return values.reshape(np.asarray(X).shape)

def accurate_right_triangle_green(domain, X, Y, source):
    """Exact image reduction for x>0, y>0, x+y<L inside the square box."""
    source = np.asarray(source, dtype=np.float64).reshape(2)
    length = float(domain.L[0])
    source_local = source - domain.bbox_min
    reflected_local = np.array([length - source_local[1], length - source_local[0]], dtype=np.float64)
    reflected = domain.bbox_min + reflected_local
    return accurate_rectangle_green(domain, X, Y, source) - accurate_rectangle_green(domain, X, Y, reflected)
_SECTION43_ENGINE_FEM_REFERENCE_CACHE = {}

def _section43_ccw_polygon(vertices):
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 2)
    signed_twice_area = float(np.dot(vertices[:, 0], np.roll(vertices[:, 1], -1)) - np.dot(vertices[:, 1], np.roll(vertices[:, 0], -1)))
    if abs(signed_twice_area) <= np.finfo(np.float64).eps:
        raise ValueError('Degenerate polygon supplied to the FEM reference.')
    return vertices if signed_twice_area > 0.0 else vertices[::-1].copy()

def _section43_ear_clip_triangulation(vertices):
    """Triangulate one simple polygon without changing its boundary."""
    vertices = _section43_ccw_polygon(vertices)
    scale = max(float(np.ptp(vertices[:, 0])), float(np.ptp(vertices[:, 1])), 1.0)
    tolerance = 1e-13 * scale * scale
    remaining = list(range(len(vertices)))
    triangles = []

    def cross(a, b, c):
        ab = vertices[b] - vertices[a]
        ac = vertices[c] - vertices[a]
        return float(ab[0] * ac[1] - ab[1] * ac[0])
    while len(remaining) > 3:
        ears = []
        for position, center in enumerate(remaining):
            left = remaining[position - 1]
            right = remaining[(position + 1) % len(remaining)]
            twice_area = cross(left, center, right)
            if twice_area <= tolerance:
                continue
            a, b, c = vertices[[left, center, right]]
            other = [idx for idx in remaining if idx not in (left, center, right)]
            if other:
                points = vertices[other]
                c0 = (b[0] - a[0]) * (points[:, 1] - a[1]) - (b[1] - a[1]) * (points[:, 0] - a[0])
                c1 = (c[0] - b[0]) * (points[:, 1] - b[1]) - (c[1] - b[1]) * (points[:, 0] - b[0])
                c2 = (a[0] - c[0]) * (points[:, 1] - c[1]) - (a[1] - c[1]) * (points[:, 0] - c[0])
                if np.any((c0 >= -tolerance) & (c1 >= -tolerance) & (c2 >= -tolerance)):
                    continue
            edge_energy = np.sum((a - b) ** 2) + np.sum((b - c) ** 2) + np.sum((c - a) ** 2)
            quality = twice_area / max(float(edge_energy), np.finfo(np.float64).tiny)
            ears.append((quality, position, (left, center, right)))
        if not ears:
            raise RuntimeError('Ear clipping failed; the engine-bracket polygon may be invalid or self-intersecting.')
        _, position, triangle = max(ears, key=lambda item: item[0])
        triangles.append(triangle)
        remaining.pop(position)
    final_triangle = tuple(remaining)
    if cross(*final_triangle) <= tolerance:
        final_triangle = (remaining[0], remaining[2], remaining[1])
    triangles.append(final_triangle)
    return (vertices, np.asarray(triangles, dtype=np.int64))

def _section43_refined_polygon_mesh(vertices, refinement_level):
    """Uniform red refinement of an exact polygonal triangulation."""
    nodes, triangles = _section43_ear_clip_triangulation(vertices)
    nodes = [point.copy() for point in nodes]
    boundary_edges = {tuple(sorted((index, (index + 1) % len(nodes)))) for index in range(len(nodes))}
    for _ in range(int(refinement_level)):
        midpoint_indices = {}
        refined = []
        refined_boundary_edges = set()

        def midpoint(first, second):
            edge = tuple(sorted((int(first), int(second))))
            index = midpoint_indices.get(edge)
            if index is None:
                index = len(nodes)
                nodes.append(0.5 * (nodes[edge[0]] + nodes[edge[1]]))
                midpoint_indices[edge] = index
                if edge in boundary_edges:
                    refined_boundary_edges.add(tuple(sorted((edge[0], index))))
                    refined_boundary_edges.add(tuple(sorted((index, edge[1]))))
            return index
        for first, second, third in triangles:
            m01 = midpoint(first, second)
            m12 = midpoint(second, third)
            m20 = midpoint(third, first)
            refined.extend(((first, m01, m20), (m01, second, m12), (m20, m12, third), (m01, m12, m20)))
        triangles = np.asarray(refined, dtype=np.int64)
        boundary_edges = refined_boundary_edges
    nodes = np.asarray(nodes, dtype=np.float64)
    boundary_nodes = np.asarray(sorted({index for edge in boundary_edges for index in edge}), dtype=np.int64)
    return (nodes, triangles, boundary_nodes)

def _section43_fundamental_solution(points, source):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    source = np.asarray(source, dtype=np.float64).reshape(2)
    radius = np.linalg.norm(points - source[None, :], axis=1)
    return -(1.0 / (2.0 * np.pi)) * np.log(np.maximum(radius, 1e-300))

def _section43_engine_fem_solve(domain, source, refinement_level):
    """Solve G=Phi+H, with -Delta H=0 and H=-Phi on the polygon boundary."""
    if _section43_coo_matrix is None:
        raise RuntimeError('scipy.sparse is required for the FEM reference.')
    build_start = time.perf_counter()
    nodes, triangles, boundary_nodes = _section43_refined_polygon_mesh(domain.vertices, refinement_level)
    coordinates = nodes[triangles]
    x0, y0 = (coordinates[:, 0, 0], coordinates[:, 0, 1])
    x1, y1 = (coordinates[:, 1, 0], coordinates[:, 1, 1])
    x2, y2 = (coordinates[:, 2, 0], coordinates[:, 2, 1])
    twice_area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    if np.any(twice_area <= 0.0):
        raise RuntimeError('The FEM triangulation contains an inverted element.')
    b_gradient = np.column_stack((y1 - y2, y2 - y0, y0 - y1))
    c_gradient = np.column_stack((x2 - x1, x0 - x2, x1 - x0))
    local = (b_gradient[:, :, None] * b_gradient[:, None, :] + c_gradient[:, :, None] * c_gradient[:, None, :]) / (2.0 * twice_area[:, None, None])
    rows = np.repeat(triangles, 3, axis=1).reshape(-1)
    columns = np.tile(triangles, (1, 3)).reshape(-1)
    stiffness = _section43_coo_matrix((local.reshape(-1), (rows, columns)), shape=(len(nodes), len(nodes)), dtype=np.float64).tocsr()
    all_nodes = np.arange(len(nodes), dtype=np.int64)
    boundary_mask = np.zeros(len(nodes), dtype=bool)
    boundary_mask[boundary_nodes] = True
    interior_nodes = all_nodes[~boundary_mask]
    boundary_values = -_section43_fundamental_solution(nodes[boundary_nodes], source)
    interior_matrix = stiffness[interior_nodes][:, interior_nodes].tocsr()
    rhs = -stiffness[interior_nodes][:, boundary_nodes].dot(boundary_values)
    build_time = time.perf_counter() - build_start
    solve_start = time.perf_counter()
    if pyamg is not None:
        hierarchy = pyamg.smoothed_aggregation_solver(interior_matrix, symmetry='symmetric')
        interior_values = hierarchy.solve(rhs, tol=1e-12, maxiter=300, accel='cg')
        backend = 'P1 FEM + AMG(CG)'
    elif _section43_spsolve is not None:
        interior_values = _section43_spsolve(interior_matrix, rhs)
        backend = 'P1 FEM + sparse direct'
    else:
        raise RuntimeError('Either pyamg or scipy.sparse.linalg.spsolve is required.')
    solve_time = time.perf_counter() - solve_start
    harmonic = np.empty(len(nodes), dtype=np.float64)
    harmonic[boundary_nodes] = boundary_values
    harmonic[interior_nodes] = np.asarray(interior_values, dtype=np.float64)
    residual = interior_matrix.dot(interior_values) - rhs
    relative_residual = float(np.linalg.norm(residual) / max(np.linalg.norm(rhs), 1e-300))
    edge_lengths = np.concatenate((np.linalg.norm(coordinates[:, 0] - coordinates[:, 1], axis=1), np.linalg.norm(coordinates[:, 1] - coordinates[:, 2], axis=1), np.linalg.norm(coordinates[:, 2] - coordinates[:, 0], axis=1)))
    return {'domain': domain, 'source': np.asarray(source, dtype=np.float64).copy(), 'level': int(refinement_level), 'nodes': nodes, 'triangles': triangles, 'harmonic': harmonic, 'h_max': float(np.max(edge_lengths)), 'backend': backend, 'relative_linear_residual': relative_residual, 'build_time_s': float(build_time), 'solve_time_s': float(solve_time)}

def _section43_engine_fem_green(solution, points):
    """Evaluate the piecewise-linear harmonic correction plus exact Phi."""
    import matplotlib.tri as mtri
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    triangulation = mtri.Triangulation(solution['nodes'][:, 0], solution['nodes'][:, 1], triangles=solution['triangles'])
    triangle_ids = triangulation.get_trifinder()(points[:, 0], points[:, 1])
    missing = triangle_ids < 0
    if np.any(missing):
        raise RuntimeError(f"FEM interpolation missed {int(np.sum(missing))} points inside the {solution['domain'].name} polygon.")
    element_nodes = solution['triangles'][triangle_ids]
    vertices = solution['nodes'][element_nodes]
    xa, ya = (vertices[:, 0, 0], vertices[:, 0, 1])
    xb, yb = (vertices[:, 1, 0], vertices[:, 1, 1])
    xc, yc = (vertices[:, 2, 0], vertices[:, 2, 1])
    denominator = (yb - yc) * (xa - xc) + (xc - xb) * (ya - yc)
    first = ((yb - yc) * (points[:, 0] - xc) + (xc - xb) * (points[:, 1] - yc)) / denominator
    second = ((yc - ya) * (points[:, 0] - xc) + (xa - xc) * (points[:, 1] - yc)) / denominator
    third = 1.0 - first - second
    harmonic = first * solution['harmonic'][element_nodes[:, 0]] + second * solution['harmonic'][element_nodes[:, 1]] + third * solution['harmonic'][element_nodes[:, 2]]
    return _section43_fundamental_solution(points, solution['source']) + harmonic

def _section43_engine_fem_reference_audit(domain, target, source):
    """Build and audit the boundary-fitted singularity-subtracted FEM reference."""
    cached = _SECTION43_ENGINE_FEM_REFERENCE_CACHE.get(domain.name)
    if cached is not None:
        return cached
    target = np.asarray(target, dtype=np.float64).reshape(-1, 2)
    source = np.asarray(source, dtype=np.float64).reshape(2)
    levels = tuple(sorted({int(value) for value in SECTION43_ENGINE_FEM_LEVELS}))
    reference_level = int(SECTION43_ENGINE_FEM_REFERENCE_LEVEL)
    if reference_level not in levels:
        raise ValueError('The prescribed engine-bracket FEM level is not in the audit levels.')
    target_h = float(np.max(domain.L)) / float(SECTION43_POINT_TARGET_M)
    comparison_mask = np.linalg.norm(target - source[None, :], axis=1) > float(MASK_SOURCE_RADIUS_CELLS) * target_h
    previous = None
    monitor_index = None
    monitor_point = None
    rows = []
    selected = None
    for level in levels:
        print(f'[4.3/FEM audit] {domain.name}: refinement level={level}')
        solution = _section43_engine_fem_solve(domain, source, level)
        sampled = _section43_engine_fem_green(solution, target)
        if monitor_index is None:
            monitor_point, monitor_index = _section43_monitor_target(domain, target, source, sampled)
        relative_change = np.nan
        if previous is not None:
            difference = sampled[comparison_mask] - previous[comparison_mask]
            relative_change = float(np.linalg.norm(difference) / max(np.linalg.norm(sampled[comparison_mask]), 1e-300))
        rows.append({'domain': domain.name, 'refinement_level': int(level), 'nodes': int(len(solution['nodes'])), 'triangles': int(len(solution['triangles'])), 'h_max': float(solution['h_max']), 'monitor_x': float(monitor_point[0]), 'monitor_y': float(monitor_point[1]), 'green_value_at_monitor': float(sampled[monitor_index]), 'relative_field_change': float(relative_change), 'convergence_tolerance': float(SECTION43_ENGINE_FEM_CONVERGENCE_TOL), 'accepted_as_reference': bool(level == reference_level), 'linear_residual': float(solution['relative_linear_residual']), 'build_time_s': float(solution['build_time_s']), 'solve_time_s': float(solution['solve_time_s'])})
        if level == reference_level:
            selected = {'level': int(level), 'solution': solution, 'sampled_reference': sampled.copy(), 'relative_uncertainty': float(relative_change), 'monitor_point': monitor_point.copy(), 'monitor_value': float(sampled[monitor_index])}
        previous = sampled.copy()
        if level != reference_level:
            del solution
        gc.collect()
    if selected is None:
        raise RuntimeError('The requested engine-bracket FEM reference was not generated.')
    if not np.isfinite(selected['relative_uncertainty']) or selected['relative_uncertainty'] > SECTION43_ENGINE_FEM_CONVERGENCE_TOL:
        raise RuntimeError(f"The engine-bracket FEM reference changed by {selected['relative_uncertainty']:.3e} on its final refinement, above {SECTION43_ENGINE_FEM_CONVERGENCE_TOL:.3e}. Extend SECTION43_ENGINE_FEM_LEVELS before using it as ground truth.")
    selected['audit_table'] = pd.DataFrame(rows)
    selected['levels_attempted'] = levels
    _SECTION43_ENGINE_FEM_REFERENCE_CACHE[domain.name] = selected
    return selected

def _plot_section43_engine_fem_convergence(domain, audit):
    data = audit['audit_table'].copy()
    plotted_columns = ('refinement_level', 'nodes', 'triangles', 'h_max', 'green_value_at_monitor', 'relative_field_change', 'linear_residual', 'accepted_as_reference')
    print_plot_df(f'Section 4.3 {domain.name} boundary-fitted FEM convergence', data, columns=plotted_columns, show_index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=SECTION43_FIGURE_DPI)
    axes[0].plot(data['refinement_level'], data['green_value_at_monitor'], marker='o', linewidth=1.8, color='tab:blue')
    axes[0].axvline(int(audit['level']), color='black', linestyle='--', linewidth=1.4, label=f"reference level={int(audit['level'])}")
    axes[0].set_xlabel('Uniform FEM refinement level')
    axes[0].set_ylabel('$G_h(\\mathbf{x}_{\\mathrm{monitor}},\\boldsymbol{\\xi})$')
    axes[0].set_title(f'{domain.name}: monitored Green value', fontsize=15)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    valid = data[np.isfinite(data['relative_field_change'])]
    axes[1].semilogy(valid['refinement_level'], valid['relative_field_change'], marker='o', linewidth=1.8, color='tab:red', label='$\\|G_\\ell-G_{\\ell-1}\\|_2/\\|G_\\ell\\|_2$')
    axes[1].axhline(SECTION43_ENGINE_FEM_CONVERGENCE_TOL, color='black', linestyle='--', linewidth=1.4, label='reference tolerance')
    axes[1].set_xlabel('Uniform FEM refinement level')
    axes[1].set_ylabel('Successive relative field change')
    axes[1].set_title(f'{domain.name}: FEM reference audit', fontsize=15)
    axes[1].grid(True, which='both', alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    return fig
_SECTION43_FDM_REFERENCE_CACHE = {}

def _section43_release_fdm_level(domain_name, level):
    """Keep at most one large polygon AMG hierarchy resident."""
    _POLYGON_FDM_AMG_SYSTEM_CACHE.pop((str(domain_name), int(level)), None)
    gc.collect()

def _section43_monitor_target(domain, target, source, sampled):
    """Choose a non-singular monitor point with a resolvable Green amplitude."""
    target = np.asarray(target, dtype=np.float64).reshape(-1, 2)
    source = np.asarray(source, dtype=np.float64).reshape(2)
    sampled = np.asarray(sampled, dtype=np.float64).reshape(-1)
    if target.shape[0] == 0 or sampled.size != target.shape[0]:
        raise ValueError(f'Invalid FDM monitor candidates for {domain.name}.')
    scale = max(float(np.linalg.norm(domain.L)), np.finfo(np.float64).tiny)
    source_distance = np.linalg.norm(target - source[None, :], axis=1)
    finite = np.isfinite(sampled)
    annulus = finite & (source_distance >= 0.08 * scale) & (source_distance <= 0.3 * scale)
    eligible = np.flatnonzero(annulus)
    if eligible.size == 0:
        eligible = np.flatnonzero(finite & (source_distance >= 0.05 * scale))
    if eligible.size == 0:
        raise RuntimeError(f'No finite non-singular monitor point for {domain.name}.')
    monitor_index = int(eligible[np.argmax(np.abs(sampled[eligible]))])
    return (target[monitor_index].copy(), monitor_index)

def _section43_fdm_reference_audit(domain, target, source):
    """Audit pointwise convergence and retain the prescribed plateau grid."""
    cached = _SECTION43_FDM_REFERENCE_CACHE.get(domain.name)
    if cached is not None:
        return cached
    target = np.asarray(target, dtype=np.float64).reshape(-1, 2)
    source = np.asarray(source, dtype=np.float64).reshape(2)
    levels = tuple(sorted({int(value) for value in SECTION43_GREEN_FDM_LEVELS}))
    if len(levels) < 2:
        raise ValueError('Section 4.3 FDM convergence needs at least two grids.')
    if domain.name not in SECTION43_FDM_REFERENCE_M:
        raise KeyError(f'No prescribed Section 4.3 FDM reference M for {domain.name}.')
    reference_level = int(SECTION43_FDM_REFERENCE_M[domain.name])
    if reference_level not in levels:
        raise ValueError(f'Prescribed FDM reference M={reference_level} for {domain.name} is not in SECTION43_GREEN_FDM_LEVELS={levels}.')
    monitor_point = None
    monitor_index = None
    previous_value = None
    previous_field_scale = None
    rows = []
    selected = None
    stable_steps = 0
    for level in levels:
        print(f'[4.3/FDM audit] {domain.name}: M={level}')
        X, Y, field, inside, h = heptagon_fdm_pyamg_grid(domain, int(level), source)
        sampled = _sample_cell_centered_field(field, domain, target[:, 0], target[:, 1])
        finite_sample = np.abs(sampled[np.isfinite(sampled)])
        current_field_scale = float(np.max(finite_sample)) if finite_sample.size else 0.0
        if monitor_index is None:
            monitor_point, monitor_index = _section43_monitor_target(domain, target, source, sampled)
        monitor_value = float(sampled[monitor_index])
        absolute_change = np.nan
        relative_change = np.nan
        accepted = False
        if previous_value is not None:
            absolute_change = abs(monitor_value - previous_value)
            denominator_floor = np.finfo(np.float64).eps * max(1.0, current_field_scale, float(previous_field_scale))
            point_scale = max(abs(monitor_value), abs(previous_value), denominator_floor)
            relative_change = float(absolute_change / point_scale)
            if relative_change <= float(SECTION43_FDM_CONVERGENCE_TOL):
                stable_steps += 1
            else:
                stable_steps = 0
            accepted = stable_steps >= int(SECTION43_FDM_MIN_STABLE_STEPS)
        rows.append({'domain': domain.name, 'M': int(level), 'h': float(h), 'monitor_x': float(monitor_point[0]), 'monitor_y': float(monitor_point[1]), 'green_value_at_monitor': monitor_value, 'absolute_point_change': float(absolute_change), 'relative_point_change': float(relative_change), 'relative_solution_change': float(relative_change), 'convergence_tolerance': float(SECTION43_FDM_CONVERGENCE_TOL), 'stable_step_count': int(stable_steps), 'meets_acceptance_tolerance': bool(accepted), 'accepted_as_reference': bool(int(level) == reference_level)})
        if int(level) == reference_level:
            selected = {'M': int(level), 'h': float(h), 'x': np.asarray(X[0, :], dtype=np.float64).copy(), 'y': np.asarray(Y[:, 0], dtype=np.float64).copy(), 'field': np.asarray(field, dtype=np.float64).copy(), 'inside': np.asarray(inside, dtype=bool).copy(), 'sampled_reference': np.asarray(sampled, dtype=np.float64).copy(), 'relative_uncertainty': float(relative_change), 'monitor_point': monitor_point.copy(), 'monitor_value': monitor_value}
        previous_value = monitor_value
        previous_field_scale = current_field_scale
        _section43_release_fdm_level(domain.name, level)
        del X, Y, field, inside, sampled
    audit_table = pd.DataFrame(rows)
    if selected is None:
        print_plot_df(f'Section 4.3 {domain.name} FDM monitor-point convergence (failed)', audit_table, columns=('M', 'monitor_x', 'monitor_y', 'green_value_at_monitor', 'absolute_point_change', 'relative_point_change', 'convergence_tolerance', 'accepted_as_reference'), show_index=False)
        raise RuntimeError(f'The prescribed {domain.name} FDM reference M={reference_level} was not generated from levels {levels}.')
    selected['audit_table'] = audit_table
    selected['levels_attempted'] = tuple((int(value) for value in audit_table['M']))
    _SECTION43_FDM_REFERENCE_CACHE[domain.name] = selected
    return selected

def _plot_section43_fdm_convergence(domain, audit):
    data = audit['audit_table'].copy()
    print_plot_df(f'Section 4.3 {domain.name} FDM monitor-point convergence', data, columns=('M', 'monitor_x', 'monitor_y', 'green_value_at_monitor', 'absolute_point_change', 'relative_point_change', 'convergence_tolerance', 'accepted_as_reference'), show_index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=SECTION43_FIGURE_DPI)
    axes[0].plot(data['M'], data['green_value_at_monitor'], marker='o', linewidth=1.8, color='tab:blue')
    axes[0].axvline(int(audit['M']), color='black', linestyle='--', linewidth=1.4, label=f"accepted M={int(audit['M'])}")
    axes[0].set_xlabel('FDM grid size M')
    axes[0].set_ylabel('$G_h(\\mathbf{x}_{\\mathrm{monitor}},\\boldsymbol{\\xi})$')
    axes[0].set_title(f'{domain.name}: monitored Green value', fontsize=15)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    valid = data[np.isfinite(data['relative_point_change'])]
    axes[1].plot(valid['M'], valid['relative_point_change'], marker='o', linewidth=1.8, color='tab:red', label='successive point-value change')
    axes[1].axhline(SECTION43_FDM_CONVERGENCE_TOL, color='black', linestyle='--', linewidth=1.4, label='acceptance tolerance')
    axes[1].set_yscale('log')
    axes[1].set_xlabel('FDM grid size M')
    axes[1].set_ylabel('Relative point-value change')
    axes[1].set_title(f'{domain.name}: FDM reference acceptance', fontsize=15)
    axes[1].grid(True, which='both', alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    return fig

def _section43_reference_on_grid(domain, X, Y, source):
    """Evaluate the accepted analytical/Fourier/FEM/FDM reference."""
    if domain.name == 'circle':
        return analytical_disk_green(domain, X, Y, source)
    if domain.name == 'square':
        return accurate_rectangle_green(domain, X, Y, source)
    if domain.name == 'triangle':
        return accurate_right_triangle_green(domain, X, Y, source)
    if domain.name == 'engine_bracket' and SECTION43_ENGINE_REFERENCE_METHOD == 'fem':
        audit = _SECTION43_ENGINE_FEM_REFERENCE_CACHE.get(domain.name)
        points = np.column_stack([np.asarray(X).reshape(-1), np.asarray(Y).reshape(-1)])
        inside = domain.inside(points)
        if audit is None:
            audit = _section43_engine_fem_reference_audit(domain, points[inside], source)
        sampled = np.full(len(points), np.nan, dtype=np.float64)
        sampled[inside] = _section43_engine_fem_green(audit['solution'], points[inside])
        return sampled.reshape(np.asarray(X).shape)
    audit = _SECTION43_FDM_REFERENCE_CACHE.get(domain.name)
    if audit is None:
        points = np.column_stack([np.asarray(X).reshape(-1), np.asarray(Y).reshape(-1)])
        audit = _section43_fdm_reference_audit(domain, points, source)
    sampled = _sample_cell_centered_field(audit['field'], domain, np.asarray(X).reshape(-1), np.asarray(Y).reshape(-1))
    return sampled.reshape(np.asarray(X).shape)

def _point_green_reference_data(domain):
    cached = _POINT_GREEN_REFERENCE_CACHE.get(domain.name)
    if cached is not None:
        return cached
    X, Y, points, mask, h = cell_centered_grid(domain, SECTION43_POINT_TARGET_M)
    target = points[mask.reshape(-1)]
    source = np.asarray(domain.source_default, dtype=np.float64)
    tx, ty = (target[:, 0], target[:, 1])
    reference_level = np.nan
    if domain.name == 'circle':
        reference = analytical_disk_green(domain, tx, ty, source)
        label = 'analytical disk Green function'
        reference_status = 'exact analytical'
        reference_rel_uncertainty = 0.0
        reference_M = np.nan
    elif domain.name == 'square':
        reference = accurate_rectangle_green(domain, tx, ty, source)
        label = f'exponentially converged separated rectangle Green series ({SECTION43_GREEN_SERIES_TERMS} modes)'
        reference_status = 'Fourier/separated-series reference'
        reference_rel_uncertainty = 0.0
        reference_M = np.nan
    elif domain.name == 'triangle':
        reference = accurate_right_triangle_green(domain, tx, ty, source)
        label = f'right-triangle image of the separated rectangle Green series ({SECTION43_GREEN_SERIES_TERMS} modes)'
        reference_status = 'Fourier image-series reference'
        reference_rel_uncertainty = 0.0
        reference_M = np.nan
    elif domain.name == 'engine_bracket' and SECTION43_ENGINE_REFERENCE_METHOD == 'fem':
        audit = _section43_engine_fem_reference_audit(domain, target, source)
        reference = audit['sampled_reference']
        reference_M = np.nan
        reference_level = int(audit['level'])
        reference_rel_uncertainty = float(audit['relative_uncertainty'])
        label = f"boundary-fitted P1 FEM harmonic correction, level={audit['level']}, successive field change={reference_rel_uncertainty:.3e}"
        reference_status = 'singularity-subtracted, boundary-fitted FEM reference'
    else:
        audit = _section43_fdm_reference_audit(domain, target, source)
        reference = audit['sampled_reference']
        reference_M = int(audit['M'])
        reference_rel_uncertainty = float(audit['relative_uncertainty'])
        label = f'plateau-selected FDM(AMG), M={reference_M}, successive monitor-point change={reference_rel_uncertainty:.3e}'
        reference_status = 'prescribed from the audited FDM plateau'
    finite = np.isfinite(reference)
    finite &= np.linalg.norm(target - source[None, :], axis=1) > float(MASK_SOURCE_RADIUS_CELLS) * h
    cached = {'target': target[finite], 'reference': np.asarray(reference, dtype=np.float64)[finite], 'area': _domain_area_from_grid(domain), 'label': label, 'reference_status': reference_status, 'reference_rel_uncertainty': float(reference_rel_uncertainty), 'reference_M': reference_M, 'reference_level': reference_level, 'evaluation_M': int(SECTION43_POINT_TARGET_M), 'source_mask_radius_cells': float(MASK_SOURCE_RADIUS_CELLS)}
    _POINT_GREEN_REFERENCE_CACHE[domain.name] = cached
    return cached

def _fixed_source_green_error(trained, reference_data):
    """Return fixed-source Green error and synchronized end-to-end inference time."""
    model = trained['model']
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    inference_start = time.perf_counter()
    if trained.get('stable_transform') is not None:
        predicted = npack(evaluate_box_mfs_point_solution(model.domain, model.q, model.K, model.domain.source_default, reference_data['target'], trained['stable_transform'], trained['stable_beta']))
    else:
        predicted = npack(model.green_eval(reference_data['target'], model.domain.source_default))
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    inference_time = time.perf_counter() - inference_start
    error = predicted - reference_data['reference']
    area = float(reference_data['area'])
    epsilon_abs = math.sqrt(area * float(np.mean(error * error)))
    reference_abs = math.sqrt(area * float(np.mean(reference_data['reference'] ** 2)))
    return (epsilon_abs, epsilon_abs / max(reference_abs, 1e-300), float(inference_time))

def _point_training_matrices(df_domain):

    def matrix(column):
        return df_domain.pivot(index='q', columns='K', values=column).reindex(index=Q_LIST, columns=K_LIST).values.astype(float)
    return {'rel_l2_error': matrix('rel_l2_error'), 'effective_rank': matrix('effective_rank'), 'image_number_plus_alpha0': matrix('active_columns')}

def _plot_point_training_domain(domain, df_domain):
    matrices = _point_training_matrices(df_domain)
    specifications = (('rel_l2_error', 'Relative L2 error', 'jet', True, '{:.2e}'), ('effective_rank', 'Effective rank', 'viridis', False, '{:.0f}'), ('image_number_plus_alpha0', 'Image number + constant alpha_0', 'plasma', False, '{:.0f}'))
    figures, tables = ({}, {})
    k_columns = [f'K={K}' for K in K_LIST]
    for key, title, cmap, logarithmic, annotation_format in specifications:
        values = matrices[key]
        table = pd.DataFrame({'q': [f'q={q}' for q in Q_LIST]})
        for column_index, K in enumerate(K_LIST):
            table[f'K={K}'] = values[:, column_index]
        table = table[['q'] + k_columns]
        print_plot_df(f'Section 4.3 {domain.name}: {title}', table, show_index=False)
        shown = np.log10(np.maximum(values, 1e-300)) if logarithmic else values
        fig, ax = plt.subplots(figsize=(9, 7), dpi=SECTION43_FIGURE_DPI)
        image = ax.imshow(shown, origin='lower', aspect='auto', cmap=cmap)
        ax.set_xticks(np.arange(len(K_LIST)), labels=K_LIST)
        ax.set_yticks(np.arange(len(Q_LIST)), labels=Q_LIST)
        ax.set_xlabel('Number of lattice layers K')
        ax.set_ylabel('Cell partition factor q')
        ax.set_title(f'{domain.name}: {title}', fontsize=16)
        colorbar = fig.colorbar(image, ax=ax)
        colorbar.set_label(f'log10({title})' if logarithmic else title)
        for row_index in range(len(Q_LIST)):
            for column_index in range(len(K_LIST)):
                value = values[row_index, column_index]
                if np.isfinite(value):
                    ax.text(column_index, row_index, annotation_format.format(value), ha='center', va='center', fontsize=7, color='white')
        fig.tight_layout()
        figures[key] = fig
        tables[key] = table
        output_path = FIG_DIR / f'section43_{domain.name}_{key}.png'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=SECTION43_FIGURE_DPI, bbox_inches='tight')
        print(f'Saved {domain.name} {key} heatmap: {output_path}')
    return (figures, tables)

def _plot_section43_point_field_comparison(domain, selected_row, trained=None):
    """LGNN, ground truth, and absolute-error panels at the selected pair."""
    q = int(selected_row['q'])
    K = int(selected_row['K'])
    source = np.asarray(domain.source_default, dtype=np.float64)
    if trained is None:
        boundary, _, _ = domain.sample_boundary(BOUNDARY_POINTS)
        trained = _cellwise_point_model(domain, q, K, source, boundary)
    X_eval, Y_eval, points, domain_mask, h = cell_centered_grid(domain, SECTION43_FIELD_PLOT_M)
    if trained.get('stable_transform') is not None:
        prediction = npack(evaluate_box_mfs_point_solution(domain, q, K, source, points, trained['stable_transform'], trained['stable_beta'], batch_size=8192)).reshape(X_eval.shape)
    else:
        prediction = npack(trained['model'].green_eval(points, source)).reshape(X_eval.shape)
    reference = _section43_reference_on_grid(domain, X_eval, Y_eval, source)
    finite = domain_mask & np.isfinite(prediction) & np.isfinite(reference)
    error_mask = masked_near_source(X_eval, Y_eval, source, h, finite, radius_cells=MASK_SOURCE_RADIUS_CELLS)
    relative_l2 = rel_l2_np(prediction, reference, error_mask)
    heatmap_relative_l2 = float(selected_row['rel_l2_error'])
    if not np.isclose(relative_l2, heatmap_relative_l2, rtol=1e-08, atol=1e-12):
        raise RuntimeError(f'Section 4.3 error-definition mismatch for {domain.name}, q={q}, K={K}: heatmap={heatmap_relative_l2:.12e}, field={relative_l2:.12e}.')
    absolute_error = np.abs(prediction - reference)
    G_lgnn = np.where(domain_mask, prediction, np.nan)
    G_true_plot = np.where(domain_mask, reference, np.nan)
    abs_error_plot = np.where(domain_mask, absolute_error, np.nan)
    bc, _, _ = domain.sample_boundary(max(600, BOUNDARY_POINTS // 2))
    bc_x, bc_y = (bc[:, 0], bc[:, 1])
    field_data = pd.DataFrame({'x': X_eval[domain_mask], 'y': Y_eval[domain_mask], 'LGNN': prediction[domain_mask], 'Ground Truth': reference[domain_mask], 'Absolute Error': absolute_error[domain_mask], 'q': q, 'K': K})
    common_values = np.concatenate([prediction[finite].reshape(-1), reference[finite].reshape(-1)])
    field_vmin = float(np.min(common_values))
    field_vmax = float(np.max(common_values))
    if not field_vmax > field_vmin:
        padding = max(1.0, abs(field_vmin)) * 1e-12
        field_vmin -= padding
        field_vmax += padding
    field_levels = np.linspace(field_vmin, field_vmax, 51)
    field_ticks = np.linspace(field_vmin, field_vmax, 6)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=SECTION43_FIGURE_DPI)
    image = axes[0].contourf(X_eval, Y_eval, G_lgnn, levels=field_levels, cmap='jet', extend='both')
    fig.colorbar(image, ax=axes[0], ticks=field_ticks)
    axes[0].plot(bc_x, bc_y, 'k--', lw=1.5)
    axes[0].set_title('LGNN Result', fontsize=16)
    axes[0].set_aspect('equal')
    image = axes[1].contourf(X_eval, Y_eval, G_true_plot, levels=field_levels, cmap='jet', extend='both')
    fig.colorbar(image, ax=axes[1], ticks=field_ticks)
    axes[1].plot(bc_x, bc_y, 'k--', lw=1.5)
    axes[1].set_title('Reference', fontsize=16)
    axes[1].set_aspect('equal')
    image = axes[2].contourf(X_eval, Y_eval, abs_error_plot, levels=100, cmap='inferno')
    error_colorbar = fig.colorbar(image, ax=axes[2])
    if domain.name == 'square':
        from matplotlib.ticker import ScalarFormatter
        error_formatter = ScalarFormatter(useMathText=True)
        error_formatter.set_scientific(True)
        error_formatter.set_powerlimits((0, 0))
        error_colorbar.formatter = error_formatter
        error_colorbar.update_ticks()
    axes[2].plot(bc_x, bc_y, 'k--', lw=1.5)
    axes[2].set_title(f'Relative L2 error = {relative_l2:.2e}', fontsize=16)
    axes[2].set_aspect('equal')
    for axis in axes:
        axis.set_xlim(domain.bbox_min[0], domain.bbox_max[0])
        axis.set_ylim(domain.bbox_min[1], domain.bbox_max[1])
        axis.set_xlabel('x')
        axis.set_ylabel('y')
    fig.tight_layout()
    output_path = FIG_DIR / f'section43_{domain.name}_point_field_q{q}_K{K}.png'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=SECTION43_FIGURE_DPI, bbox_inches='tight')
    print(f'Saved {domain.name} field plot: {output_path}')
    plt.show()
    del trained
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
    return (fig, relative_l2, field_data)

def _section43_field_pair(domain_name):
    return (10, 2) if str(domain_name) == 'engine_bracket' else (4, 10)

def run_section_43_point_training_error():
    """Point-source error/rank/image maps with audited reference fields."""
    rows, figures = ([], {})
    references = {}
    field_models = {}
    for domain_name in POINT_SOURCE_DOMAIN_NAMES:
        domain = DOMAINS[domain_name]
        source = np.asarray(domain.source_default, dtype=np.float64)
        boundary, _, _ = domain.sample_boundary(BOUNDARY_POINTS)
        field_q, field_K = _section43_field_pair(domain_name)
        green_reference = _point_green_reference_data(domain)
        references[domain_name] = green_reference
        if domain_name == 'engine_bracket' and SECTION43_ENGINE_REFERENCE_METHOD == 'fem':
            audit = _SECTION43_ENGINE_FEM_REFERENCE_CACHE[domain_name]
            convergence_figure = _plot_section43_engine_fem_convergence(domain, audit)
            figures[domain_name, 'fem_convergence'] = convergence_figure
            convergence_path = FIG_DIR / f'section43_{domain_name}_fem_convergence.png'
            convergence_path.parent.mkdir(parents=True, exist_ok=True)
            convergence_figure.savefig(convergence_path, dpi=SECTION43_FIGURE_DPI, bbox_inches='tight')
            print(f'Saved {domain_name} FEM convergence plot: {convergence_path}')
        elif domain_name not in ('circle', 'square', 'triangle'):
            audit = _SECTION43_FDM_REFERENCE_CACHE[domain_name]
            convergence_figure = _plot_section43_fdm_convergence(domain, audit)
            figures[domain_name, 'fdm_convergence'] = convergence_figure
            convergence_path = FIG_DIR / f'section43_{domain_name}_fdm_convergence.png'
            convergence_path.parent.mkdir(parents=True, exist_ok=True)
            convergence_figure.savefig(convergence_path, dpi=SECTION43_FIGURE_DPI, bbox_inches='tight')
            print(f'Saved {domain_name} FDM convergence plot: {convergence_path}')
        for q in Q_LIST:
            source_hat = domain.normalize(source.reshape(1, 2))[0]
            if np.any(np.isclose(q * source_hat, np.round(q * source_hat), atol=1e-12)):
                raise ValueError(f'{domain_name} source {source} lies on a q={q} partition line.')
            for K in K_LIST:
                print(f'[Step 1] {domain_name}: q={q}, K={K}, solver={S_STAR}')
                trained = _cellwise_point_model(domain, q, K, source, boundary)
                epsilon_g, epsilon_g_relative, inference_time = _fixed_source_green_error(trained, green_reference)
                raw_cond = float(trained['raw_eff_cond'])
                mfs_cond = float(trained['mfs_eff_cond'])
                rows.append({'domain': domain_name, 'q': int(q), 'K': int(K), 'alpha_mode': 'source-cell-conditioned', 'epsilon_G': float(epsilon_g), 'epsilon_G_relative': float(epsilon_g_relative), 'rel_l2_error': float(epsilon_g_relative), 'solver': S_STAR, 'solver_backend': trained.get('solver_backend', S_STAR), 'epsilon_G_definition': 'fixed-source L2(Omega_x)', 'green_reference': green_reference['label'], 'reference_class': 'analytical/Fourier' if domain_name in ('circle', 'square', 'triangle') else 'boundary-fitted singularity-subtracted P1 FEM' if domain_name == 'engine_bracket' and SECTION43_ENGINE_REFERENCE_METHOD == 'fem' else 'grid-converged FDM(AMG)', 'reference_status': green_reference['reference_status'], 'reference_rel_uncertainty': green_reference['reference_rel_uncertainty'], 'reference_M': green_reference['reference_M'], 'reference_level': green_reference['reference_level'], 'epsilon_T': float(trained['train_residual']), 'epsilon_train': float(trained['train_residual']), 'train_residual': float(trained['train_residual']), 'raw_numerical_rank': int(trained['raw_numerical_rank']), 'effective_rank': int(trained['raw_numerical_rank']), 'rank': int(trained['raw_numerical_rank']), 'mfs_retained_modes': int(trained['mfs_retained_modes']), 'N_qK': int(trained['N_qK']), 'N_auxiliary': int(trained.get('N_auxiliary', 0)), 'active_columns': int(trained['active_columns']), 'model_columns': int(trained['n_columns']), 'raw_eff_cond': raw_cond, 'mfs_eff_cond': mfs_cond, 'condition_reduction_factor': raw_cond / max(mfs_cond, 1e-300), 'mfs_projected_raw_eff_cond': float(trained['mfs_projected_raw_eff_cond']), 'mfs_projection_error': float(trained['mfs_projection_error']), 'basis_build_time_s': float(trained['basis_build_time']), 'solver_time_s': float(trained['solver_time']), 'coefficient_pack_time_s': float(trained['coefficient_pack_time']), 'rank_diagnostic_time_s': float(trained['rank_diagnostic_time']), 'train_time_s': float(trained['train_time']), 'inference_time_s': float(inference_time), 'inference_points': int(len(green_reference['target'])), 'max_abs_alpha': float(trained['max_abs_alpha'])})
                if int(q) == field_q and int(K) == field_K:
                    field_models[domain_name] = trained
                else:
                    del trained
    df = pd.DataFrame(rows)
    df['selected_for_field_plot'] = False
    for domain_name in POINT_SOURCE_DOMAIN_NAMES:
        domain_rows = df[df['domain'] == domain_name]
        heatmap_figures, heatmap_tables = _plot_point_training_domain(DOMAINS[domain_name], domain_rows)
        for key, figure in heatmap_figures.items():
            figures[domain_name, key] = figure
        field_q, field_K = _section43_field_pair(domain_name)
        field_rows = domain_rows[(domain_rows['q'] == field_q) & (domain_rows['K'] == field_K)]
        if len(field_rows) != 1:
            raise RuntimeError(f'Expected exactly one q={field_q}, K={field_K} field row for {domain_name}; found {len(field_rows)}.')
        field_index = field_rows.index[0]
        df.loc[field_index, 'selected_for_field_plot'] = True
        selected_row = df.loc[field_index]
        print(f"[4.3/field] {domain_name}: selected q={int(selected_row['q'])}, K={int(selected_row['K'])}, sampled relative L2={selected_row['rel_l2_error']:.6e}")
        field_figure, field_error, field_data = _plot_section43_point_field_comparison(DOMAINS[domain_name], selected_row, trained=field_models[domain_name])
        figures[domain_name, 'field_comparison'] = field_figure
        df.loc[field_index, 'field_grid_rel_l2_error'] = float(field_error)
        del field_models[domain_name]
        gc.collect()
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
    timing_columns = ['domain', 'q', 'K', 'rel_l2_error', 'basis_build_time_s', 'solver_time_s', 'coefficient_pack_time_s', 'train_time_s', 'inference_time_s', 'inference_points']
    print_df('Section 4.3.1 fixed-source LGNN training and inference timing', df[timing_columns].sort_values(['domain', 'q', 'K']), max_rows=10000)
    print(f'[Step 1] selected coefficient solver: {S_STAR}')
    print('[Step 1] Section 4.3.1 prints the three heatmap tables, the non-analytical FEM/FDM reference audit, and the synchronized timing table.')
    return (df, figures)
