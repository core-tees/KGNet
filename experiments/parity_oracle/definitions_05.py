"""Thresholded LGNN/AMG and LGNN/official-Geo-FNO performance experiments."""
SECTION45_CODE_VERSION = 'standalone-mfs-svd-fused-fft-20260826-v4'
from geofno_official import FNO2d as OfficialGeoFNO2d, IPHI as OfficialGeoIPHI, GEOFNO_OFFICIAL_COMMIT, GEOFNO_OFFICIAL_REPOSITORY, count_params as geofno_count_params
GEOFNO_DEFAULT_GRID = 40
GEOFNO_N_TRAIN = 1000
GEOFNO_N_VAL = 200
GEOFNO_N_TEST = SECTION45_N_QUERY
GEOFNO_EPOCHS = 500
GEOFNO_BATCH_SIZE = 20
GEOFNO_MODES = 12
GEOFNO_WIDTH = 32
GEOFNO_LEARNING_RATE = 0.001
GEOFNO_WEIGHT_DECAY = 0.0001
GEOFNO_STEP_SIZE = 100
GEOFNO_GAMMA = 0.5
GEOFNO_PRINT_EVERY = 5
GEOFNO_VALIDATE_EVERY = 5
GEOFNO_EARLY_STOP_MIN_EPOCHS = 50
GEOFNO_EARLY_STOP_PATIENCE_CHECKS = 12
GEOFNO_EARLY_STOP_ABS_DELTA = 0.0001
GEOFNO_EARLY_STOP_REL_DELTA = 0.002
GEOFNO_EARLY_STOP_TARGET = 0.95 * SECTION45_GEOFNO_THRESHOLD
GEOFNO_FULL_VALIDATION_SAMPLES = 50
GEOFNO_TRAIN_OUTPUT_CHUNK = 1024
GEOFNO_VALIDATION_OUTPUT_CHUNK = 2048
GEOFNO_DECODE_CHUNK = 4096
GEOFNO_CHECKPOINT_EVERY = 25
GEOFNO_ENABLE_CHECKPOINT = True
GEOFNO_RESUME_CHECKPOINT = False
GEOFNO_GEOMETRY_SCOPE = 'per_domain'
GEOFNO_CHECKPOINT_DIR = OUT_DIR / 'geofno_checkpoints'
SECTION45_GEOFNO_M = int(GEOFNO_DEFAULT_GRID)
SECTION45_GAUSSIAN_MAX = 5
SECTION45_GAUSSIAN_SIGMA_RANGE = (0.04, 0.14)
SECTION45_GAUSSIAN_AMPLITUDE_RANGE = (0.5, 2.0)
SECTION45_FUSE_PARITY_FFT = True
SECTION45_FUSED_CELL_BATCH = 8
SECTION45_PLATEAU_ORDER_TOLERANCE = 0.35
SECTION45_PLATEAU_CONSECUTIVE = 2
SECTION45_PLATEAU_TAIL_POINTS = 3
SECTION45_PLATEAU_RELATIVE_BAND = 0.25
SECTION45_TIGHT_THRESHOLD = 1e-05
SECTION45_LOOSE_THRESHOLD = 0.01
SECTION45_TIGHT_SELECTIONS = {'square': {'q': 1, 'K': 3, 'M': 512}}
SECTION45_LOOSE_SELECTIONS = {'circle': {'q': 4, 'K': 3, 'M_star': 32, 'M': 64}, 'square': {'q': 1, 'K': 3, 'M_star': 32, 'M': 64}, 'triangle': {'q': 4, 'K': 5, 'M_star': 32, 'M': 64}}
SECTION45_MATCHED_GRID_M = int(SECTION45_GEOFNO_M)
_SECTION45_QUERY_REFERENCE_CACHE = {}
_SECTION45_FFT_PLAN_CACHE = {}
_SECTION45_STANDALONE_MODEL_CACHE = globals().get('_SECTION45_STANDALONE_MODEL_CACHE', {})

def _relative_l2_values(pred, target):
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    axes = tuple(range(1, pred.ndim))
    numerator = np.sqrt(np.sum((pred - target) ** 2, axis=axes))
    denominator = np.sqrt(np.sum(target ** 2, axis=axes))
    return numerator / np.maximum(denominator, 1e-300)

def _error_summary(pred, target):
    values = _relative_l2_values(pred, target)
    return {'rel_l2_mean': float(np.mean(values)), 'rel_l2_median': float(np.median(values)), 'rel_l2_max': float(np.max(values)), 'rel_l2_values': values}

def _domain_factor_derivatives(domain, X, Y, mask):
    """Return b, grad(b), and Delta(b) for an exact zero-boundary MMS."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if domain.name == 'square':
        Lx, Ly = map(float, domain.L)
        x = (X - float(domain.bbox_min[0])) / Lx
        y = (Y - float(domain.bbox_min[1])) / Ly
        b = x * (1.0 - x) * y * (1.0 - y)
        bx = (1.0 - 2.0 * x) * y * (1.0 - y) / Lx
        by = (1.0 - 2.0 * y) * x * (1.0 - x) / Ly
        lap = -2.0 * y * (1.0 - y) / Lx ** 2 - 2.0 * x * (1.0 - x) / Ly ** 2
    elif domain.name == 'circle':
        cx, cy = map(float, domain.center)
        radius = float(domain.radius)
        dx, dy = (X - cx, Y - cy)
        b = 1.0 - (dx * dx + dy * dy) / radius ** 2
        bx = -2.0 * dx / radius ** 2
        by = -2.0 * dy / radius ** 2
        lap = np.full_like(b, -4.0 / radius ** 2)
    else:
        vertices = np.asarray(domain.vertices, dtype=np.float64)
        area2 = np.sum(vertices[:, 0] * np.roll(vertices[:, 1], -1) - vertices[:, 1] * np.roll(vertices[:, 0], -1))
        if area2 < 0.0:
            vertices = vertices[::-1].copy()
        lines = []
        for p0, p1 in zip(vertices, np.roll(vertices, -1, axis=0)):
            edge = p1 - p0
            length = np.linalg.norm(edge)
            normal = np.array([-edge[1], edge[0]]) / length
            lines.append((normal[0], normal[1], -float(normal @ p0)))
        lines = np.asarray(lines, dtype=np.float64)
        distances = np.stack([a * X + b_line * Y + c for a, b_line, c in lines], axis=0)
        n_edges = len(lines)
        b = np.prod(distances, axis=0)
        bx = np.zeros_like(b)
        by = np.zeros_like(b)
        lap = np.zeros_like(b)
        for i in range(n_edges):
            product_i = np.ones_like(b)
            for k in range(n_edges):
                if k != i:
                    product_i *= distances[k]
            bx += lines[i, 0] * product_i
            by += lines[i, 1] * product_i
        for i in range(n_edges):
            for j in range(i + 1, n_edges):
                product_ij = np.ones_like(b)
                for k in range(n_edges):
                    if k != i and k != j:
                        product_ij *= distances[k]
                lap += 2.0 * float(lines[i, :2] @ lines[j, :2]) * product_ij
    scale = max(float(np.max(np.abs(b[mask]))), 1e-300)
    return (b / scale, bx / scale, by / scale, lap / scale)

def _sample_mms_parameters(domain, n_samples, n_terms, seed):
    """Sample an anisotropic Gaussian-mixture manufactured family."""
    rng = np.random.default_rng(seed)
    n_samples = int(n_samples)
    n_terms = int(n_terms)
    lower = np.asarray(domain.bbox_min, dtype=np.float64)
    upper = np.asarray(domain.bbox_max, dtype=np.float64)
    margin = 0.08 * float(np.min(domain.L))
    centers = []
    while len(centers) < n_samples * n_terms:
        candidates = rng.uniform(lower + margin, upper - margin, size=(max(256, n_samples * n_terms), 2))
        accepted = candidates[domain.inside(candidates)]
        centers.extend(accepted.tolist())
    centers = np.asarray(centers[:n_samples * n_terms], dtype=np.float64).reshape(n_samples, n_terms, 2)
    scale = float(np.min(domain.L))
    sigma_x = rng.uniform(SECTION45_GAUSSIAN_SIGMA_RANGE[0] * scale, SECTION45_GAUSSIAN_SIGMA_RANGE[1] * scale, size=(n_samples, n_terms))
    sigma_y = rng.uniform(SECTION45_GAUSSIAN_SIGMA_RANGE[0] * scale, SECTION45_GAUSSIAN_SIGMA_RANGE[1] * scale, size=(n_samples, n_terms))
    amplitude = rng.uniform(SECTION45_GAUSSIAN_AMPLITUDE_RANGE[0], SECTION45_GAUSSIAN_AMPLITUDE_RANGE[1], size=(n_samples, n_terms))
    active_count = rng.integers(1, n_terms + 1, size=n_samples)
    active = (np.arange(n_terms, dtype=np.int64)[None, :] < active_count[:, None]).astype(np.float64)
    baseline = rng.uniform(0.5, 1.5, size=(n_samples, 1))
    return {'centers': centers, 'sigma_x': sigma_x, 'sigma_y': sigma_y, 'amplitude': amplitude, 'active': active, 'baseline': baseline}

def _slice_mms_parameters(parameters, start, stop):
    return {key: np.asarray(value)[int(start):int(stop)].copy() for key, value in parameters.items()}

def _evaluate_mms_family(domain, M, parameters, sample_chunk=4, point_chunk=131072, output_dtype=LGNN_NUMPY_DTYPE):
    """Evaluate u=b*w and analytic f=-Delta(b*w) for Gaussian mixtures."""
    M = int(M)
    X, Y, _, mask, h = cell_centered_grid(domain, M)
    b, bx, by, lap_b = _domain_factor_derivatives(domain, X, Y, mask)
    x = X.reshape(-1)
    y = Y.reshape(-1)
    mask_flat = mask.reshape(-1)
    n_samples = int(parameters['baseline'].shape[0])
    n_points = M * M
    output_dtype = np.dtype(output_dtype)
    u = np.empty((n_samples, n_points), dtype=output_dtype)
    f = np.empty_like(u)
    b_flat = b.reshape(-1)
    bx_flat = bx.reshape(-1)
    by_flat = by.reshape(-1)
    lap_b_flat = lap_b.reshape(-1)
    sample_chunk = max(1, int(sample_chunk))
    point_chunk = max(1, int(point_chunk))
    for i0 in range(0, n_samples, sample_chunk):
        i1 = min(i0 + sample_chunk, n_samples)
        cx = parameters['centers'][i0:i1, :, 0, None]
        cy = parameters['centers'][i0:i1, :, 1, None]
        sx = parameters['sigma_x'][i0:i1, :, None]
        sy = parameters['sigma_y'][i0:i1, :, None]
        amplitude = parameters['amplitude'][i0:i1, :, None] * parameters['active'][i0:i1, :, None]
        baseline = parameters['baseline'][i0:i1]
        for p0 in range(0, n_points, point_chunk):
            p1 = min(p0 + point_chunk, n_points)
            dx = x[None, None, p0:p1] - cx
            dy = y[None, None, p0:p1] - cy
            inv_sx2 = 1.0 / (sx * sx)
            inv_sy2 = 1.0 / (sy * sy)
            gaussian = amplitude * np.exp(-0.5 * (dx * dx * inv_sx2 + dy * dy * inv_sy2))
            w = baseline + np.sum(gaussian, axis=1)
            wx = np.sum(-dx * inv_sx2 * gaussian, axis=1)
            wy = np.sum(-dy * inv_sy2 * gaussian, axis=1)
            lap_w = np.sum(gaussian * (dx * dx * inv_sx2 * inv_sx2 - inv_sx2 + dy * dy * inv_sy2 * inv_sy2 - inv_sy2), axis=1)
            u_block = b_flat[None, p0:p1] * w
            f_block = -(lap_b_flat[None, p0:p1] * w + 2.0 * bx_flat[None, p0:p1] * wx + 2.0 * by_flat[None, p0:p1] * wy + b_flat[None, p0:p1] * lap_w)
            inside = mask_flat[p0:p1]
            u_block[:, ~inside] = 0.0
            f_block[:, ~inside] = 0.0
            u[i0:i1, p0:p1] = u_block.astype(output_dtype, copy=False)
            f[i0:i1, p0:p1] = f_block.astype(output_dtype, copy=False)
    inside_f = f[:, mask_flat]
    means = np.mean(inside_f, axis=1)
    rms = np.sqrt(np.mean(inside_f * inside_f, axis=1))
    ratios = np.abs(means) / np.maximum(rms, 1e-300)
    if float(np.min(ratios)) < SECTION44_SOURCE_MEAN_RMS_MIN:
        raise RuntimeError(f'{domain.name} Section-4.5 Gaussian family contains a numerically mean-zero source: min |mean|/rms={float(np.min(ratios)):.3e}.')
    return {'X': X, 'Y': Y, 'mask': mask, 'h': h, 'u': torch.from_numpy(u.reshape(n_samples, M, M)), 'f': torch.from_numpy(f.reshape(n_samples, M, M)), 'source_mean_min_abs_over_rms': float(np.min(ratios))}

def generate_geofno_dataset(domain, M=GEOFNO_DEFAULT_GRID, n_train=GEOFNO_N_TRAIN, n_val=GEOFNO_N_VAL, n_test=GEOFNO_N_TEST, seed=SEED):
    t0 = time.perf_counter()
    total = int(n_train + n_val + n_test)
    parameters = _sample_mms_parameters(domain, total, SECTION45_GAUSSIAN_MAX, seed)
    fields = _evaluate_mms_family(domain, int(M), parameters, output_dtype=GEOFNO_NUMPY_DTYPE)
    mask_flat = fields['mask'].reshape(-1)
    points = np.column_stack([fields['X'].reshape(-1), fields['Y'].reshape(-1)])
    coords = domain.normalize(points[mask_flat]).astype(np.float32)
    f_points = fields['f'].reshape(total, -1)[:, mask_flat]
    u_points = fields['u'].reshape(total, -1)[:, mask_flat]
    training_point_index = np.arange(coords.shape[0], dtype=np.int64)
    train_slice = slice(0, n_train)
    val_slice = slice(n_train, n_train + n_val)
    test_slice = slice(n_train + n_val, total)
    f_mean = float(f_points[train_slice].mean())
    f_std = max(float(f_points[train_slice].std()), 1e-12)
    u_mean = float(u_points[train_slice].mean())
    u_std = max(float(u_points[train_slice].std()), 1e-12)
    return {'domain_name': str(domain.name), 'M': int(M), 'coords': torch.from_numpy(coords), 'training_point_index': torch.from_numpy(training_point_index), 'mask': fields['mask'], 'f_train': f_points[train_slice].contiguous(), 'u_train': u_points[train_slice].contiguous(), 'f_val': f_points[val_slice].contiguous(), 'u_val': u_points[val_slice].contiguous(), 'f_test': f_points[test_slice].contiguous(), 'u_test': u_points[test_slice].contiguous(), 'f_test_grid': fields['f'][test_slice].contiguous(), 'u_test_grid': fields['u'][test_slice].contiguous(), 'test_parameters': _slice_mms_parameters(parameters, n_train + n_val, total), 'f_mean': f_mean, 'f_std': f_std, 'u_mean': u_mean, 'u_std': u_std, 'n_train': int(n_train), 'n_val': int(n_val), 'n_test': int(n_test), 'n_points': int(coords.shape[0]), 'n_training_points': int(training_point_index.size), 'physical_training_grid_M': int(M), 'latent_grid_M': int(M), 'generation_time_s': time.perf_counter() - t0, 'source_mean_min_abs_over_rms': fields['source_mean_min_abs_over_rms']}

def _geofno_relative_loss(pred, target):
    numerator = torch.linalg.vector_norm(pred - target, dim=1)
    denominator = torch.clamp(torch.linalg.vector_norm(target, dim=1), min=1e-12)
    return torch.mean(numerator / denominator)

def evaluate_official_geofno(entry, dataset):
    model, iphi = (entry['model'], entry['iphi'])
    batch_size = int(entry['micro_batch_size'])
    f_host = dataset['f_test'].contiguous()
    with torch.no_grad():
        warm = f_host[:batch_size].to(DEVICE)
        _ = _geofno_forward_full(model, iphi, warm, dataset)
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    device_times, end_times = ([], [])
    prediction_cpu = None
    for _ in range(SECTION45_REPEATS):
        end_t0 = time.perf_counter()
        parts = []
        device_t0 = time.perf_counter()
        with torch.no_grad():
            for i0 in range(0, dataset['n_test'], batch_size):
                f_batch = f_host[i0:i0 + batch_size].to(DEVICE, non_blocking=True)
                parts.append(_geofno_forward_full(model, iphi, f_batch, dataset))
        if DEVICE.type == 'cuda':
            torch.cuda.synchronize()
        device_times.append(time.perf_counter() - device_t0)
        prediction_cpu = torch.cat(parts).detach().cpu()
        end_times.append(time.perf_counter() - end_t0)
    stats = _error_summary(prediction_cpu.numpy(), dataset['u_test'].numpy())
    stats.update({'device_time_per_sample_s': float(np.mean(device_times) / dataset['n_test']), 'end_to_end_time_per_sample_s': float(np.mean(end_times) / dataset['n_test'])})
    return (prediction_cpu, stats)

def build_cellface_fdm_amg(domain, M):
    """Cell-centered -Delta with zero data on every exposed cell face."""
    if pyamg is None:
        raise RuntimeError('pyamg is required for Section 4.5.')
    from scipy.sparse import csr_matrix
    X, Y, points, mask, h = cell_centered_grid(domain, int(M))
    inside = np.flatnonzero(mask.reshape(-1))
    id_map = -np.ones(M * M, dtype=np.int64)
    id_map[inside] = np.arange(inside.size)
    rows, cols, values = ([], [], [])
    inv_h2 = 1.0 / (h * h)
    t0 = time.perf_counter()
    for row, flat_id in enumerate(inside):
        iy, ix = divmod(int(flat_id), int(M))
        exposed_faces = 0
        for jy, jx in ((iy - 1, ix), (iy + 1, ix), (iy, ix - 1), (iy, ix + 1)):
            if 0 <= jy < M and 0 <= jx < M and (id_map[jy * M + jx] >= 0):
                rows.append(row)
                cols.append(int(id_map[jy * M + jx]))
                values.append(-inv_h2)
            else:
                exposed_faces += 1
        rows.append(row)
        cols.append(row)
        values.append((4.0 + exposed_faces) * inv_h2)
    matrix = csr_matrix((values, (rows, cols)), shape=(inside.size, inside.size))
    assembly_time = time.perf_counter() - t0
    t1 = time.perf_counter()
    hierarchy = pyamg.ruge_stuben_solver(matrix)
    setup_time = time.perf_counter() - t1
    return {'M': int(M), 'X': X, 'Y': Y, 'points': points, 'mask': mask, 'h': h, 'inside_ids': inside, 'A': matrix, 'hierarchy': hierarchy, 'assembly_time_s': assembly_time, 'setup_time_s': setup_time, 'offline_time_s': assembly_time + setup_time, 'nnz': int(matrix.nnz)}

def solve_cellface_amg(system, source_grid):
    rhs = np.asarray(source_grid, dtype=np.float64).reshape(-1)[system['inside_ids']]
    t0 = time.perf_counter()
    solution = system['hierarchy'].solve(rhs, tol=1e-10, maxiter=200, accel='cg')
    elapsed = time.perf_counter() - t0
    full = np.zeros(system['M'] * system['M'], dtype=np.float64)
    full[system['inside_ids']] = solution
    return (full.reshape(system['M'], system['M']), elapsed)

def benchmark_amg_batch(system, source_batch):
    source_np = np.asarray(source_batch, dtype=np.float64)
    repeat_times = []
    predictions = None
    for _ in range(SECTION45_REPEATS):
        t0 = time.perf_counter()
        predictions = np.stack([solve_cellface_amg(system, f)[0] for f in source_np])
        repeat_times.append(time.perf_counter() - t0)
    return (predictions, float(np.mean(repeat_times) / len(source_np)))

def _geofno_domain_scope(dataset):
    """Identity of the geometry owned by one domain-specific Geo-FNO run."""
    return (str(dataset['domain_name']), int(dataset['M']), int(dataset['n_points']))

def _release_geofno_domain_cache(dataset):
    """Release geometry tensors before moving to a different domain."""
    dataset.pop('_coords_device', None)
    dataset.pop('_coords_device_scope', None)

def _geofno_coordinates(dataset, f_points, coords=None):
    if coords is not None:
        return coords
    scope = _geofno_domain_scope(dataset)
    cached = dataset.get('_coords_device')
    cached_scope = dataset.get('_coords_device_scope')
    if cached is None or cached_scope != scope or cached.device != f_points.device or (cached.dtype != f_points.dtype):
        cached = dataset['coords'].to(device=f_points.device, dtype=f_points.dtype, non_blocking=True)
        dataset['_coords_device'] = cached
        dataset['_coords_device_scope'] = scope
    return cached

def _geofno_shared_basis(layer, mapped_single, inverse=False):
    """One basis shared only by samples from the current domain and batch."""
    if mapped_single.ndim != 3 or mapped_single.shape[0] != 1:
        raise ValueError('Shared Geo-FNO geometry must have shape (1, N, 2).')
    mapped = mapped_single[0]
    k1 = layer.k_x1.to(device=mapped.device, dtype=mapped.dtype)
    k2 = layer.k_x2.to(device=mapped.device, dtype=mapped.dtype)
    phase = mapped[:, 0, None, None] * k1[None] + mapped[:, 1, None, None] * k2[None]
    sign = 2j if inverse else -2j
    return torch.exp(sign * math.pi * phase)

def _geofno_encode(model, iphi, f_points, dataset, coords=None):
    """Encode a full physical source grid with a single shared geometry basis.

    The official lifting is linear in [f, x, y]. Splitting its source-dependent
    and geometry-only terms is algebraically exact and removes the redundant
    width-fold transform of the scalar source channel.
    """
    coords_full = _geofno_coordinates(dataset, f_points, coords=coords)
    mapped_single = iphi(coords_full.unsqueeze(0))
    basis_forward = _geofno_shared_basis(model.conv0, mapped_single, inverse=False)
    f_normalized = (f_points - dataset['f_mean']) / dataset['f_std']
    lift_weight = model.fc0.weight
    lift_bias = model.fc0.bias
    source_modes = torch.einsum('bn,nxy->bxy', f_normalized.to(torch.cfloat), basis_forward)
    static_lift = torch.nn.functional.linear(coords_full, lift_weight[:, 1:], lift_bias)
    static_modes = torch.einsum('nc,nxy->cxy', static_lift.to(torch.cfloat), basis_forward)
    lifted_modes = source_modes[:, None] * lift_weight[:, 0].to(torch.cfloat).view(1, -1, 1, 1) + static_modes[None]
    conv0 = model.conv0
    factor1 = conv0.compl_mul2d(lifted_modes[:, :, :conv0.modes1, :conv0.modes2], conv0.weights1)
    factor2 = conv0.compl_mul2d(lifted_modes[:, :, -conv0.modes1:, :conv0.modes2], conv0.weights2)
    latent_ft = torch.zeros(f_points.shape[0], conv0.out_channels, conv0.s1, conv0.s2 // 2 + 1, dtype=torch.cfloat, device=f_points.device)
    latent_ft[:, :, :conv0.modes1, :conv0.modes2] = factor1
    latent_ft[:, :, -conv0.modes1:, :conv0.modes2] = factor2
    grid = model.get_grid(f_points.shape[0], f_points.device, f_points.dtype).permute(0, 3, 1, 2)
    hidden = torch.nn.functional.gelu(torch.fft.irfft2(latent_ft, s=(conv0.s1, conv0.s2)) + model.b0(grid))
    hidden = torch.nn.functional.gelu(model.conv1(hidden) + model.w1(hidden) + model.b1(grid))
    hidden = torch.nn.functional.gelu(model.conv2(hidden) + model.w2(hidden) + model.b2(grid))
    hidden = torch.nn.functional.gelu(model.conv3(hidden) + model.w3(hidden) + model.b3(grid))
    return (hidden, coords_full, mapped_single)

def _geofno_decode(model, hidden, coords_out, mapped_out_single):
    """Decode latent features at an arbitrary subset of the common M-grid."""
    conv4 = model.conv4
    hidden_ft = torch.fft.rfft2(hidden)
    factor1 = conv4.compl_mul2d(hidden_ft[:, :, :conv4.modes1, :conv4.modes2], conv4.weights1)
    factor2 = conv4.compl_mul2d(hidden_ft[:, :, -conv4.modes1:, :conv4.modes2], conv4.weights2)
    compact_modes = torch.cat([factor1, factor2], dim=-2)
    reflected_modes = compact_modes[..., 1:].flip(-1, -2).conj()
    full_modes = torch.cat([compact_modes, reflected_modes], dim=-1)
    basis_inverse = _geofno_shared_basis(conv4, mapped_out_single, inverse=True)
    output = torch.einsum('bcxy,nxy->bcn', full_modes, basis_inverse).real
    coords_batch = coords_out.unsqueeze(0).expand(hidden.shape[0], -1, -1)
    output = output + model.b4(coords_batch.permute(0, 2, 1))
    output = output.permute(0, 2, 1)
    output = model.fc2(torch.nn.functional.gelu(model.fc1(output))).squeeze(-1)
    return output

def _geofno_forward(model, iphi, f_points, dataset, coords=None, output_index=None):
    """Matched-grid forward with optional spatial output mini-batching."""
    hidden, coords_full, mapped_single = _geofno_encode(model, iphi, f_points, dataset, coords=coords)
    if output_index is None:
        coords_out = coords_full
        mapped_out = mapped_single
    else:
        output_index = output_index.to(device=coords_full.device, dtype=torch.long)
        coords_out = coords_full.index_select(0, output_index)
        mapped_out = mapped_single.index_select(1, output_index)
    prediction = _geofno_decode(model, hidden, coords_out, mapped_out)
    return prediction * dataset['u_std'] + dataset['u_mean']

def _geofno_forward_full(model, iphi, f_points, dataset, coords=None, decode_chunk=GEOFNO_DECODE_CHUNK):
    """Full-grid output with one encoder pass and memory-bounded decoding."""
    hidden, coords_full, mapped_single = _geofno_encode(model, iphi, f_points, dataset, coords=coords)
    n_points = int(coords_full.shape[0])
    chunk = max(1, min(int(decode_chunk), n_points))
    outputs = []
    for j0 in range(0, n_points, chunk):
        j1 = min(j0 + chunk, n_points)
        outputs.append(_geofno_decode(model, hidden, coords_full[j0:j1], mapped_single[:, j0:j1]))
    prediction = torch.cat(outputs, dim=1)
    return prediction * dataset['u_std'] + dataset['u_mean']

def _geofno_checkpoint_signature(dataset, micro_batch_size, seed):
    return {'domain': str(dataset['domain_name']), 'M': int(dataset['M']), 'n_train': int(dataset['n_train']), 'n_val': int(dataset['n_val']), 'n_points': int(dataset['n_points']), 'n_training_points': int(dataset['n_training_points']), 'micro_batch_size': int(micro_batch_size), 'seed': int(seed), 'modes': int(GEOFNO_MODES), 'width': int(GEOFNO_WIDTH), 'latent_size': int(dataset['latent_grid_M']), 'physical_training_grid_M': int(dataset['physical_training_grid_M']), 'geometry_scope': str(GEOFNO_GEOMETRY_SCOPE), 'training_protocol': 'fresh_epoch1_per_domain_v1'}

def _geofno_checkpoint_path(dataset, micro_batch_size, seed):
    name = f"{dataset['domain_name']}_M{int(dataset['M'])}_seed{int(seed)}_mb{int(micro_batch_size)}.pt"
    return Path(GEOFNO_CHECKPOINT_DIR) / name

def _load_geofno_checkpoint(path, signature):
    if not GEOFNO_RESUME_CHECKPOINT or not Path(path).exists():
        return None
    try:
        checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=DEVICE)
    if checkpoint.get('signature') != signature:
        print(f'[4.5/Geo-FNO] ignoring incompatible checkpoint: {path}')
        return None
    return checkpoint

def _save_geofno_checkpoint(path, state):
    if not GEOFNO_ENABLE_CHECKPOINT:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, temporary)
    temporary.replace(path)

def _full_geofno_validation_loss(model, iphi, dataset, micro_batch_size):
    """Full matched-grid confirmation before target-based early stopping."""
    n_samples = min(int(GEOFNO_FULL_VALIDATION_SAMPLES), int(dataset['n_val']))
    total = torch.zeros((), device=DEVICE, dtype=torch.float64)
    with torch.no_grad():
        for i0 in range(0, n_samples, int(micro_batch_size)):
            i1 = min(i0 + int(micro_batch_size), n_samples)
            f_batch = dataset['f_val'][i0:i1].to(DEVICE, non_blocking=True)
            u_batch = dataset['u_val'][i0:i1].to(DEVICE, non_blocking=True)
            pred = _geofno_forward_full(model, iphi, f_batch, dataset)
            total += _geofno_relative_loss(pred, u_batch).detach().double() * (i1 - i0)
            del f_batch, u_batch, pred
    return float((total / max(n_samples, 1)).item())

def _train_geofno_once(dataset, micro_batch_size, seed):
    """Official Geo-FNO with spatial subsampling, early stopping, and resume."""
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    offline_start = time.perf_counter()
    torch.manual_seed(seed)
    if DEVICE.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(DEVICE)
        torch.backends.cuda.matmul.allow_tf32 = True
    latent_grid_M = int(dataset['latent_grid_M'])
    physical_training_grid_M = int(dataset['physical_training_grid_M'])
    if latent_grid_M != int(dataset['M']) or physical_training_grid_M != int(dataset['M']):
        raise RuntimeError('Geo-FNO training, latent, and inference grids must use the same M.')
    if int(dataset['n_training_points']) != int(dataset['n_points']):
        raise RuntimeError('Matched-grid Geo-FNO training must use every active physical point.')
    model = OfficialGeoFNO2d(GEOFNO_MODES, GEOFNO_MODES, GEOFNO_WIDTH, in_channels=3, out_channels=1, s1=latent_grid_M, s2=latent_grid_M).to(DEVICE).float()
    iphi = OfficialGeoIPHI(width=GEOFNO_WIDTH).to(DEVICE).float()
    parameters = list(model.parameters()) + list(iphi.parameters())
    optimizer = torch.optim.Adam(parameters, lr=GEOFNO_LEARNING_RATE, weight_decay=GEOFNO_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=GEOFNO_STEP_SIZE, gamma=GEOFNO_GAMMA)
    point_index = dataset['training_point_index'].to(torch.long)
    f_train = dataset['f_train'].index_select(1, point_index).to(DEVICE, non_blocking=True)
    u_train = dataset['u_train'].index_select(1, point_index).to(DEVICE, non_blocking=True)
    f_val = dataset['f_val'].index_select(1, point_index).to(DEVICE, non_blocking=True)
    u_val = dataset['u_val'].index_select(1, point_index).to(DEVICE, non_blocking=True)
    training_coords = dataset['coords'].index_select(0, point_index).to(device=DEVICE, dtype=f_train.dtype, non_blocking=True)
    n_spatial_points = int(training_coords.shape[0])
    validation_count = min(int(GEOFNO_VALIDATION_OUTPUT_CHUNK), n_spatial_points)
    validation_point_index = torch.linspace(0, n_spatial_points - 1, validation_count, device=DEVICE).round().to(torch.long).unique(sorted=True)
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    accumulation = max(1, int(math.ceil(GEOFNO_BATCH_SIZE / micro_batch_size)))
    best_val = math.inf
    best_epoch = 0
    best_model, best_iphi = (None, None)
    history = []
    optimizer_steps = 0
    bad_validation_checks = 0
    start_epoch = 1
    prior_offline_time = 0.0
    prior_optimization_time = 0.0
    resumed = False
    stop_reason = 'max_epochs'
    signature = _geofno_checkpoint_signature(dataset, micro_batch_size, seed)
    checkpoint_path = _geofno_checkpoint_path(dataset, micro_batch_size, seed)
    if not GEOFNO_RESUME_CHECKPOINT:
        if checkpoint_path.exists():
            checkpoint_path.unlink()
            print(f"[4.5/Geo-FNO] removed stale checkpoint for {dataset['domain_name']}: {checkpoint_path}")
        print(f"[4.5/Geo-FNO] fresh per-domain model for {dataset['domain_name']}; starting from epoch 1.")
    checkpoint = _load_geofno_checkpoint(checkpoint_path, signature)
    if checkpoint is not None:
        model.load_state_dict(checkpoint['model'])
        iphi.load_state_dict(checkpoint['iphi'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        start_epoch = int(checkpoint['epoch']) + 1
        best_val = float(checkpoint['best_val'])
        best_epoch = int(checkpoint['best_epoch'])
        best_model = checkpoint['best_model']
        best_iphi = checkpoint['best_iphi']
        history = list(checkpoint['history'])
        optimizer_steps = int(checkpoint['optimizer_steps'])
        bad_validation_checks = int(checkpoint['bad_validation_checks'])
        prior_offline_time = float(checkpoint['offline_elapsed_s'])
        prior_optimization_time = float(checkpoint['optimization_elapsed_s'])
        resumed = True
        validation_metric_changed = bool(history and 'validation_output_points' not in history[-1])
        if validation_metric_changed:
            best_val = math.inf
            best_epoch = 0
            best_model = None
            best_iphi = None
            bad_validation_checks = 0
        print(f"[4.5/Geo-FNO] resumed {dataset['domain_name']} from epoch {start_epoch - 1}: {checkpoint_path}")
        if validation_metric_changed:
            print('[4.5/Geo-FNO] retained checkpoint weights and optimizer, but reset early-stopping statistics for the optimized spatial-validation metric.')
    del checkpoint
    optimization_start = time.perf_counter()

    def checkpoint_state(epoch):
        return {'signature': signature, 'epoch': int(epoch), 'model': _cpu_state_dict(model), 'iphi': _cpu_state_dict(iphi), 'optimizer': _cpu_state_value(optimizer.state_dict()), 'scheduler': _cpu_state_value(scheduler.state_dict()), 'best_val': float(best_val), 'best_epoch': int(best_epoch), 'best_model': best_model, 'best_iphi': best_iphi, 'history': history, 'optimizer_steps': int(optimizer_steps), 'bad_validation_checks': int(bad_validation_checks), 'offline_elapsed_s': float(prior_offline_time + time.perf_counter() - offline_start), 'optimization_elapsed_s': float(prior_optimization_time + time.perf_counter() - optimization_start)}
    last_epoch = start_epoch - 1
    for epoch in range(start_epoch, GEOFNO_EPOCHS + 1):
        last_epoch = epoch
        epoch_start = time.perf_counter()
        model.train()
        iphi.train()
        optimizer.zero_grad(set_to_none=True)
        permutation = torch.randperm(dataset['n_train'], device=DEVICE)
        running = torch.zeros((), device=DEVICE, dtype=torch.float64)
        count = 0
        n_steps = int(math.ceil(dataset['n_train'] / micro_batch_size))
        for step, i0 in enumerate(range(0, dataset['n_train'], micro_batch_size), start=1):
            index = permutation[i0:i0 + micro_batch_size]
            f_batch = f_train[index]
            u_batch = u_train[index]
            output_count = min(int(GEOFNO_TRAIN_OUTPUT_CHUNK), n_spatial_points)
            if output_count < n_spatial_points:
                output_index = torch.randperm(n_spatial_points, device=DEVICE)[:output_count]
                target_batch = u_batch.index_select(1, output_index)
            else:
                output_index = None
                target_batch = u_batch
            pred = _geofno_forward(model, iphi, f_batch, dataset, coords=training_coords, output_index=output_index)
            loss = _geofno_relative_loss(pred, target_batch)
            (loss / accumulation).backward()
            if step % accumulation == 0 or step == n_steps:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
            running += loss.detach().double() * f_batch.shape[0]
            count += int(f_batch.shape[0])
        scheduler.step()
        train_loss = float((running / max(count, 1)).item())
        validate_now = epoch == 1 or epoch % int(GEOFNO_VALIDATE_EVERY) == 0 or epoch == GEOFNO_EPOCHS
        val_loss = np.nan
        full_val_loss = np.nan
        should_stop = False
        if validate_now:
            model.eval()
            iphi.eval()
            val_running = torch.zeros((), device=DEVICE, dtype=torch.float64)
            with torch.no_grad():
                for i0 in range(0, dataset['n_val'], micro_batch_size):
                    f_batch = f_val[i0:i0 + micro_batch_size]
                    u_batch = u_val[i0:i0 + micro_batch_size]
                    val_running += _geofno_relative_loss(_geofno_forward(model, iphi, f_batch, dataset, coords=training_coords, output_index=validation_point_index), u_batch.index_select(1, validation_point_index)).detach().double() * f_batch.shape[0]
            val_loss = float((val_running / max(dataset['n_val'], 1)).item())
            old_best = best_val
            meaningful_delta = max(float(GEOFNO_EARLY_STOP_ABS_DELTA), float(GEOFNO_EARLY_STOP_REL_DELTA) * (old_best if math.isfinite(old_best) else 0.0))
            if val_loss < best_val:
                best_val = val_loss
                best_epoch = epoch
                best_model = _cpu_state_dict(model)
                best_iphi = _cpu_state_dict(iphi)
            if not math.isfinite(old_best) or val_loss < old_best - meaningful_delta:
                bad_validation_checks = 0
            else:
                bad_validation_checks += 1
            if epoch >= int(GEOFNO_EARLY_STOP_MIN_EPOCHS) and val_loss <= float(GEOFNO_EARLY_STOP_TARGET):
                full_val_loss = _full_geofno_validation_loss(model, iphi, dataset, micro_batch_size)
                if full_val_loss <= float(GEOFNO_EARLY_STOP_TARGET):
                    best_val = val_loss
                    best_epoch = epoch
                    best_model = _cpu_state_dict(model)
                    best_iphi = _cpu_state_dict(iphi)
                    stop_reason = 'full_grid_target_reached'
                    should_stop = True
            if not should_stop and epoch >= int(GEOFNO_EARLY_STOP_MIN_EPOCHS) and (bad_validation_checks >= int(GEOFNO_EARLY_STOP_PATIENCE_CHECKS)):
                stop_reason = 'validation_patience_exhausted'
                should_stop = True
        epoch_time_s = float(time.perf_counter() - epoch_start)
        current_epoch_count = max(1, int(epoch - start_epoch + 1))
        mean_epoch_time_s = float((time.perf_counter() - optimization_start) / current_epoch_count)
        eta_s = float(0.0 if should_stop else (GEOFNO_EPOCHS - epoch) * mean_epoch_time_s)
        history.append({'epoch': int(epoch), 'train_rel_l2': train_loss, 'val_rel_l2': float(val_loss), 'full_grid_val_rel_l2': float(full_val_loss), 'learning_rate': float(optimizer.param_groups[0]['lr']), 'bad_validation_checks': int(bad_validation_checks), 'training_output_points': int(output_count), 'validation_output_points': int(validation_point_index.numel()), 'epoch_time_s': epoch_time_s, 'estimated_remaining_time_s': eta_s})
        if epoch == 1 or epoch % int(GEOFNO_PRINT_EVERY) == 0 or should_stop or (epoch == GEOFNO_EPOCHS):
            full_text = f', full_val={full_val_loss:.4e}' if np.isfinite(full_val_loss) else ''
            print(f'[4.5/Geo-FNO] epoch={epoch:4d}, train={train_loss:.4e}, val={val_loss:.4e}, best={best_val:.4e}@{best_epoch}{full_text}, bad_checks={bad_validation_checks}, epoch_s={epoch_time_s:.1f}, eta_min={eta_s / 60.0:.1f}')
        if GEOFNO_ENABLE_CHECKPOINT and (epoch % int(GEOFNO_CHECKPOINT_EVERY) == 0 or should_stop):
            _save_geofno_checkpoint(checkpoint_path, checkpoint_state(epoch))
        if should_stop:
            print(f'[4.5/Geo-FNO] early stop at epoch {epoch}: {stop_reason}.')
            break
    if best_model is None or best_iphi is None:
        raise RuntimeError('Geo-FNO did not produce a validation checkpoint.')
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    optimization_time = float(prior_optimization_time + time.perf_counter() - optimization_start)
    model.load_state_dict(best_model)
    iphi.load_state_dict(best_iphi)
    model.to(DEVICE).float().eval()
    iphi.to(DEVICE).float().eval()
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    offline_time = float(prior_offline_time + time.perf_counter() - offline_start)
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    return {'model': model, 'iphi': iphi, 'offline_time_s': offline_time, 'optimization_time_s': optimization_time, 'model_and_data_setup_time_s': float(max(0.0, offline_time - optimization_time)), 'best_val_loss': float(best_val), 'best_epoch': int(best_epoch), 'history': pd.DataFrame(history), 'n_parameters': int(geofno_count_params(model, iphi)), 'micro_batch_size': int(micro_batch_size), 'effective_batch_size': int(GEOFNO_BATCH_SIZE), 'gradient_accumulation_steps': int(accumulation), 'optimizer_steps': int(optimizer_steps), 'epochs_completed': int(last_epoch), 'training_points': int(dataset['n_training_points']), 'full_output_points': int(dataset['n_points']), 'physical_training_grid_M': int(physical_training_grid_M), 'latent_grid_M': int(latent_grid_M), 'early_stop_reason': str(stop_reason), 'resumed_from_checkpoint': bool(resumed), 'validation_interval': int(GEOFNO_VALIDATE_EVERY), 'training_output_points_per_step': int(min(GEOFNO_TRAIN_OUTPUT_CHUNK, dataset['n_points'])), 'validation_output_points': int(validation_point_index.numel()), 'shared_geometry_basis': True, 'geometry_scope': f"{GEOFNO_GEOMETRY_SCOPE}:{dataset['domain_name']}:M{int(dataset['M'])}", 'fresh_start_epoch': 1, 'peak_cuda_memory_gib': float(torch.cuda.max_memory_allocated(DEVICE) / 1024 ** 3) if DEVICE.type == 'cuda' else np.nan}

def train_official_geofno(dataset, seed=SEED):
    """OOM-safe official Geo-FNO retry loop with resumable early stopping."""
    import gc
    if int(dataset['M']) <= 0:
        raise ValueError('Geo-FNO requires a positive matched comparison grid M.')
    candidates = list(dict.fromkeys([GEOFNO_BATCH_SIZE, 10, 5, 2, 1]))
    last_message = None
    for micro_batch in candidates:
        try:
            print(f"[4.5/Geo-FNO] official commit={GEOFNO_OFFICIAL_COMMIT[:12]}, full_points={dataset['n_points']}, physical_grid={dataset['physical_training_grid_M']}x{dataset['physical_training_grid_M']}, latent_grid={dataset['latent_grid_M']}x{dataset['latent_grid_M']}, training_points={dataset['n_training_points']}, output_chunk={min(GEOFNO_TRAIN_OUTPUT_CHUNK, dataset['n_points'])}, micro_batch={micro_batch}, validate_every={GEOFNO_VALIDATE_EVERY}, target={GEOFNO_EARLY_STOP_TARGET:.2e}, geometry_scope={GEOFNO_GEOMETRY_SCOPE}:{dataset['domain_name']}, fresh_start=epoch1")
            return _train_geofno_once(dataset, micro_batch, seed)
        except torch.OutOfMemoryError as exc:
            last_message = str(exc).splitlines()[0]
            print(f'[4.5/Geo-FNO] OOM at micro_batch={micro_batch}; releasing the failed model and retrying a smaller batch.')
            del exc
            gc.collect()
            if DEVICE.type == 'cuda':
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
    raise RuntimeError(f'Geo-FNO could not fit on the available GPU. Last CUDA error: {last_message}') from None

def _section45_fft_lag_axes(M, pid, device, dtype):
    """Section-local lag axes; independent of the Section 4.4 evaluator."""
    pad = 2 * int(M)
    dx_hat = 1.0 / float(M)
    axis_signed = torch.fft.fftfreq(pad, d=1.0 / pad).to(device=device, dtype=dtype) * dx_hat
    axis_positive = torch.arange(pad, device=device, dtype=dtype) * dx_hat
    sx = 1 if int(pid) in (0, 2) else -1
    sy = 1 if int(pid) in (0, 1) else -1
    return (axis_signed if sx == 1 else axis_positive, axis_signed if sy == 1 else axis_positive, (sx, sy))

def _single_fft_lag_axes(domain, M, pid, device, dtype):
    """Compatibility wrapper retained inside Section 4.5 itself."""
    del domain
    return _section45_fft_lag_axes(M, pid, device, dtype)

def _section45_build_virtual_source_flat_batch(f_map, sign):
    """Place one reflected source batch on the 2M x 2M padded GPU grid."""
    batch, ny, nx = f_map.shape
    out = torch.zeros((batch, 2 * ny, 2 * nx), device=f_map.device, dtype=f_map.dtype)
    sx, sy = (int(sign[0]), int(sign[1]))
    ys = slice(0, ny) if sy == 1 else slice(ny, 2 * ny)
    xs = slice(0, nx) if sx == 1 else slice(nx, 2 * nx)
    block = f_map
    if sy == -1:
        block = torch.flip(block, dims=(1,))
    if sx == -1:
        block = torch.flip(block, dims=(2,))
    out[:, ys, xs] = block
    return out

def _section45_vectorized_cell_layout(domain, q, M):
    """Create source-cell IDs on GPU without a Python loop over q^2 cells."""
    M = int(M)
    q = int(q)
    _, _, _, mask_np, _ = cell_centered_grid(domain, M)
    domain_mask = torch.as_tensor(mask_np, device=DEVICE, dtype=torch.bool)
    axis = torch.arange(M, device=DEVICE, dtype=SECTION45_FAST_FFT_DTYPE)
    axis = torch.clamp(torch.floor((axis + 0.5) * q / M).to(torch.long), 0, q - 1)
    cell_ids = axis[None, :] * q + axis[:, None]
    active_ids = torch.unique(cell_ids[domain_mask], sorted=True)
    cells = torch.stack([torch.div(active_ids, q, rounding_mode='floor'), torch.remainder(active_ids, q)], dim=1)
    return (cell_ids, active_ids, cells, domain_mask)

def _section45_batched_kernel_bank(model, domain, M, cells, kernels):
    """Build the kernel bank with batched GPU rFFT calls over source cells."""
    M = int(M)
    pad = 2 * M
    q = int(model.q)
    work_dtype = SECTION45_FAST_FFT_DTYPE
    m = torch.as_tensor(exterior_m_list(q, model.K, domain=domain), device=DEVICE, dtype=torch.long)
    if int(m.shape[0]) != int(model.n_img):
        raise RuntimeError(f'Section 4.5 image count mismatch: metadata={m.shape[0]}, model={model.n_img}.')
    rx = cells[:, 0]
    ry = cells[:, 1]
    if model.alpha_mode == 'cellwise':
        alpha = model._image_alpha_cell[ry, rx].to(dtype=work_dtype)
    else:
        alpha = model.image_alpha.to(dtype=work_dtype).unsqueeze(0).expand(len(cells), -1)
    element_bytes = torch.empty((), dtype=work_dtype).element_size()
    spatial_bytes = max(1, pad * pad * element_bytes)
    free_bytes = torch.cuda.mem_get_info(DEVICE)[0] if DEVICE.type == 'cuda' else 2 ** 30
    memory_budget = max(spatial_bytes * 6, int(0.08 * free_bytes))
    cell_batch = max(1, min(int(FFT_CELL_BATCH), int(memory_budget // max(6 * spatial_bytes, 1))))
    dx_phys = float(domain.L[0]) / float(M)
    dy_phys = float(domain.L[1]) / float(M)
    effective_radius = math.sqrt(dx_phys * dy_phys / math.pi)
    singular_average = -1.0 / (2.0 * math.pi) * (math.log(max(effective_radius, 1e-14)) - 0.5)
    with torch.no_grad():
        for pid in range(4):
            x_axis, y_axis, _ = _section45_fft_lag_axes(M, pid, DEVICE, work_dtype)
            base_kernel = None
            if pid == 0:
                radius = torch.sqrt((float(domain.L[0]) * x_axis[None, :]) ** 2 + (float(domain.L[1]) * y_axis[:, None]) ** 2)
                base_kernel = phi_laplace_torch(radius)
                base_kernel[0, 0] = singular_average
                del radius
            pid_x = int(pid & 1)
            pid_y = int(pid >> 1 & 1)
            for parity_x in range(2):
                for parity_y in range(2):
                    group = torch.nonzero((torch.remainder(rx, 2) == parity_x) & (torch.remainder(ry, 2) == parity_y), as_tuple=False).reshape(-1)
                    if group.numel() == 0:
                        continue
                    wanted_m_x = (parity_x + pid_x) % 2
                    wanted_m_y = (parity_y + pid_y) % 2
                    term_ids = torch.nonzero((torch.remainder(m[:, 0], 2) == wanted_m_x) & (torch.remainder(m[:, 1], 2) == wanted_m_y), as_tuple=False).reshape(-1)
                    for c0 in range(0, int(group.numel()), cell_batch):
                        selected = group[c0:c0 + cell_batch]
                        selected_cells = cells[selected]
                        selected_alpha = alpha[selected]
                        count = int(selected.numel())
                        if base_kernel is None:
                            kernel_grid = torch.zeros((count, pad, pad), device=DEVICE, dtype=work_dtype)
                        else:
                            kernel_grid = base_kernel.unsqueeze(0).expand(count, -1, -1).clone()
                        if term_ids.numel():
                            selected_m = m[term_ids]
                            difference = selected_m.unsqueeze(0) - selected_cells.unsqueeze(1)
                            even = torch.remainder(difference, 2) == 0
                            tau = torch.where(even, (selected_m.unsqueeze(0) - selected_cells.unsqueeze(1)).to(work_dtype) / float(q), (selected_m.unsqueeze(0) + selected_cells.unsqueeze(1) + 1).to(work_dtype) / float(q))
                            weights = selected_alpha[:, term_ids]
                            bytes_per_term = max(1, 4 * count * spatial_bytes)
                            term_chunk = max(1, min(8, int(memory_budget // bytes_per_term)))
                            for j0 in range(0, int(term_ids.numel()), term_chunk):
                                j1 = min(j0 + term_chunk, int(term_ids.numel()))
                                dx = x_axis[None, None, None, :] - tau[:, j0:j1, 0][:, :, None, None]
                                dy = y_axis[None, None, :, None] - tau[:, j0:j1, 1][:, :, None, None]
                                radius = torch.sqrt((float(domain.L[0]) * dx) ** 2 + (float(domain.L[1]) * dy) ** 2)
                                values = phi_laplace_torch(radius)
                                kernel_grid.add_(torch.sum(values * weights[:, j0:j1, None, None], dim=1))
                                del dx, dy, radius, values
                            del difference, even, tau, weights
                        kernels[pid, selected] = torch.fft.rfft2(kernel_grid, dim=(-2, -1)).to(kernels.dtype)
                        del kernel_grid
            del x_axis, y_axis, base_kernel
    return int(cell_batch)

def build_fast_cellwise_fft_plan(model, domain, M):
    """Build a float64 kernel bank with vectorized masks and batched GPU rFFT."""
    import gc
    if SECTION45_SOLVER != 'box_mfs_svd_arnoldi' or S_STAR != SECTION45_SOLVER:
        raise RuntimeError('Section 4.5 requires the configured GPU MFS-SVD solver.')
    backend = str(getattr(model, 'solver_backend', ''))
    if 'mfs_svd' not in backend:
        raise RuntimeError(f'Section 4.5 received a non-MFS-SVD model: {backend!r}.')
    if DEVICE.type != 'cuda':
        raise RuntimeError('The Section 4.5 fast path requires a CUDA device.')
    M = int(M)
    cell_ids, active_ids, cells, domain_mask = _section45_vectorized_cell_layout(domain, model.q, M)
    complex_bytes = 8 if SECTION45_FAST_FFT_DTYPE == torch.float32 else 16
    frequency_width = M + 1
    estimate = int(4 * len(cells) * (2 * M) * frequency_width * complex_bytes)
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info(DEVICE)
    budget = SECTION45_KERNEL_MEMORY_FRACTION * free_bytes

    def memory_text(nbytes):
        if nbytes < 0.01 * 1024 ** 3:
            return f'{nbytes / 1024 ** 2:.2f} MiB'
        return f'{nbytes / 1024 ** 3:.2f} GiB'
    print(f"[4.5/LGNN memory] domain={domain.name}, q={model.q}, M={M}, active_cells={len(cells)}, precision={str(SECTION45_FAST_FFT_DTYPE).replace('torch.', '')}, rfft_kernel_bank={memory_text(estimate)}, free={memory_text(free_bytes)}, parity_fft={('fused' if SECTION45_FUSE_PARITY_FFT else 'separate')}, inference_cell_batch={SECTION45_FUSED_CELL_BATCH}")
    if estimate > budget:
        raise MemoryError(f'Selected real-FFT kernel bank needs {memory_text(estimate)}, but the configured budget is {memory_text(budget)}.')
    kernel_dtype = torch.complex64 if SECTION45_FAST_FFT_DTYPE == torch.float32 else torch.complex128
    kernels = torch.empty((4, len(cells), 2 * M, frequency_width), device=DEVICE, dtype=kernel_dtype)
    kernel_cell_batch = _section45_batched_kernel_bank(model, domain, M, cells, kernels)
    active_masks = cell_ids.unsqueeze(0) == active_ids[:, None, None]
    return {'M': M, 'active_cell_count': int(len(cells)), 'active_ids': active_ids, 'cells_tensor': cells, 'cell_ids': cell_ids, 'active_masks': active_masks, 'kernels': kernels, 'domain_mask': domain_mask.to(dtype=SECTION45_FAST_FFT_DTYPE), 'real_dtype': SECTION45_FAST_FFT_DTYPE, 'complex_dtype': kernel_dtype, 'frequency_width': frequency_width, 'estimated_kernel_bytes': estimate, 'transform': 'batched-gpu-rfft2/irfft2', 'parity_fft_mode': 'fused-batched-rfft2' if SECTION45_FUSE_PARITY_FFT else 'separate-parity-rfft2', 'kernel_cell_batch': int(kernel_cell_batch), 'coefficient_solver': backend}

def clear_section45_fft_plan_cache():
    """Release the one-entry resident FFT plan cache before memory-heavy work."""
    import gc
    _SECTION45_FFT_PLAN_CACHE.clear()
    gc.collect()
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

def _get_fast_cellwise_fft_plan(model, domain, M):
    """Return a one-entry cached plan and both full and incremental build costs."""
    key = (id(model), str(domain.name), int(model.q), int(model.K), int(M), str(SECTION45_FAST_FFT_DTYPE))
    cached = _SECTION45_FFT_PLAN_CACHE.get(key)
    if cached is not None:
        return (cached, True, 0.0)
    clear_section45_fft_plan_cache()
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    plan = build_fast_cellwise_fft_plan(model, domain, int(M))
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    build_time = time.perf_counter() - t0
    plan['build_time_s'] = float(build_time)
    plan['cache_key'] = key
    _SECTION45_FFT_PLAN_CACHE[key] = plan
    return (plan, False, float(build_time))

def apply_fast_cellwise_fft_batch(model, domain, source_batch, plan, sample_batch=8):
    """Apply a resident cellwise FFT plan entirely on the GPU.

    All q values fuse the four parity transforms into one batched cuFFT call.
    Cell chunking bounds the float64 temporary workspace.
    """
    M = plan['M']
    source = torch.as_tensor(source_batch, device=DEVICE, dtype=plan['real_dtype'])
    if source.ndim == 2:
        source = source.unsqueeze(0)
    outputs = []
    if SECTION45_FUSE_PARITY_FFT:
        cell_batch = max(1, min(int(FFT_CELL_BATCH), int(SECTION45_FUSED_CELL_BATCH)))
    else:
        cell_batch = max(1, int(FFT_CELL_BATCH))
    signs = (np.array([1.0, 1.0]), np.array([-1.0, 1.0]), np.array([1.0, -1.0]), np.array([-1.0, -1.0]))
    with torch.no_grad():
        for b0 in range(0, source.shape[0], int(sample_batch)):
            f_map = source[b0:b0 + int(sample_batch)] * plan['domain_mask'][None]
            batch = f_map.shape[0]
            if plan['active_cell_count'] == 1 and int(model.q) == 1:
                virtual = torch.stack([_section45_build_virtual_source_flat_batch(f_map, sign) for sign in signs], dim=0)
                source_hat = torch.fft.rfft2(virtual, dim=(-2, -1))
                u_hat = torch.sum(source_hat * plan['kernels'][:, 0].unsqueeze(1), dim=0)
                del virtual, source_hat
            else:
                u_hat = torch.zeros((batch, 2 * M, plan['frequency_width']), device=DEVICE, dtype=plan['complex_dtype'])
                for c0 in range(0, plan['active_cell_count'], cell_batch):
                    c1 = min(c0 + cell_batch, plan['active_cell_count'])
                    cell_masks = plan['active_masks'][c0:c1]
                    f_cells = f_map[:, None] * cell_masks[None]
                    flat = f_cells.reshape(-1, M, M)
                    if SECTION45_FUSE_PARITY_FFT:
                        virtual = torch.stack([_section45_build_virtual_source_flat_batch(flat, sign) for sign in signs], dim=0)
                        source_hat = torch.fft.rfft2(virtual, dim=(-2, -1)).reshape(4, batch, c1 - c0, 2 * M, plan['frequency_width'])
                        u_hat += torch.sum(source_hat * plan['kernels'][:, c0:c1].unsqueeze(1), dim=(0, 2))
                        del virtual, source_hat
                    else:
                        for pid, sign in enumerate(signs):
                            virtual = _section45_build_virtual_source_flat_batch(flat, sign)
                            source_hat = torch.fft.rfft2(virtual, dim=(-2, -1)).reshape(batch, c1 - c0, 2 * M, plan['frequency_width'])
                            u_hat += torch.sum(source_hat * plan['kernels'][pid, c0:c1][None], dim=1)
                            del virtual, source_hat
                    del cell_masks, f_cells, flat
            area = float(domain.L[0] * domain.L[1]) / float(M * M)
            u = torch.fft.irfft2(u_hat, s=(2 * M, 2 * M), dim=(-2, -1))[:, :M, :M] * area
            u += model.a0.to(u.dtype) * torch.sum(f_map, dim=(-2, -1))[:, None, None] * area
            outputs.append(u)
    return torch.cat(outputs, dim=0)

def benchmark_lgnn_batch_selected(model, domain, M, source_batch):
    """Benchmark device latency and true host-to-host latency separately."""
    plan, plan_reused, incremental_build_time = _get_fast_cellwise_fft_plan(model, domain, int(M))
    source_cpu = torch.as_tensor(source_batch, dtype=plan['real_dtype'], device='cpu').contiguous()
    source_gpu = source_cpu.to(DEVICE)
    with torch.no_grad():
        warm_count = min(4, len(source_gpu))
        _ = apply_fast_cellwise_fft_batch(model, domain, source_gpu[:warm_count], plan, sample_batch=warm_count)
    torch.cuda.synchronize()
    del _
    device_times, end_times = ([], [])
    result_cpu = None
    for _ in range(SECTION45_REPEATS):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        result_gpu = apply_fast_cellwise_fft_batch(model, domain, source_gpu, plan, sample_batch=8)
        end_event.record()
        end_event.synchronize()
        device_times.append(0.001 * start_event.elapsed_time(end_event))
        del result_gpu, start_event, end_event
    for _ in range(SECTION45_REPEATS):
        torch.cuda.synchronize()
        t_end = time.perf_counter()
        source_e2e = source_cpu.to(DEVICE)
        result_e2e = apply_fast_cellwise_fft_batch(model, domain, source_e2e, plan, sample_batch=8)
        result_cpu = result_e2e.detach().cpu()
        torch.cuda.synchronize()
        end_times.append(time.perf_counter() - t_end)
        del source_e2e, result_e2e
    timing = {'kernel_build_time_s': float(plan['build_time_s']), 'incremental_kernel_build_time_s': float(incremental_build_time), 'fft_plan_reused': bool(plan_reused), 'device_time_per_sample_s': float(np.mean(device_times) / len(source_cpu)), 'end_to_end_time_per_sample_s': float(np.mean(end_times) / len(source_cpu)), 'estimated_kernel_bytes': int(plan['estimated_kernel_bytes']), 'active_fft_cells': int(plan['active_cell_count']), 'parity_fft_mode': str(plan['parity_fft_mode']), 'inference_cell_batch': int(min(int(FFT_CELL_BATCH), int(SECTION45_FUSED_CELL_BATCH) if SECTION45_FUSE_PARITY_FFT else int(FFT_CELL_BATCH))), 'output_grid_M': int(M), 'padded_grid_M': int(2 * M), 'output_points': int(torch.count_nonzero(plan['domain_mask']).item()), 'precision': str(plan['real_dtype']).replace('torch.', '')}
    del source_gpu
    return (result_cpu, timing)

def _cpu_state_value(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_state_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)((_cpu_state_value(item) for item in value))
    return value

def _cpu_state_dict(module):
    """Clone official Geo-FNO checkpoints without assuming tensor-only values."""
    return {key: _cpu_state_value(value) for key, value in module.state_dict().items()}

def generate_section45_query_dataset(domain, M, seed, n_queries=SECTION45_N_QUERY, parameters=None, reference_cache=None):
    """Generate each exact/source query field once per parameter set and M."""
    t0 = time.perf_counter()
    if parameters is None:
        cache_token = ('seed', int(seed), int(n_queries))
    else:
        n_queries = int(parameters['baseline'].shape[0])
        cache_token = ('parameters', id(parameters), int(n_queries))
    cache_key = (str(domain.name), int(M), cache_token)
    cache = _SECTION45_QUERY_REFERENCE_CACHE if reference_cache is None else reference_cache
    cached = cache.get(cache_key)
    if cached is not None:
        return cached
    if parameters is None:
        parameters = _sample_mms_parameters(domain, int(n_queries), SECTION45_GAUSSIAN_MAX, seed)
    fields = _evaluate_mms_family(domain, int(M), parameters, output_dtype=LGNN_NUMPY_DTYPE)
    if fields['f'].dtype != torch.float64 or fields['u'].dtype != torch.float64:
        raise RuntimeError('LGNN Section 4.5 query fields must remain float64.')
    result = {'M': int(M), 'mask': fields['mask'], 'f_test_grid': fields['f'].contiguous(), 'u_test_grid': fields['u'].contiguous(), 'parameters': parameters, 'n_test': int(n_queries), 'n_points': int(np.count_nonzero(fields['mask'])), 'generation_time_s': time.perf_counter() - t0, 'source_mean_min_abs_over_rms': fields['source_mean_min_abs_over_rms'], 'reference_cache_key': cache_key}
    cache[cache_key] = result
    return result

def _performance_work_proxy(row):
    """50-query work proxy using occupied cells and raw kernel construction cost."""
    M = float(row['M'])
    q = float(row['q'])
    active_cells = float(row.get('occupied_source_cells', q * q))
    active_model_cost = float(row.get('active_model_cost', row['model_cost']))
    padded_points = (2.0 * M) ** 2
    kernel_setup = active_model_cost * padded_points
    online = 4.0 * active_cells * padded_points * math.log2(max(2.0 * M, 2.0))
    return float(kernel_setup + SECTION45_N_QUERY * online)

def _first_stable_plateau_row(curve):
    """Return the first M stably inside the final measured plateau.

    A plateau requires two consecutive near-zero local orders and all
    subsequent errors to remain in a relative band around the robust tail
    floor.  A curve still descending at the largest M is not called a plateau.
    """
    ordered = curve.sort_values('M').copy()
    M = ordered['M'].to_numpy(dtype=float)
    error = ordered['rel_l2_error'].to_numpy(dtype=float)
    valid = np.isfinite(M) & np.isfinite(error) & (error > 0.0)
    ordered = ordered.loc[valid].reset_index(drop=True)
    M = M[valid]
    error = error[valid]
    if len(error) < SECTION45_PLATEAU_CONSECUTIVE + 2:
        return None
    orders = np.abs(-np.diff(np.log(error)) / np.diff(np.log(M)))
    tail_count = min(SECTION45_PLATEAU_TAIL_POINTS, len(error))
    tail_floor = float(np.median(error[-tail_count:]))
    upper = (1.0 + SECTION45_PLATEAU_RELATIVE_BAND) * tail_floor
    for index in range(0, len(orders) - SECTION45_PLATEAU_CONSECUTIVE + 1):
        order_window = orders[index:index + SECTION45_PLATEAU_CONSECUTIVE]
        if not np.all(order_window <= SECTION45_PLATEAU_ORDER_TOLERANCE):
            continue
        if not np.all(error[index:] <= upper):
            continue
        row = ordered.iloc[index].copy()
        row['M_plateau'] = int(M[index])
        row['plateau_error'] = float(error[index])
        row['plateau_tail_floor'] = tail_floor
        row['plateau_order_window_max'] = float(np.max(order_window))
        row['plateau_reached'] = True
        return row
    return None

def _candidate_rows_for_threshold(df_balance, domain_name, threshold):
    """Select the first stable plateau of each model, then apply the threshold."""
    domain_rows = df_balance[df_balance['domain'] == domain_name].copy()
    selected = []
    for (q, K), curve in domain_rows.groupby(['q', 'K']):
        row = _first_stable_plateau_row(curve)
        if row is None:
            print(f'[performance/plateau] {domain_name}: q={q}, K={K} has not reached a stable plateau; excluded.')
            continue
        if float(row['plateau_error']) > float(threshold):
            continue
        selected.append(row)
    if not selected:
        return pd.DataFrame(columns=df_balance.columns)
    eligible = pd.DataFrame(selected)
    eligible['M'] = eligible['M_plateau'].astype(int)
    eligible['rel_l2_error'] = eligible['plateau_error']
    eligible['work_proxy'] = [_performance_work_proxy(row) for _, row in eligible.iterrows()]
    eligible['cost_selection_rule'] = 'first stable plateau; plateau error <= threshold; minimum 50-query structure-aware FFT work proxy'
    return eligible.sort_values(['work_proxy', 'active_model_cost', 'mfs_retained_modes_total', 'M_plateau', 'train_time_s', 'candidate_order'])

def _cached_cellwise_model(model_cache, domain_name, q, K):
    """Return the exact Section 4.4 model; performance runs never retrain."""
    key = (domain_name, int(q), int(K))
    trained = model_cache.get(key)
    if trained is None:
        available = sorted(((name, int(qi), int(ki)) for name, qi, ki in model_cache if name == domain_name))
        raise KeyError(f'Section 4.5 requires the cached Section 4.4 model {key}, but it is missing. Available {domain_name} keys: {available}. Rerun Section 4.4; silent retraining is intentionally disabled for fair timing.')
    return trained

def _benchmark_lgnn_candidates(domain_name, df_balance, model_cache, threshold, seed, forced_parameters=None, reference_cache=None):
    """Benchmark candidates at their first stable plateau M."""
    import gc
    eligible = _candidate_rows_for_threshold(df_balance, domain_name, threshold)
    if eligible.empty:
        return None
    domain = DOMAINS[domain_name]
    print(f'[performance/LGNN] {domain_name}: testing {len(eligible)} plateau-qualified (q,K,M*) candidates by increasing work proxy.')
    for _, candidate in eligible.iterrows():
        q = int(candidate['q'])
        K = int(candidate['K'])
        M = int(candidate['M_plateau'])
        dataset = generate_section45_query_dataset(domain, M, seed=seed, n_queries=SECTION45_N_QUERY, parameters=forced_parameters, reference_cache=reference_cache)
        trained = _cached_cellwise_model(model_cache, domain_name, q, K)
        try:
            prediction, timing = benchmark_lgnn_batch_selected(trained['model'], domain, M, dataset['f_test_grid'])
        except MemoryError as exc:
            print(f'[performance/LGNN] skip {domain_name} q={q}, K={K}, M*={M}: {exc}')
            continue
        mask = dataset['mask']
        stats = _error_summary(prediction.numpy()[:, mask], dataset['u_test_grid'].numpy()[:, mask])
        historical_training = float(trained['train_time'])
        full_kernel_build = float(timing['kernel_build_time_s'])
        incremental_setup = float(timing['incremental_kernel_build_time_s'])
        setup = historical_training + full_kernel_build
        inference = float(timing['end_to_end_time_per_sample_s'])
        result = {'domain': domain_name, 'method': 'LGNN', 'threshold': float(threshold), 'q': q, 'K': K, 'M': M, 'M_selection': 'first stable plateau', 'plateau_error': float(candidate['plateau_error']), 'plateau_tail_floor': float(candidate['plateau_tail_floor']), 'epsilon_G': float(candidate['epsilon_G']), 'epsilon_G_relative': float(candidate['epsilon_G_relative']), 'epsilon_T_diagnostic': float(candidate['epsilon_T']), 'alpha_mode': candidate['alpha_mode'], 'N_qK': int(candidate['N_qK']), 'model_cost': int(candidate['model_cost']), 'active_model_cost': int(candidate['active_model_cost']), 'occupied_source_cells': int(candidate['occupied_source_cells']), 'raw_fixed_source_rank_median': float(candidate['raw_fixed_source_rank_median']), 'mfs_retained_modes_total': int(candidate['mfs_retained_modes_total']), 'mfs_eff_cond': float(candidate['mfs_eff_cond']), 'mfs_projection_error': float(candidate['mfs_projection_error']), 'work_proxy': float(candidate['work_proxy']), 'setup_or_train_time_s': setup, 'historical_training_time_s': historical_training, 'lgnn_training_time_s': historical_training, 'kernel_build_time_s': full_kernel_build, 'section45_incremental_setup_time_s': incremental_setup, 'fft_plan_reused': bool(timing['fft_plan_reused']), 'output_grid_M': int(timing['output_grid_M']), 'padded_grid_M': int(timing['padded_grid_M']), 'output_points': int(timing['output_points']), 'precision': timing['precision'], 'inference_time_per_query_s': inference, 'device_time_per_query_s': float(timing['device_time_per_sample_s']), 'N_query': int(SECTION45_N_QUERY), 'average_total_time_per_query_s': (setup + SECTION45_N_QUERY * inference) / SECTION45_N_QUERY, **{key: value for key, value in stats.items() if key != 'rel_l2_values'}, 'meets_threshold': bool(stats['rel_l2_mean'] <= float(threshold))}
        del prediction
        gc.collect()
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
        if result['meets_threshold']:
            return {'row': result, 'dataset': dataset, 'trained': trained}
        print(f"[performance/LGNN] {domain_name} q={q}, K={K}, M*={M} mean error={stats['rel_l2_mean']:.3e} exceeds {threshold:.1e}; trying the next model.")
        del dataset
        gc.collect()
    return None

def _benchmark_amg_threshold(domain_name, threshold, seed, reference_cache=None, forced_parameters=None):
    """Find the smallest AMG grid whose 50-query mean reaches the threshold."""
    domain = DOMAINS[domain_name]
    for M in AMG_ACCURACY_M_LIST:
        dataset = generate_section45_query_dataset(domain, int(M), seed=seed, n_queries=SECTION45_N_QUERY, parameters=forced_parameters, reference_cache=reference_cache)
        system = build_cellface_fdm_amg(domain, int(M))
        prediction, inference = benchmark_amg_batch(system, dataset['f_test_grid'].numpy())
        mask = dataset['mask']
        stats = _error_summary(prediction[:, mask], dataset['u_test_grid'].numpy()[:, mask])
        print(f"[performance/AMG] {domain_name}: M={M}, mean error={stats['rel_l2_mean']:.3e}")
        if stats['rel_l2_mean'] <= float(threshold):
            setup = float(system['offline_time_s'])
            return {'row': {'domain': domain_name, 'method': 'FDM(AMG)', 'threshold': float(threshold), 'q': np.nan, 'K': np.nan, 'M': int(M), 'epsilon_G': np.nan, 'epsilon_G_relative': np.nan, 'epsilon_T_diagnostic': np.nan, 'alpha_mode': 'not applicable', 'N_qK': np.nan, 'model_cost': np.nan, 'setup_or_train_time_s': setup, 'inference_time_per_query_s': float(inference), 'N_query': int(SECTION45_N_QUERY), 'average_total_time_per_query_s': (setup + SECTION45_N_QUERY * float(inference)) / SECTION45_N_QUERY, **{k: v for k, v in stats.items() if k != 'rel_l2_values'}, 'meets_threshold': True, 'output_grid_M': int(M), 'padded_grid_M': np.nan, 'output_points': int(np.count_nonzero(mask)), 'precision': 'float64'}, 'dataset': dataset, 'system': system}
    return None

def _grouped_time_bar(df, title, value_column='average_total_time_per_query_s', ylabel=None):
    print_plot_df(title, df)
    domains = list(dict.fromkeys(df['domain'].tolist()))
    methods = list(dict.fromkeys(df['method'].tolist()))
    fig, ax = plt.subplots(figsize=(8.5, 5.2), constrained_layout=True)
    x = np.arange(len(domains), dtype=float)
    width = 0.75 / max(len(methods), 1)
    for method_index, method in enumerate(methods):
        values = []
        for domain_name in domains:
            subset = df[(df['domain'] == domain_name) & (df['method'] == method)]
            values.append(float(subset.iloc[0][value_column]) if not subset.empty else np.nan)
        offset = (method_index - 0.5 * (len(methods) - 1)) * width
        ax.bar(x + offset, values, width=width, label=method)
    ax.set_yscale('log')
    ax.set_xticks(x, labels=[name.capitalize() for name in domains])
    if ylabel is None:
        ylabel = 'Average $(T_{\\mathrm{setup/train}}+50T_{\\mathrm{infer}})/50$ (s)'
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis='y', which='both', alpha=0.25)
    ax.legend()
    return fig

def run_step3_lgnn_amg(df_balance, model_cache, threshold=SECTION45_AMG_THRESHOLD):
    """Step 3: independently run LGNN and pyamg, then retain common domains."""
    rows, details = ([], {})
    for offset, domain_name in enumerate(DISTRIBUTED_DOMAIN_NAMES):
        seed = SEED + 3001 + offset
        print(f'[Step 3] {domain_name}: running LGNN plateau selection and AMG grid selection independently at {threshold:.1e}.')
        reference_cache = {}
        lgnn = _benchmark_lgnn_candidates(domain_name, df_balance, model_cache, threshold=threshold, seed=seed, reference_cache=reference_cache)
        amg = _benchmark_amg_threshold(domain_name, threshold=threshold, seed=seed, reference_cache=reference_cache)
        details[domain_name] = {'LGNN': lgnn, 'AMG': amg}
        if lgnn is None:
            print(f'[Step 3] exclude {domain_name}: LGNN did not reach {threshold:.1e} at a stable plateau.')
            continue
        if amg is None:
            print(f'[Step 3] exclude {domain_name}: AMG did not reach {threshold:.1e}.')
            continue
        rows.extend([lgnn['row'], amg['row']])
    df = pd.DataFrame(rows)
    if df.empty:
        print('Step 3 produced no common eligible domains.')
        return (df, details, None)
    print_df('Step 3 LGNN-versus-AMG threshold performance', df, max_rows=1000)
    fig = _grouped_time_bar(df, 'Step 3: LGNN vs AMG at mean relative error $\\leq 10^{-4}$')
    return (df, details, fig)

def _benchmark_lgnn_on_geofno_dataset(domain_name, df_balance, model_cache, dataset, threshold, reference_cache=None):
    """Use LGNN's own plateau M with Geo-FNO's identical test functions."""
    return _benchmark_lgnn_candidates(domain_name, df_balance, model_cache, threshold=threshold, seed=SEED, forced_parameters=dataset['test_parameters'], reference_cache=reference_cache)

def _matched_dataset_from_geofno(dataset):
    """Reuse the already generated Geo-FNO test reference on the shared grid."""
    return {'M': int(dataset['M']), 'mask': dataset['mask'], 'f_test_grid': dataset['f_test_grid'].to(torch.float64).contiguous(), 'u_test_grid': dataset['u_test_grid'].to(torch.float64).contiguous(), 'parameters': dataset['test_parameters'], 'n_test': int(dataset['n_test']), 'n_points': int(dataset['n_points'])}

def _benchmark_lgnn_fixed_dataset(lgnn, domain, dataset):
    prediction, timing = benchmark_lgnn_batch_selected(lgnn['trained']['model'], domain, int(dataset['M']), dataset['f_test_grid'])
    mask = dataset['mask']
    stats = _error_summary(prediction.numpy()[:, mask], dataset['u_test_grid'].numpy()[:, mask])
    del prediction
    historical_training = float(lgnn['trained']['train_time'])
    setup = historical_training + float(timing['kernel_build_time_s'])
    inference = float(timing['end_to_end_time_per_sample_s'])
    return {'stats': stats, 'timing': timing, 'setup_or_train_time_s': setup, 'average_total_time_per_query_s': (setup + SECTION45_N_QUERY * inference) / SECTION45_N_QUERY}

def _benchmark_amg_fixed_dataset(domain, dataset):
    system = build_cellface_fdm_amg(domain, int(dataset['M']))
    prediction, inference = benchmark_amg_batch(system, dataset['f_test_grid'].numpy())
    mask = dataset['mask']
    stats = _error_summary(prediction[:, mask], dataset['u_test_grid'].numpy()[:, mask])
    setup = float(system['offline_time_s'])
    return {'stats': stats, 'system': system, 'inference_time_per_query_s': float(inference), 'setup_or_train_time_s': setup, 'average_total_time_per_query_s': (setup + SECTION45_N_QUERY * float(inference)) / SECTION45_N_QUERY}

def _add_matched_grid_columns(row, matched, M):
    stats = matched['stats']
    row.update({'matched_grid_M': int(M), 'matched_grid_rel_l2_mean': float(stats['rel_l2_mean']), 'matched_grid_rel_l2_median': float(stats['rel_l2_median']), 'matched_grid_rel_l2_max': float(stats['rel_l2_max']), 'matched_grid_setup_or_train_time_s': float(matched['setup_or_train_time_s']), 'matched_grid_average_total_time_per_query_s': float(matched['average_total_time_per_query_s'])})
    if 'timing' in matched:
        row['matched_grid_inference_time_per_query_s'] = float(matched['timing']['end_to_end_time_per_sample_s'])
        row['matched_grid_device_time_per_query_s'] = float(matched['timing']['device_time_per_sample_s'])
        row['matched_grid_kernel_build_time_s'] = float(matched['timing']['kernel_build_time_s'])
    else:
        row['matched_grid_inference_time_per_query_s'] = float(matched['inference_time_per_query_s'])

def run_step4_lgnn_amg_geofno(df_balance, model_cache, threshold=SECTION45_GEOFNO_THRESHOLD):
    """Step 4: LGNN, AMG, and official Geo-FNO at mean error <= 1e-2.

    Practical columns retain each method's threshold-selected discretization.
    matched_grid_* columns use the same M, source functions, references, and
    output points for all three inference measurements.
    """
    import gc
    rows, histories, details, audit_rows = ([], [], {}, [])
    print('Official Geo-FNO source:', GEOFNO_OFFICIAL_REPOSITORY)
    print('Official Geo-FNO commit:', GEOFNO_OFFICIAL_COMMIT)
    print(f'Step 4 matched-grid audit: M={SECTION45_MATCHED_GRID_M}, queries={SECTION45_N_QUERY}, repeats={SECTION45_REPEATS}.')
    for offset, domain_name in enumerate(DISTRIBUTED_DOMAIN_NAMES):
        domain = DOMAINS[domain_name]
        audit = {'domain': domain_name, 'threshold': float(threshold), 'matched_grid_M': int(SECTION45_MATCHED_GRID_M), 'included': False, 'exclusion_reason': ''}
        dataset = generate_geofno_dataset(domain, M=SECTION45_MATCHED_GRID_M, n_train=GEOFNO_N_TRAIN, n_val=GEOFNO_N_VAL, n_test=SECTION45_N_QUERY, seed=SEED + 5003 + offset)
        reference_cache = {}
        lgnn = _benchmark_lgnn_on_geofno_dataset(domain_name, df_balance, model_cache, dataset, threshold, reference_cache=reference_cache)
        audit['lgnn_practical_available'] = lgnn is not None
        if lgnn is None:
            audit['exclusion_reason'] = 'LGNN has no stable-plateau candidate meeting the threshold on the common 50-query source family.'
            audit_rows.append(audit)
            print(f"[Step 4] exclude {domain_name}: {audit['exclusion_reason']}")
            continue
        amg = _benchmark_amg_threshold(domain_name, threshold=threshold, seed=SEED + 5003 + offset, reference_cache=reference_cache, forced_parameters=dataset['test_parameters'])
        audit['amg_practical_available'] = amg is not None
        if amg is None:
            audit['exclusion_reason'] = 'AMG did not reach the threshold on its tested grids.'
            audit_rows.append(audit)
            print(f"[Step 4] exclude {domain_name}: {audit['exclusion_reason']}")
            continue
        matched_dataset = _matched_dataset_from_geofno(dataset)
        lgnn_matched = _benchmark_lgnn_fixed_dataset(lgnn, domain, matched_dataset)
        amg_matched = _benchmark_amg_fixed_dataset(domain, matched_dataset)
        audit['lgnn_matched_error'] = float(lgnn_matched['stats']['rel_l2_mean'])
        audit['amg_matched_error'] = float(amg_matched['stats']['rel_l2_mean'])
        pre_fno_failures = []
        if lgnn_matched['stats']['rel_l2_mean'] > float(threshold):
            pre_fno_failures.append('LGNN')
        if amg_matched['stats']['rel_l2_mean'] > float(threshold):
            pre_fno_failures.append('AMG')
        if pre_fno_failures:
            audit['exclusion_reason'] = 'Matched-grid threshold failure before Geo-FNO training: ' + ', '.join(pre_fno_failures)
            audit_rows.append(audit)
            print(f"[Step 4] exclude {domain_name}: {audit['exclusion_reason']}")
            clear_section45_fft_plan_cache()
            continue
        clear_section45_fft_plan_cache()
        geofno = train_official_geofno(dataset, seed=SEED + 6007 + offset)
        _, stats = evaluate_official_geofno(geofno, dataset)
        audit['geofno_error'] = float(stats['rel_l2_mean'])
        geofno_setup = float(geofno['offline_time_s'])
        geofno_inference = float(stats['end_to_end_time_per_sample_s'])
        geofno_row = {'domain': domain_name, 'method': 'Geo-FNO', 'threshold': float(threshold), 'q': np.nan, 'K': np.nan, 'M': int(dataset['M']), 'epsilon_G': np.nan, 'epsilon_G_relative': np.nan, 'epsilon_T_diagnostic': np.nan, 'alpha_mode': 'not applicable', 'N_qK': np.nan, 'model_cost': np.nan, 'setup_or_train_time_s': geofno_setup, 'geofno_optimization_time_s': float(geofno['optimization_time_s']), 'geofno_model_setup_time_s': float(geofno['model_and_data_setup_time_s']), 'dataset_generation_time_s_diagnostic': float(dataset['generation_time_s']), 'epochs_completed': int(geofno['epochs_completed']), 'optimizer_steps': int(geofno['optimizer_steps']), 'inference_time_per_query_s': geofno_inference, 'device_time_per_query_s': float(stats['device_time_per_sample_s']), 'N_query': int(SECTION45_N_QUERY), 'average_total_time_per_query_s': (geofno_setup + SECTION45_N_QUERY * geofno_inference) / SECTION45_N_QUERY, **{k: v for k, v in stats.items() if k != 'rel_l2_values'}, 'meets_threshold': bool(stats['rel_l2_mean'] <= float(threshold)), 'n_parameters': int(geofno['n_parameters']), 'best_epoch': int(geofno['best_epoch']), 'output_grid_M': int(dataset['M']), 'padded_grid_M': np.nan, 'output_points': int(dataset['n_points']), 'precision': 'float32'}
        _add_matched_grid_columns(lgnn['row'], lgnn_matched, dataset['M'])
        _add_matched_grid_columns(amg['row'], amg_matched, dataset['M'])
        geofno_matched = {'stats': stats, 'setup_or_train_time_s': geofno_setup, 'inference_time_per_query_s': geofno_inference, 'average_total_time_per_query_s': geofno_row['average_total_time_per_query_s']}
        _add_matched_grid_columns(geofno_row, geofno_matched, dataset['M'])
        geofno_row['matched_grid_device_time_per_query_s'] = float(stats['device_time_per_sample_s'])
        matched_failures = []
        if lgnn_matched['stats']['rel_l2_mean'] > float(threshold):
            matched_failures.append('LGNN')
        if amg_matched['stats']['rel_l2_mean'] > float(threshold):
            matched_failures.append('AMG')
        if stats['rel_l2_mean'] > float(threshold):
            matched_failures.append('Geo-FNO')
        if matched_failures:
            audit['exclusion_reason'] = 'Matched-grid threshold failure: ' + ', '.join(matched_failures)
            audit_rows.append(audit)
            print(f"[Step 4] exclude {domain_name}: {audit['exclusion_reason']}")
            geofno['model'].to('cpu')
            geofno['iphi'].to('cpu')
            del geofno
            gc.collect()
            if DEVICE.type == 'cuda':
                torch.cuda.empty_cache()
            continue
        audit['included'] = True
        audit_rows.append(audit)
        rows.extend([lgnn['row'], amg['row'], geofno_row])
        history = geofno['history'].copy()
        history['domain'] = domain_name
        histories.append(history)
        geofno['model'].to('cpu')
        geofno['iphi'].to('cpu')
        details[domain_name] = {'LGNN': lgnn, 'AMG': amg, 'GeoFNO': geofno, 'LGNN_matched': lgnn_matched, 'AMG_matched': amg_matched}
        gc.collect()
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
    audit_df = pd.DataFrame(audit_rows)
    print_df('Step 4 domain eligibility audit', audit_df, max_rows=1000)
    details['_eligibility_audit'] = audit_df
    df = pd.DataFrame(rows)
    history_df = pd.concat(histories, ignore_index=True) if histories else pd.DataFrame(columns=['epoch', 'train_rel_l2', 'val_rel_l2', 'domain'])
    if df.empty:
        print('Step 4 produced no domain where all three methods meet the matched-grid threshold.')
        return (df, history_df, details, None)
    print_df('Step 4 LGNN-AMG-Geo-FNO practical and matched-grid performance', df, max_rows=1000)
    print_df('Step 4 Geo-FNO training-history data', history_df, max_rows=100000)
    fig = _grouped_time_bar(df, 'Step 4: matched-grid LGNN vs AMG vs Geo-FNO at mean relative error $\\leq 10^{-2}$', value_column='matched_grid_average_total_time_per_query_s', ylabel=f'Matched $M={SECTION45_MATCHED_GRID_M}$ average $(T_{{\\mathrm{{setup/train}}}}+50T_{{\\mathrm{{infer}}}})/50$ (s)')
    return (df, history_df, details, fig)

def run_step4_lgnn_geofno(df_balance, model_cache, threshold=SECTION45_GEOFNO_THRESHOLD):
    """Backward-compatible name for the three-method Step 4 benchmark."""
    return run_step4_lgnn_amg_geofno(df_balance, model_cache, threshold=threshold)

def _section45_manual_selection_table(selections, threshold, methods):
    rows = []
    for domain_name, spec in selections.items():
        rows.append({'domain': domain_name, 'threshold': float(threshold), 'q': int(spec['q']), 'K': int(spec['K']), 'selected_M_star': int(spec.get('M_star', spec['M'])), 'M': int(spec['M']), 'comparison_M': int(spec['M']), 'methods': ', '.join(methods), 'selection_source': 'manual audit of Section 4.4 plateau curves'})
    return pd.DataFrame(rows)

def _section45_train_manual_model(domain_name, spec):
    """Train one fixed Section 4.5 model when Section 4.4 was not run."""
    domain = DOMAINS[domain_name]
    q, K = (int(spec['q']), int(spec['K']))
    base_sources = int(globals().get('SECTION44_BASE_SOURCES', 1024))
    min_per_cell = int(globals().get('SECTION44_MIN_SOURCES_PER_CELL', 16))
    sources_per_cell = max(min_per_cell, int(math.ceil(float(base_sources) / float(q * q))))
    print(f'[Section 4.5/LGNN standalone training] {domain_name}: q={q}, K={K}, train/cell={sources_per_cell}, solver=GPU bounding-box MFS-SVD/Arnoldi.')
    trained = train_lgnn_cellwise_gpu(domain, q=q, K=K, n_sources=base_sources, n_boundary=BOUNDARY_POINTS, seed=SEED, sources_per_cell=sources_per_cell, val_sources_per_cell=0, rcond=globals().get('BOX_MFS_RCOND', GPU_BLOCK_RCOND))
    backend = str(trained.get('solver_backend', ''))
    if 'mfs_svd' not in backend:
        raise RuntimeError(f'Standalone Section 4.5 training produced a non-MFS-SVD model: {backend!r}.')
    return trained

def _section45_manual_model(model_cache, domain_name, spec):
    key = (domain_name, int(spec['q']), int(spec['K']))
    if key not in model_cache:
        cached = _SECTION45_STANDALONE_MODEL_CACHE.get(key)
        if cached is None:
            cached = _section45_train_manual_model(domain_name, spec)
            _SECTION45_STANDALONE_MODEL_CACHE[key] = cached
        model_cache[key] = cached
    trained = model_cache[key]
    backend = str(trained.get('solver_backend', ''))
    if 'mfs_svd' not in backend:
        raise RuntimeError(f'Manual Section 4.5 selection {key} is not an MFS-SVD model: {backend!r}.')
    return trained

def _section45_lgnn_manual_row(domain_name, spec, trained, benchmark, threshold):
    stats = benchmark['stats']
    timing = benchmark['timing']
    model = trained['model']
    return {'domain': domain_name, 'method': 'LGNN', 'threshold': float(threshold), 'q': int(spec['q']), 'K': int(spec['K']), 'selected_M_star': int(spec.get('M_star', spec['M'])), 'M': int(spec['M']), 'comparison_M': int(spec['M']), 'comparison_grid': f"{int(spec['M'])}x{int(spec['M'])}", 'same_grid_for_all_methods': True, 'manual_selection': True, 'alpha_mode': str(model.alpha_mode), 'solver': str(trained.get('solver_backend', SECTION45_SOLVER)), 'N_qK': int(trained['N_qK']), 'model_columns': int(trained['n_columns']), 'historical_training_time_s': float(trained['train_time']), 'kernel_build_time_s': float(timing['kernel_build_time_s']), 'section45_incremental_setup_time_s': float(timing['incremental_kernel_build_time_s']), 'setup_or_train_time_s': float(benchmark['setup_or_train_time_s']), 'device_time_per_query_s': float(timing['device_time_per_sample_s']), 'inference_time_per_query_s': float(timing['end_to_end_time_per_sample_s']), 'average_total_time_per_query_s': float(benchmark['average_total_time_per_query_s']), 'N_query': int(SECTION45_N_QUERY), 'output_points': int(timing['output_points']), 'padded_grid_M': int(timing['padded_grid_M']), 'precision': timing['precision'], 'rel_l2_mean': float(stats['rel_l2_mean']), 'rel_l2_median': float(stats['rel_l2_median']), 'rel_l2_max': float(stats['rel_l2_max']), 'meets_threshold': bool(stats['rel_l2_mean'] <= float(threshold))}

def _section45_amg_manual_row(domain_name, spec, benchmark, threshold):
    stats = benchmark['stats']
    system = benchmark['system']
    return {'domain': domain_name, 'method': 'FDM(AMG)', 'threshold': float(threshold), 'q': np.nan, 'K': np.nan, 'selected_M_star': int(spec.get('M_star', spec['M'])), 'M': int(spec['M']), 'comparison_M': int(spec['M']), 'comparison_grid': f"{int(spec['M'])}x{int(spec['M'])}", 'same_grid_for_all_methods': True, 'manual_selection': True, 'alpha_mode': 'not applicable', 'solver': 'pyamg', 'N_qK': np.nan, 'model_columns': int(system['nnz']), 'historical_training_time_s': np.nan, 'kernel_build_time_s': np.nan, 'section45_incremental_setup_time_s': float(system['offline_time_s']), 'setup_or_train_time_s': float(benchmark['setup_or_train_time_s']), 'device_time_per_query_s': np.nan, 'inference_time_per_query_s': float(benchmark['inference_time_per_query_s']), 'average_total_time_per_query_s': float(benchmark['average_total_time_per_query_s']), 'N_query': int(SECTION45_N_QUERY), 'output_points': int(np.count_nonzero(system['mask'])), 'padded_grid_M': np.nan, 'precision': 'float64', 'rel_l2_mean': float(stats['rel_l2_mean']), 'rel_l2_median': float(stats['rel_l2_median']), 'rel_l2_max': float(stats['rel_l2_max']), 'meets_threshold': bool(stats['rel_l2_mean'] <= float(threshold))}

def _section45_geofno_manual_row(domain_name, spec, entry, stats, dataset, threshold):
    setup = float(entry['offline_time_s'])
    inference = float(stats['end_to_end_time_per_sample_s'])
    return {'domain': domain_name, 'method': 'Geo-FNO', 'threshold': float(threshold), 'q': np.nan, 'K': np.nan, 'selected_M_star': int(spec.get('M_star', spec['M'])), 'M': int(spec['M']), 'comparison_M': int(spec['M']), 'comparison_grid': f"{int(spec['M'])}x{int(spec['M'])}", 'same_grid_for_all_methods': True, 'manual_selection': True, 'alpha_mode': 'not applicable', 'solver': f'official Geo-FNO {GEOFNO_OFFICIAL_COMMIT[:12]}', 'N_qK': np.nan, 'model_columns': int(entry['n_parameters']), 'historical_training_time_s': float(entry['optimization_time_s']), 'kernel_build_time_s': np.nan, 'section45_incremental_setup_time_s': float(entry['model_and_data_setup_time_s']), 'setup_or_train_time_s': setup, 'device_time_per_query_s': float(stats['device_time_per_sample_s']), 'inference_time_per_query_s': inference, 'average_total_time_per_query_s': (setup + SECTION45_N_QUERY * inference) / SECTION45_N_QUERY, 'N_query': int(SECTION45_N_QUERY), 'output_points': int(dataset['n_points']), 'padded_grid_M': np.nan, 'precision': 'float32', 'rel_l2_mean': float(stats['rel_l2_mean']), 'rel_l2_median': float(stats['rel_l2_median']), 'rel_l2_max': float(stats['rel_l2_max']), 'meets_threshold': bool(stats['rel_l2_mean'] <= float(threshold)), 'epochs_completed': int(entry['epochs_completed']), 'optimizer_steps': int(entry['optimizer_steps']), 'best_epoch': int(entry['best_epoch']), 'best_validation_rel_l2': float(entry['best_val_loss']), 'GeoFNO_training_points': int(entry['training_points']), 'GeoFNO_full_output_points': int(entry['full_output_points']), 'GeoFNO_physical_training_grid_M': int(entry['physical_training_grid_M']), 'GeoFNO_latent_grid_M': int(entry['latent_grid_M']), 'GeoFNO_training_output_points_per_step': int(entry['training_output_points_per_step']), 'GeoFNO_validation_output_points': int(entry['validation_output_points']), 'GeoFNO_shared_geometry_basis': bool(entry['shared_geometry_basis']), 'GeoFNO_geometry_scope': str(entry['geometry_scope']), 'GeoFNO_fresh_start_epoch': int(entry['fresh_start_epoch']), 'early_stop_reason': str(entry['early_stop_reason']), 'resumed_from_checkpoint': bool(entry['resumed_from_checkpoint']), 'validation_interval': int(entry['validation_interval']), 'dataset_generation_time_s_diagnostic': float(dataset['generation_time_s'])}

def run_section45_tight_square_lgnn_amg(model_cache):
    """Manual 1e-5 comparison: square LGNN and AMG on the same 512x512 grid."""
    import gc
    threshold = SECTION45_TIGHT_THRESHOLD
    selections = SECTION45_TIGHT_SELECTIONS
    selection_table = _section45_manual_selection_table(selections, threshold, ('LGNN', 'FDM(AMG)'))
    print_df('Section 4.5 fixed selections at threshold 1e-5', selection_table)
    rows, details = ([], {})
    for offset, (domain_name, spec) in enumerate(selections.items()):
        domain = DOMAINS[domain_name]
        M = int(spec['M'])
        dataset = generate_section45_query_dataset(domain, M, seed=SEED + 7001 + offset, n_queries=SECTION45_N_QUERY, reference_cache={})
        trained = _section45_manual_model(model_cache, domain_name, spec)
        lgnn = _benchmark_lgnn_fixed_dataset({'trained': trained}, domain, dataset)
        amg = _benchmark_amg_fixed_dataset(domain, dataset)
        lgnn_row = _section45_lgnn_manual_row(domain_name, spec, trained, lgnn, threshold)
        amg_row = _section45_amg_manual_row(domain_name, spec, amg, threshold)
        rows.extend([lgnn_row, amg_row])
        details[domain_name] = {'selection': dict(spec), 'LGNN': {'row': lgnn_row}, 'AMG': {'row': amg_row}}
        if not (lgnn_row['meets_threshold'] and amg_row['meets_threshold']):
            print(f'[Section 4.5/1e-5 warning] {domain_name}: the fixed 50-query test family does not reproduce the Section 4.4 threshold for every method.')
        clear_section45_fft_plan_cache()
        del dataset, lgnn, amg
        gc.collect()
    df = pd.DataFrame(rows)
    print_df('Section 4.5 LGNN-AMG results at threshold 1e-5', df, max_rows=1000)
    fig = _grouped_time_bar(df, 'LGNN vs AMG on the same grid at target error $10^{-5}$')
    return (df, details, fig)

def run_section45_loose_lgnn_amg_geofno(model_cache):
    """Manual 1e-2 comparison with an identical domain-specific grid per method."""
    import gc
    threshold = SECTION45_LOOSE_THRESHOLD
    selections = SECTION45_LOOSE_SELECTIONS
    selection_table = _section45_manual_selection_table(selections, threshold, ('LGNN', 'FDM(AMG)', 'Geo-FNO'))
    print_df('Section 4.5 fixed selections at threshold 1e-2', selection_table)
    rows, histories, details = ([], [], {})
    print('Official Geo-FNO source:', GEOFNO_OFFICIAL_REPOSITORY)
    print('Official Geo-FNO commit:', GEOFNO_OFFICIAL_COMMIT)
    for offset, (domain_name, spec) in enumerate(selections.items()):
        domain = DOMAINS[domain_name]
        M = int(spec['M'])
        print(f"[Section 4.5/1e-2] {domain_name}: q={spec['q']}, K={spec['K']}, common grid={M}x{M}.")
        dataset = generate_geofno_dataset(domain, M=M, n_train=GEOFNO_N_TRAIN, n_val=GEOFNO_N_VAL, n_test=SECTION45_N_QUERY, seed=SEED + 8009 + offset)
        comparison_dataset = _matched_dataset_from_geofno(dataset)
        trained = _section45_manual_model(model_cache, domain_name, spec)
        lgnn = _benchmark_lgnn_fixed_dataset({'trained': trained}, domain, comparison_dataset)
        amg = _benchmark_amg_fixed_dataset(domain, comparison_dataset)
        lgnn_row = _section45_lgnn_manual_row(domain_name, spec, trained, lgnn, threshold)
        amg_row = _section45_amg_manual_row(domain_name, spec, amg, threshold)
        clear_section45_fft_plan_cache()
        geofno = train_official_geofno(dataset, seed=SEED + 9001 + offset)
        _, geofno_stats = evaluate_official_geofno(geofno, dataset)
        geofno_row = _section45_geofno_manual_row(domain_name, spec, geofno, geofno_stats, dataset, threshold)
        rows.extend([lgnn_row, amg_row, geofno_row])
        history = geofno['history'].copy()
        history['domain'] = domain_name
        history['M'] = M
        histories.append(history)
        details[domain_name] = {'selection': dict(spec), 'LGNN': {'row': lgnn_row}, 'AMG': {'row': amg_row}, 'GeoFNO': {'row': geofno_row}}
        if not all((row['meets_threshold'] for row in (lgnn_row, amg_row, geofno_row))):
            failed = [row['method'] for row in (lgnn_row, amg_row, geofno_row) if not row['meets_threshold']]
            print(f'[Section 4.5/1e-2 warning] {domain_name}: threshold failure for {failed}. Results are retained for diagnosis.')
        geofno['model'].to('cpu')
        geofno['iphi'].to('cpu')
        _release_geofno_domain_cache(dataset)
        del dataset, comparison_dataset, lgnn, amg, geofno
        gc.collect()
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    history_df = pd.concat(histories, ignore_index=True)
    print_df('Section 4.5 LGNN-AMG-Geo-FNO results at threshold 1e-2', df, max_rows=1000)
    print_df('Section 4.5 Geo-FNO training histories', history_df, max_rows=100000)
    fig = _grouped_time_bar(df, 'LGNN vs AMG vs Geo-FNO on the same grid at target error $10^{-2}$')
    return (df, history_df, details, fig)

def run_section_45_performance(df_balance=None, model_cache=None):
    """Run only the manually fixed Section 4.5 comparisons.

    ``df_balance`` is retained in the signature for notebook compatibility but
    is not used for automatic parameter or plateau selection.  If Section 4.4
    was not run, only the manually selected LGNN models are trained here.
    """
    if DEVICE.type != 'cuda':
        raise RuntimeError('Section 4.5 is configured for the vectorized CUDA path.')
    if SECTION45_SOLVER != 'box_mfs_svd_arnoldi' or S_STAR != SECTION45_SOLVER:
        raise RuntimeError('Section 4.5 requires the configured GPU MFS-SVD solver.')
    if model_cache is None:
        model_cache = _SECTION45_STANDALONE_MODEL_CACHE
    tight_df, tight_details, tight_figure = run_section45_tight_square_lgnn_amg(model_cache)
    loose_df, loose_history, loose_details, loose_figure = run_section45_loose_lgnn_amg_geofno(model_cache)
    return (tight_df, tight_details, tight_figure, loose_df, loose_history, loose_details, loose_figure)

def main_section_45():
    """Execute Section 4.5 with or without a completed Section 4.4 run."""
    balance = globals().get('df_step2_balance', None)
    model_cache = globals().get('trained_models_step2', _SECTION45_STANDALONE_MODEL_CACHE)
    if 'trained_models_step2' not in globals():
        print('[Section 4.5] Section 4.4 cache not found; training only the the unique manually selected LGNN models only.')
    return run_section_45_performance(balance, model_cache)
RUN_SECTION45 = False
