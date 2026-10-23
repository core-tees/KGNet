_STEP2_MMS_PARAMETER_CACHE = {}
_STEP2_SOURCE_MEAN_AUDIT = set()
_STEP2_GREEN_REFERENCE_CACHE = {}
_STEP2_DISTRIBUTED_REFERENCE_CACHE = {}

def _multi_sources_per_cell(q):
    return max(int(SECTION44_MIN_SOURCES_PER_CELL), int(math.ceil(float(SECTION44_BASE_SOURCES) / float(q * q))))

def _multi_validation_per_cell(q):
    return max(int(SECTION44_MIN_VALIDATION_PER_CELL), int(math.ceil(float(SECTION44_BASE_VALIDATION) / float(q * q))))

def _stable_domain_rng(domain, offset=0):
    stable = sum(((i + 1) * ord(ch) for i, ch in enumerate(domain.name)))
    return np.random.default_rng(SEED + stable + int(offset))

def _step2_gaussian_parameters(domain, n_gaussians=3):
    cached = _STEP2_MMS_PARAMETER_CACHE.get(domain.name)
    if cached is not None:
        return cached
    rng = _stable_domain_rng(domain, offset=4103)
    centers = []
    while len(centers) < int(n_gaussians):
        candidates = domain.bbox_min[None, :] + rng.random((64, 2)) * domain.L[None, :]
        accepted = candidates[domain.inside(candidates)]
        centers.extend(accepted.tolist())
    centers = np.asarray(centers[:n_gaussians], dtype=np.float64)
    amplitudes = np.asarray([0.85, -0.45, 0.6], dtype=np.float64)[:n_gaussians]
    sigmas = np.asarray([0.085, 0.12, 0.075], dtype=np.float64)[:n_gaussians]
    sigmas = sigmas * float(max(domain.L))
    cached = {'centers': centers, 'amplitudes': amplitudes, 'sigmas': sigmas, 'baseline': 1.0}
    _STEP2_MMS_PARAMETER_CACHE[domain.name] = cached
    return cached

def _step2_boundary_factor_derivatives(domain, X, Y):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if domain.name == 'circle':
        cx, cy = map(float, domain.center)
        R = float(domain.radius)
        dx, dy = (X - cx, Y - cy)
        b = 1.0 - (dx * dx + dy * dy) / (R * R)
        bx = -2.0 * dx / (R * R)
        by = -2.0 * dy / (R * R)
        lap_b = np.full_like(b, -4.0 / (R * R))
        return (b, bx, by, lap_b)
    if domain.name == 'square':
        Lx, Ly = map(float, domain.L)
        xh = (X - float(domain.bbox_min[0])) / Lx
        yh = (Y - float(domain.bbox_min[1])) / Ly
        px, py = (xh * (1.0 - xh), yh * (1.0 - yh))
        dpx, dpy = ((1.0 - 2.0 * xh) / Lx, (1.0 - 2.0 * yh) / Ly)
        ddpx = np.full_like(X, -2.0 / (Lx * Lx))
        ddpy = np.full_like(Y, -2.0 / (Ly * Ly))
        b = px * py
        return (b, dpx * py, px * dpy, ddpx * py + px * ddpy)
    coeffs = _polygon_edge_distance_coeffs(domain.vertices)
    scale = float(max(domain.L))
    distances = [(a * X + b * Y + c) / scale for a, b, c in coeffs]
    b_value = np.ones_like(X)
    for value in distances:
        b_value *= value
    bx = np.zeros_like(X)
    by = np.zeros_like(X)
    lap_b = np.zeros_like(X)
    n_edges = len(distances)
    for i in range(n_edges):
        product_i = np.ones_like(X)
        for k in range(n_edges):
            if k != i:
                product_i *= distances[k]
        bx += coeffs[i, 0] / scale * product_i
        by += coeffs[i, 1] / scale * product_i
        for j in range(i + 1, n_edges):
            product_ij = np.ones_like(X)
            for k in range(n_edges):
                if k != i and k != j:
                    product_ij *= distances[k]
            grad_dot = (coeffs[i, 0] * coeffs[j, 0] + coeffs[i, 1] * coeffs[j, 1]) / (scale * scale)
            lap_b += 2.0 * grad_dot * product_ij
    mask = domain.inside(np.column_stack([X.reshape(-1), Y.reshape(-1)])).reshape(X.shape)
    normalization = max(float(np.max(np.abs(b_value[mask]))), 1e-300)
    return (b_value / normalization, bx / normalization, by / normalization, lap_b / normalization)

def manufactured_solution(domain, X, Y):
    """Nonzero-mean Gaussian manufactured source for Step 2 and performance.

    u=b(x)[1+sum_l A_l exp(-|x-c_l|^2/(2 sigma_l^2))], where b=0 on
    the physical boundary. The analytic f=-Delta u is neither constant nor
    mean-zero on the circle. The same deterministic parameters are reused at
    every M so the M-curves represent quadrature refinement of one PDE.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    b, bx, by, lap_b = _step2_boundary_factor_derivatives(domain, X, Y)
    params = _step2_gaussian_parameters(domain)
    w = np.full_like(X, float(params['baseline']))
    wx = np.zeros_like(X)
    wy = np.zeros_like(X)
    lap_w = np.zeros_like(X)
    for center, amplitude, sigma in zip(params['centers'], params['amplitudes'], params['sigmas']):
        dx = X - float(center[0])
        dy = Y - float(center[1])
        sigma2 = float(sigma * sigma)
        radius2 = dx * dx + dy * dy
        gaussian = float(amplitude) * np.exp(-0.5 * radius2 / sigma2)
        w += gaussian
        wx += -dx * gaussian / sigma2
        wy += -dy * gaussian / sigma2
        lap_w += gaussian * (radius2 / (sigma2 * sigma2) - 2.0 / sigma2)
    u = b * w
    f = -(lap_b * w + 2.0 * (bx * wx + by * wy) + b * lap_w)
    mask = domain.inside(np.column_stack([X.reshape(-1), Y.reshape(-1)])).reshape(X.shape)
    u = np.where(mask, u, 0.0)
    f = np.where(mask, f, 0.0)
    inside_f = f[mask]
    mean_f = float(np.mean(inside_f))
    rms_f = math.sqrt(float(np.mean(inside_f * inside_f)))
    ratio = abs(mean_f) / max(rms_f, 1e-300)
    audit_key = (domain.name, int(X.shape[-1]))
    if audit_key not in _STEP2_SOURCE_MEAN_AUDIT:
        print(f'[Step 2/source audit] {domain.name}: M={X.shape[-1]}, mean(f)={mean_f:.6e}, rms(f)={rms_f:.6e}, |mean|/rms={ratio:.3e}')
        _STEP2_SOURCE_MEAN_AUDIT.add(audit_key)
    if ratio < SECTION44_SOURCE_MEAN_RMS_MIN:
        raise RuntimeError(f'{domain.name} Gaussian source is numerically mean-zero: |mean(f)|/rms(f)={ratio:.3e}.')
    return (u, f)

def _step2_distributed_reference(domain, M):
    """Compute the exact/source fields once for one domain and quadrature grid."""
    key = (str(domain.name), int(M))
    cached = _STEP2_DISTRIBUTED_REFERENCE_CACHE.get(key)
    if cached is not None:
        return cached
    t0 = time.perf_counter()
    X, Y, _, mask, h = cell_centered_grid(domain, int(M))
    u_exact, source = manufactured_solution(domain, X, Y)
    cached = {'X': X, 'Y': Y, 'mask': mask, 'h': float(h), 'u_exact': u_exact, 'f': source, 'generation_time_s': float(time.perf_counter() - t0)}
    _STEP2_DISTRIBUTED_REFERENCE_CACHE[key] = cached
    return cached

def _step2_uniform_points(domain, n, seed_offset):
    rng = _stable_domain_rng(domain, offset=seed_offset)
    points = []
    while len(points) < int(n):
        candidates = domain.bbox_min[None, :] + rng.random((max(128, 2 * int(n)), 2)) * domain.L[None, :]
        points.extend(candidates[domain.inside(candidates)].tolist())
    return np.asarray(points[:n], dtype=np.float64)

def _step2_green_reference(domain, targets, sources):
    rows = []
    if domain.name == 'circle':
        label = 'analytical disk Green function'
        for source in sources:
            rows.append(analytical_disk_green(domain, targets[:, 0], targets[:, 1], source))
    elif domain.name == 'square':
        label = f'exponentially converged rectangle Green series ({SECTION43_GREEN_SERIES_TERMS} modes)'
        for source in sources:
            rows.append(accurate_rectangle_green(domain, targets[:, 0], targets[:, 1], source))
    elif domain.name == 'triangle':
        label = f'exact right-triangle image of the rectangle Green series ({SECTION43_GREEN_SERIES_TERMS} modes)'
        for source in sources:
            rows.append(accurate_right_triangle_green(domain, targets[:, 0], targets[:, 1], source))
    else:
        label = f'nested-grid FDM(AMG) reference {SECTION44_GREEN_FDM_LEVELS} with extrapolation'
        for source in sources:
            rows.append(converged_polygon_fdm_amg_green(domain, targets[:, 0], targets[:, 1], source, SECTION44_GREEN_FDM_LEVELS))
        release_polygon_fdm_amg_cache(domain.name)
    return (np.asarray(rows, dtype=np.float64), label)

def _step2_green_validation_data(domain):
    """Independent source-target data with a pairwise near-source mask."""
    cached = _STEP2_GREEN_REFERENCE_CACHE.get(domain.name)
    if cached is not None:
        return cached
    targets = _step2_uniform_points(domain, SECTION44_GREEN_TARGET_MAX, seed_offset=7103)
    sources = _step2_uniform_points(domain, SECTION44_GREEN_SOURCE_COUNT, seed_offset=7301)
    reference, label = _step2_green_reference(domain, targets, sources)
    h_reference = float(np.min(domain.L) / SECTION44_GREEN_TARGET_M)
    valid_pairs = np.isfinite(reference)
    for source_id, source in enumerate(sources):
        valid_pairs[source_id] &= np.linalg.norm(targets - source[None, :], axis=1) > 1.5 * h_reference
    area = _domain_area_from_grid(domain)
    cached = {'targets': targets, 'sources': sources, 'reference': reference, 'valid_pairs': valid_pairs, 'area': area, 'label': label, 'target_count': int(len(targets)), 'source_count': int(len(sources)), 'valid_pair_fraction': float(np.mean(valid_pairs))}
    _STEP2_GREEN_REFERENCE_CACHE[domain.name] = cached
    return cached

def estimate_epsilon_G(model, validation_data):
    """Pairwise-masked estimate of the Section-3 L2(Omega_x x Omega_xi) norm."""
    prediction = []
    for source in validation_data['sources']:
        prediction.append(npack(model.green_eval(validation_data['targets'], source)))
    prediction = np.asarray(prediction, dtype=np.float64)
    reference = validation_data['reference']
    valid_pairs = validation_data['valid_pairs']
    difference = prediction - reference
    source_error_means = []
    source_reference_means = []
    for source_id in range(len(validation_data['sources'])):
        valid = valid_pairs[source_id]
        if not np.any(valid):
            continue
        source_error_means.append(float(np.mean(difference[source_id, valid] ** 2)))
        source_reference_means.append(float(np.mean(reference[source_id, valid] ** 2)))
    area = float(validation_data['area'])
    epsilon_g = area * math.sqrt(float(np.mean(source_error_means)))
    reference_norm = area * math.sqrt(float(np.mean(source_reference_means)))
    return {'epsilon_G': float(epsilon_g), 'epsilon_G_relative': float(epsilon_g / max(reference_norm, 1e-300)), 'green_reference_norm': float(reference_norm), 'valid_pair_fraction': float(validation_data['valid_pair_fraction'])}

def _fixed_source_raw_rank_statistics(domain, q, K, sources, boundary):
    """Raw Section-3 rank distribution over independent fixed sources."""
    count = min(int(SECTION44_RANK_SOURCE_COUNT), len(sources))
    ids = np.linspace(0, len(sources) - 1, count).round().astype(int)
    ranks, conditions = ([], [])
    for source in np.asarray(sources)[ids]:
        source_hat = domain.normalize(source.reshape(1, 2))[0]
        r_cell = np.floor(int(q) * source_hat).astype(np.int64)
        r_cell = np.clip(r_cell, 0, int(q) - 1)
        B, rhs = build_cell_basis_rhs_torch(source.reshape(1, 2), boundary, domain, q, K, r_cell)
        A = torch.cat([torch.ones_like(rhs), B], dim=1)
        diagnostic = raw_matrix_spectrum_diagnostics(A, RANK_TOL)
        ranks.append(diagnostic['rank'])
        conditions.append(diagnostic['eff_cond'])
        del A, B, rhs
    return {'raw_fixed_source_rank_min': int(np.min(ranks)), 'raw_fixed_source_rank_median': float(np.median(ranks)), 'raw_fixed_source_rank_max': int(np.max(ranks)), 'raw_fixed_source_eff_cond_max': float(np.max(conditions)), 'raw_rank_source_count': int(len(ranks))}

def run_step2_alpha_mode_audit(domain_name='circle', q=4, K=3):
    """Fair global/cellwise comparison on the same source and Green validation sets."""
    domain = DOMAINS[domain_name]
    sources_per_cell = _multi_sources_per_cell(q)
    validation_per_cell = _multi_validation_per_cell(q)
    sources, _ = domain.sample_sources_stratified(q, sources_per_cell, seed=SEED)
    validation_sources, _ = domain.sample_sources_stratified(q, validation_per_cell, seed=SEED + 7919)
    global_fit = train_lgnn_global_gpu(domain, q, K, n_boundary=BOUNDARY_POINTS, sources=sources, validation_sources=validation_sources, rcond=GPU_BLOCK_RCOND)
    cellwise_fit = train_lgnn_cellwise_gpu(domain, q, K, n_sources=len(sources), n_boundary=BOUNDARY_POINTS, seed=SEED, sources_per_cell=sources_per_cell, val_sources_per_cell=validation_per_cell, rcond=GPU_BLOCK_RCOND)
    validation = _step2_green_validation_data(domain)
    rows = []
    for mode, fit in [('global', global_fit), ('cellwise', cellwise_fit)]:
        green = estimate_epsilon_G(fit['model'], validation)
        rows.append({'domain': domain_name, 'q': int(q), 'K': int(K), 'alpha_mode': mode, 'epsilon_T': float(fit['train_residual']), 'epsilon_G': green['epsilon_G'], 'epsilon_G_relative': green['epsilon_G_relative'], 'model_columns': int(fit['n_columns']), 'train_time_s': float(fit['train_time'])})
    audit = pd.DataFrame(rows)
    print_df('Step 2 global-versus-cellwise epsilon_G gate', audit)
    return audit

def scan_section44_green_candidates():
    if SECTION44_SOLVER != 'box_mfs_svd_arnoldi' or S_STAR != SECTION44_SOLVER:
        raise RuntimeError('Section 4.4 must use the configured bounding-box MFS-SVD solver.')
    rows = []
    model_cache = {}
    for domain_name in DISTRIBUTED_DOMAIN_NAMES:
        domain = DOMAINS[domain_name]
        validation = _step2_green_validation_data(domain)
        for order, (q, K) in enumerate(SECTION44_FIXED_CANDIDATES, start=1):
            sources_per_cell = _multi_sources_per_cell(q)
            validation_per_cell = _multi_validation_per_cell(q)
            if STEP2_ALPHA_MODE != 'cellwise':
                raise ValueError('Section 4.4 is defined for cellwise coefficients.')
            if DEVICE.type == 'cuda':
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            trained = train_lgnn_cellwise_gpu(domain, q=q, K=K, n_sources=SECTION44_BASE_SOURCES, n_boundary=BOUNDARY_POINTS, seed=SEED, sources_per_cell=sources_per_cell, val_sources_per_cell=validation_per_cell, rcond=BOX_MFS_RCOND)
            backend = str(trained.get('solver_backend', ''))
            if 'mfs_svd' not in backend:
                raise RuntimeError(f'Section 4.4 expected MFS-SVD, received backend={backend!r}.')
            green = estimate_epsilon_G(trained['model'], validation)
            raw_rank = _fixed_source_raw_rank_statistics(domain, q, K, validation['sources'], trained['C_omega']['xb'])
            validation_cells = source_cell_indices(domain, validation['sources'], q)
            covered_cells = len(np.unique(validation_cells[:, 1] * q + validation_cells[:, 0]))
            occupied_cells = int(trained['occupied_source_cells'])
            key = (domain_name, int(q), int(K))
            model_cache[key] = trained
            row = {'domain': domain_name, 'candidate_order': int(order), 'q': int(q), 'K': int(K), 'alpha_mode': 'source-cell-conditioned', 'epsilon_G': green['epsilon_G'], 'epsilon_G_relative': green['epsilon_G_relative'], 'epsilon_G_definition': 'sampled L2(Omega_x x Omega_xi)', 'green_reference': validation['label'], 'green_target_count': validation['target_count'], 'green_source_count': validation['source_count'], 'green_valid_pair_fraction': green['valid_pair_fraction'], 'green_source_cell_coverage': covered_cells / max(occupied_cells, 1), 'epsilon_T': float(trained['train_residual']), 'epsilon_train': float(trained['train_residual']), 'train_residual': float(trained['train_residual']), 'validation_residual': float(trained['val_residual']), **raw_rank, 'effective_rank': float(raw_rank['raw_fixed_source_rank_median']), 'rank': float(raw_rank['raw_fixed_source_rank_median']), 'mfs_retained_modes_total': int(trained['mfs_retained_modes_total']), 'mfs_eff_cond': float(trained['mfs_eff_cond']), 'mfs_projected_raw_eff_cond': float(trained['mfs_projected_raw_eff_cond']), 'mfs_projection_error': float(trained['mfs_projection_error']), 'N_qK': int(trained['N_qK']), 'N_auxiliary': int(trained.get('N_auxiliary', 0)), 'occupied_source_cells': occupied_cells, 'active_model_cost': int(1 + occupied_cells * trained['N_qK']), 'allocated_model_cost': int(trained['n_columns']), 'cellwise_cost': int(q * q * trained['N_qK']), 'model_cost': int(trained['n_columns']), 'model_columns': int(trained['n_columns']), 'actual_Ns': int(trained['actual_Ns']), 'actual_val_sources': int(trained['actual_val_sources']), 'train_time_s': float(trained['train_time']), 'mfs_build_time_s': float(trained['build_time']), 'mfs_solve_time_s': float(trained['solve_time']), 'solver_backend': trained['solver_backend']}
            rows.append(row)
    training = pd.DataFrame(rows)
    return (training, training.copy(), model_cache)

def _local_M_slopes(curve):
    ordered = curve.sort_values('M')
    M = ordered['M'].to_numpy(dtype=float)
    error = ordered['rel_l2_error'].to_numpy(dtype=float)
    return np.diff(np.log(error)) / np.diff(np.log(M))

def _plateau_summary(curve):
    ordered = curve.sort_values('M')
    slopes = _local_M_slopes(ordered)
    tail = ordered.iloc[-1]
    return {'domain': tail['domain'], 'q': int(tail['q']), 'K': int(tail['K']), 'epsilon_G': float(tail['epsilon_G']), 'epsilon_G_relative': float(tail['epsilon_G_relative']), 'epsilon_T': float(tail['epsilon_T']), 'largest_M': int(tail['M']), 'tail_error': float(tail['rel_l2_error']), 'last_local_slope': float(slopes[-1]) if slopes.size else np.nan}

def _section44_plot_data_table(df_domain):
    """Return exactly the numerical values displayed in one domain figure."""
    columns = ['domain', 'K', 'q', 'M', 'epsilon_G', 'epsilon_G_relative', 'green_bound_relative', 'rel_l2_error']
    table = df_domain.loc[:, columns].copy().sort_values(['K', 'q', 'M'])
    table['second_order_guide'] = np.nan
    for K in SECTION44_K_LIST:
        anchor_mask = (table['K'] == K) & (table['q'] == SECTION44_Q_LIST[0])
        anchor = table.loc[anchor_mask].sort_values('M')
        if anchor.empty:
            continue
        M_values = anchor['M'].to_numpy(dtype=float)
        errors = anchor['rel_l2_error'].to_numpy(dtype=float)
        guide = errors[0] * (M_values[0] / M_values) ** 2
        table.loc[anchor.index, 'second_order_guide'] = guide
    return table.reset_index(drop=True)

def _plot_error_balance_domain(df_domain):
    domain_name = str(df_domain.iloc[0]['domain'])
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(SECTION44_Q_LIST)))
    for axis, K in zip(axes.reshape(-1), SECTION44_K_LIST):
        panel = df_domain[df_domain['K'] == K]
        for color, q in zip(colors, SECTION44_Q_LIST):
            curve = panel[panel['q'] == q].sort_values('M')
            if curve.empty:
                continue
            eps_g = float(curve.iloc[0]['epsilon_G_relative'])
            green_bound = float(curve.iloc[0]['green_bound_relative'])
            axis.loglog(curve['M'], curve['rel_l2_error'], marker='o', linewidth=1.7, color=color, label=f'$q={q}$: measured solution error')
            axis.axhline(green_bound, linestyle=':', linewidth=1.25, color=color, alpha=0.9, label=f'$q={q}$: $B_G(f)=\\|f\\|_2\\epsilon_G/\\|u\\|_2$$={green_bound:.1e}$ ($\\epsilon_G^{{rel}}={eps_g:.1e}$)')
        anchor = panel[panel['q'] == SECTION44_Q_LIST[0]].sort_values('M')
        if not anchor.empty:
            M_values = anchor['M'].to_numpy(dtype=float)
            errors = anchor['rel_l2_error'].to_numpy(dtype=float)
            guide = errors[0] * (M_values[0] / M_values) ** 2
            axis.loglog(M_values, guide, '--', color='0.35', linewidth=1.2, label='$O(M^{-2})$ guide')
        axis.set_title(f'{domain_name}: fixed $K={K}$')
        axis.set_xlabel('Interior grid points per direction M')
        axis.set_ylabel('Reported relative L2 solution error')
        axis.grid(True, which='both', alpha=0.25)
        axis.legend(fontsize=6, ncol=2)
        axis.text(0.02, 0.02, 'Dotted lines are upper bounds induced by sampled $\\epsilon_G$, not lower floors.', transform=axis.transAxes, fontsize=7, va='bottom')
    return fig

def run_section_44_training_quadrature_balance():
    if RUN_STEP2_ALPHA_MODE_AUDIT:
        run_step2_alpha_mode_audit()
    training, candidates, model_cache = scan_section44_green_candidates()
    rows, figures, plateau_rows = ([], {}, [])
    for domain_name in DISTRIBUTED_DOMAIN_NAMES:
        domain = DOMAINS[domain_name]
        chosen = candidates[candidates['domain'] == domain_name].sort_values(['K', 'q'])
        for _, candidate in chosen.iterrows():
            q, K = (int(candidate['q']), int(candidate['K']))
            trained = model_cache[domain_name, q, K]
            for M in SECTION44_M_LIST:
                reference_data = _step2_distributed_reference(domain, int(M))
                if DEVICE.type == 'cuda':
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                evaluation_status = 'completed'
                try:
                    _, _, pred, exact, source_grid, mask, h = evaluate_distributed_source_fft_auto(trained['model'], domain, int(M), progress=False, reference_data=reference_data)
                except MemoryError as exc:
                    evaluation_status = 'skipped_memory_preflight'
                    print(f'[Section 4.4 skipped, no method substitution] {exc}')
                    exact, source_grid = (reference_data['u_exact'], reference_data['f'])
                    mask, h = (reference_data['mask'], reference_data['h'])
                    pred = np.full_like(exact, np.nan)
                if DEVICE.type == 'cuda':
                    torch.cuda.synchronize()
                eval_time = time.perf_counter() - t0
                inside_source = source_grid[mask]
                rows.append({**candidate.to_dict(), 'M': int(M), 'h': float(h), 'source_mean': float(np.mean(inside_source)), 'source_rms': math.sqrt(float(np.mean(inside_source * inside_source))), 'rel_l2_error': rel_l2_np(pred, exact, mask), 'source_l2_norm': float(h * np.linalg.norm(source_grid[mask].ravel())), 'exact_l2_norm': float(h * np.linalg.norm(exact[mask].ravel())), 'green_bound_relative': float(h * np.linalg.norm(source_grid[mask].ravel()) * float(candidate['epsilon_G']) / max(h * np.linalg.norm(exact[mask].ravel()), 1e-300)), 'eval_time_s': float(eval_time), 'evaluation_status': evaluation_status, 'reference_generation_time_s': float(reference_data['generation_time_s']), 'reference_cache_key': f'{domain_name}:M={int(M)}', 'solver': SECTION44_SOLVER, 'fft_grid_mode': FFT_GRID_MODE, 'fft_memory_mode': getattr(evaluate_distributed_source_fft_auto, 'last_mode', 'unknown')})
                if DEVICE.type == 'cuda':
                    torch.cuda.empty_cache()
        for cache_key in tuple(_STEP2_DISTRIBUTED_REFERENCE_CACHE):
            if cache_key[0] == domain_name:
                _STEP2_DISTRIBUTED_REFERENCE_CACHE.pop(cache_key, None)
        gc.collect()
    balance = pd.DataFrame(rows)
    for domain_name in DISTRIBUTED_DOMAIN_NAMES:
        domain_rows = balance[balance['domain'] == domain_name]
        plot_data = _section44_plot_data_table(domain_rows)
        print_df(f'Section 4.4 {domain_name}: plotted epsilon_G and error data', plot_data, max_rows=100000)
        figures[domain_name] = _plot_error_balance_domain(plot_data)
        for _, curve in domain_rows.groupby(['q', 'K']):
            plateau_rows.append(_plateau_summary(curve))
    plateaus = pd.DataFrame(plateau_rows)
    return (training, candidates, balance, plateaus, figures, model_cache)
