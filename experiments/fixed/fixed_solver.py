def _section42_qr_singular_values(matrix):
    """Singular values from the square R factor, avoiding a tall-matrix SVD."""
    householder, _ = torch.geqrf(matrix)
    ncols = matrix.shape[1]
    R = torch.triu(householder[:ncols, :])
    return torch.linalg.svdvals(R)

def _section42_rank_condition(singular_values, relative_tolerance):
    if singular_values.numel() == 0:
        return (0, np.nan)
    threshold = float(relative_tolerance) * singular_values[0]
    kept = singular_values[singular_values > threshold]
    if kept.numel() == 0:
        return (0, np.nan)
    rank = int(kept.numel())
    condition = float((kept[0] / kept[-1]).detach().cpu())
    return (rank, condition)

def _section42_solve_cached(A_t, rhs_t, solver_spec, shared, domain=None, boundary=None):
    """Solve one cached Section 4.2 system; raw rank is computed separately."""
    mode = solver_spec['mode']
    rcond = solver_spec.get('rcond', None)
    if mode == 'direct_ls':
        alpha = torch.linalg.lstsq(A_t, rhs_t).solution
        rank, eff_cond = _section42_rank_condition(shared['svals_A'], RANK_TOL)
    elif mode == 'colnorm_lstsq':
        try:
            alpha_scaled = torch.linalg.lstsq(shared['A_scaled'], rhs_t, rcond=rcond).solution
        except TypeError:
            alpha_scaled = torch.linalg.lstsq(shared['A_scaled'], rhs_t).solution
        alpha = alpha_scaled / shared['col_safe']
        rank, eff_cond = _section42_rank_condition(shared['svals_scaled'], rcond if rcond is not None else RANK_TOL)
    elif mode == 'gpu_qr_svd':
        alpha, rank, eff_cond, residual = gpu_qr_svd_dense(A_t, rhs_t[:, None], rcond=rcond or GPU_BLOCK_RCOND)
        alpha = alpha.reshape(-1)
    elif mode == 'box_mfs_svd_arnoldi':
        return solve_box_mfs_svd_arnoldi(A_t, rhs_t, domain, boundary, rcond=rcond if rcond is not None else BOX_MFS_RCOND)
    elif mode == 'pivoted_qr':
        return solve_coefficients(npack(A_t), npack(rhs_t), solver_spec)
    else:
        raise ValueError(f'Unsupported Section 4.2 solver mode={mode!r}.')
    residual = torch.linalg.norm(A_t @ alpha - rhs_t) / torch.clamp(torch.linalg.norm(rhs_t), min=1e-300)
    return {'alpha': alpha, 'rank': int(rank), 'train_residual': float(residual.detach().cpu()), 'eff_cond': float(eff_cond), 'max_abs_alpha': float(torch.max(torch.abs(alpha)).detach().cpu())}

def _section42_rectangle_series(eigen_coordinate, transverse_coordinate, source_eigen, source_transverse, eigen_length, transverse_length, terms=SECTION43_GREEN_SERIES_TERMS, mode_chunk=128):
    """Exponentially convergent separated rectangle Green series."""
    eigen_coordinate = np.asarray(eigen_coordinate, dtype=np.float64).reshape(-1)
    transverse_coordinate = np.asarray(transverse_coordinate, dtype=np.float64).reshape(-1)
    result = np.zeros_like(eigen_coordinate)
    lower = np.minimum(transverse_coordinate, float(source_transverse))
    upper = np.maximum(transverse_coordinate, float(source_transverse))
    gap = upper - lower
    for mode0 in range(1, int(terms) + 1, int(mode_chunk)):
        mode1 = min(mode0 + int(mode_chunk), int(terms) + 1)
        mode = np.arange(mode0, mode1, dtype=np.float64)[:, None]
        wave = math.pi * mode / float(eigen_length)
        sine_source = np.sin(math.pi * mode[:, 0] * float(source_eigen) / float(eigen_length))[:, None]
        sine_target = np.sin(math.pi * mode * eigen_coordinate[None, :] / float(eigen_length))
        left = -np.expm1(-2.0 * wave * lower[None, :])
        right = -np.expm1(-2.0 * wave * (float(transverse_length) - upper[None, :]))
        denominator = -np.expm1(-2.0 * wave * float(transverse_length))
        hyperbolic_ratio = 0.5 * np.exp(-wave * gap[None, :]) * left * right / denominator
        result += 2.0 / float(eigen_length) * np.sum(sine_source * sine_target * hyperbolic_ratio / wave, axis=0)
    return result

def _section42_rectangle_green(domain, X, Y, source):
    source = np.asarray(source, dtype=np.float64).reshape(2)
    shape = np.asarray(X).shape
    x = np.asarray(X, dtype=np.float64).reshape(-1) - float(domain.bbox_min[0])
    y = np.asarray(Y, dtype=np.float64).reshape(-1) - float(domain.bbox_min[1])
    source_x = float(source[0] - domain.bbox_min[0])
    source_y = float(source[1] - domain.bbox_min[1])
    length_x, length_y = map(float, domain.L)
    use_x_modes = np.abs(y - source_y) >= np.abs(x - source_x)
    values = np.zeros_like(x)
    if np.any(use_x_modes):
        values[use_x_modes] = _section42_rectangle_series(x[use_x_modes], y[use_x_modes], source_x, source_y, length_x, length_y)
    if np.any(~use_x_modes):
        values[~use_x_modes] = _section42_rectangle_series(y[~use_x_modes], x[~use_x_modes], source_y, source_x, length_y, length_x)
    return values.reshape(shape)

def _section42_reference_field(domain, X, Y, source):
    if domain.name == 'circle':
        return analytical_disk_green(domain, X, Y, source)
    if domain.name == 'square':
        return _section42_rectangle_green(domain, X, Y, source)
    if domain.name == 'triangle':
        length = float(domain.L[0])
        source_local = np.asarray(source, dtype=np.float64) - domain.bbox_min
        reflected = domain.bbox_min + np.array([length - source_local[1], length - source_local[0]], dtype=np.float64)
        reference = _section42_rectangle_green(domain, X, Y, source)
        reference -= _section42_rectangle_green(domain, X, Y, reflected)
        return np.where(domain.inside(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape), reference, np.nan)
    raise ValueError(f'Unsupported Section 4.2 domain: {domain.name}')

def run_section_42_solver_selection(M_eval=160):
    solver_label_by_mode = {'direct_ls': 'Direct LS', 'colnorm_1e-10': 'Col Norm (rcond=1e-10)', 'colnorm_1e-12': 'Col Norm (rcond=1e-12)', 'colnorm_1e-14': 'Col Norm (rcond=1e-14)', 'pivoted_qr': 'Pivited QR', 'box_mfs_svd_arnoldi': 'MFS-SVD'}
    solver_specs_42 = [spec for spec in SOLVER_SPECS if spec['name'] in solver_label_by_mode]
    rows = []
    for domain_name in ('circle', 'square', 'triangle'):
        domain = DOMAINS[domain_name]
        source = np.asarray(domain.source_default, dtype=np.float64)
        X, Y, pts, base_mask, h = domain.grid(M_eval)
        reference = _section42_reference_field(domain, X, Y, source)
        eval_mask = masked_near_source(X, Y, source, h, base_mask, radius_cells=MASK_SOURCE_RADIUS_CELLS)
        xb, normals, btypes = domain.sample_boundary(BOUNDARY_POINTS)
        xs = source.reshape(1, 2)
        collocation = {'xb': xb, 'xb_hat': domain.normalize(xb), 'normals': normals, 'btypes': btypes, 'xs': xs, 'xs_hat': domain.normalize(xs), 'domain_name': domain.name}
        for q in Q_SOLVER_LIST:
            for K in SECTION42_K_LIST:
                A, rhs, metas = build_A_b(domain, collocation, q=q, K=K, use_a0=True)
                A_t = tpack(A)
                rhs_t = tpack(rhs).reshape(-1)
                col_norm = torch.linalg.norm(A_t, dim=0)
                col_safe = torch.where(col_norm > 0, col_norm, torch.ones_like(col_norm))
                A_scaled = A_t / col_safe
                shared = {'col_safe': col_safe, 'A_scaled': A_scaled, 'svals_A': _section42_qr_singular_values(A_t), 'svals_scaled': _section42_qr_singular_values(A_scaled)}
                raw_rank, raw_condition = _section42_rank_condition(shared['svals_A'], RANK_TOL)
                for solver_spec in solver_specs_42:
                    print(f"[4.2.1] {domain_name} q={q}, K={K}, solver={solver_spec['name']}")
                    solved = _section42_solve_cached(A_t, rhs_t, solver_spec, shared, domain=domain, boundary=xb)
                    model = LGNNModel2D(domain, q=q, K=K, alpha=solved['alpha'], use_a0=True, image_meta=metas[0], alpha_mode='global')
                    with torch.no_grad():
                        if solver_spec['mode'] == 'box_mfs_svd_arnoldi':
                            prediction_flat = npack(evaluate_box_mfs_point_solution(domain, q, K, source, pts, solved['stable_transform'], solved['stable_beta']))
                        else:
                            prediction_flat = npack(model.green_eval(pts, source))
                    prediction = prediction_flat.reshape(M_eval, M_eval)
                    rows.append({'domain': domain_name, 'q': int(q), 'K': int(K), 'solver': solver_spec['name'], 'solver_label': solver_label_by_mode[solver_spec['name']], 'solver_backend': solved.get('solver_backend', solver_spec['mode']), 'N_qK': int(A_t.shape[1] - 1), 'n_columns': int(A_t.shape[1]), 'raw_numerical_rank': int(raw_rank), 'effective_rank': int(raw_rank), 'rank': int(raw_rank), 'solver_retained_modes': int(solved['rank']), 'train_residual': float(solved['train_residual']), 'rel_l2_error': rel_l2_np(prediction, reference, eval_mask), 'raw_eff_cond': float(raw_condition), 'solver_eff_cond': float(solved['eff_cond']), 'eff_cond': float(solved['eff_cond']), 'mfs_projected_raw_eff_cond': float(solved.get('raw_eff_cond', np.nan)), 'mfs_projection_error': float(solved.get('box_projection_error', np.nan)), 'point_source_alpha_scope': 'one active source cell', 'evaluation_grid_M': int(M_eval), 'evaluation_points': int(len(pts)), 'max_abs_alpha': float(solved['max_abs_alpha'])})
                del A_t, rhs_t, A_scaled, shared
                if DEVICE.type == 'cuda':
                    torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    figures = plot_solver_selection(df)
    return (df, figures)
if 'DOMAINS' not in globals() and 'make_domains' in globals():
    DOMAINS = make_domains()
