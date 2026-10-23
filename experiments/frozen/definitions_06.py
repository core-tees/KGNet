"""Section 4.7.1: review-gate checks (WP1).

Run after the base Section 4 and Section 4.5 *definition* cells. Set
RUN_SECTION45=False before the latter. No earlier experiment outputs are needed.
"""
import json as _g47_json
import platform as _g47_platform
from datetime import datetime as _g47_datetime
G47_PROTOCOL_VERSION = 'review-v3-20261001-all-images-merged'
G47_DIAGNOSTIC_ONLY = False
G47_ROOT = Path('gate/results/final')
G47_RUN_ID = globals().get('G47_RUN_ID', _g47_datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
G47_OUT = globals().get('G47_OUT', G47_ROOT / G47_RUN_ID)
G47_QK = {name: (int(SECTION45_LOOSE_SELECTIONS[name]['q']), int(SECTION45_LOOSE_SELECTIONS[name]['K'])) for name in ('circle', 'triangle', 'square')}
G47_EXTRA_QK = {name: ((16, pair[1]),) for name, pair in G47_QK.items() if pair[0] != 16}
G47_N_TEST = 50
G47_N_TUNE = 5
G47_M_POINT = 128
G47_M_DISTRIBUTED = 128
G47_WARMUPS = 3
G47_REPEATS = 20
G47_MFS_RCOND = 1e-12
G47_CELL_LOG_C0 = math.pi / 4.0 - 1.5 - 0.5 * math.log(2.0)
G47_MODEL_CACHE = globals().get('G47_MODEL_CACHE', {})
G47_GEOFNO_CACHE = globals().get('G47_GEOFNO_CACHE', {})
G47_OFFLINE_REPEATS = 3
G47_COLD_WORKER = globals().get('G47_COLD_WORKER', None)
G47_OFFLINE_RECORDS = globals().get('G47_OFFLINE_RECORDS', [])
G47_CPU_THREADS = 8
G47_GEOFNO_DOMAINS = ('circle', 'square', 'triangle')
RUN_SECTION471 = False

def g47_fix_threads():
    """Also limit already imported BLAS libraries in a live notebook kernel."""
    import os
    from threadpoolctl import threadpool_limits
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = str(G47_CPU_THREADS)
    torch.set_num_threads(G47_CPU_THREADS)
    globals()['_g47_thread_limit'] = threadpool_limits(limits=G47_CPU_THREADS)

def g47_bundle():
    """Portable definitions, embedded when this notebook is built."""
    import ast
    import base64
    import zlib
    encoded = globals().get('G47_EMBEDDED_BUNDLE')
    if not encoded:
        candidates = [Path.cwd() / 'Section4_20260925_WP1_WP2.ipynb']
        candidates += [Path(G47_COLD_WORKER).parent / candidates[0].name] if G47_COLD_WORKER else []
        for path in candidates:
            if not path.is_file():
                continue
            notebook = _g47_json.loads(path.read_text(encoding='utf-8'))
            for cell in notebook['cells']:
                if cell.get('id') != 'section471-wp1-code':
                    continue
                for node in ast.parse(''.join(cell['source'])).body:
                    if isinstance(node, ast.Assign) and any((isinstance(t, ast.Name) and t.id == 'G47_EMBEDDED_BUNDLE' for t in node.targets)):
                        encoded = ast.literal_eval(node.value)
        if not encoded:
            raise FileNotFoundError('Copy the complete updated WP1 code cell, including G47_EMBEDDED_BUNDLE.')
    return _g47_json.loads(zlib.decompress(base64.b64decode(encoded)))

def g47_load_wp2_definitions():
    if globals().get('G47_WP2_PROTOCOL_VERSION') != G47_PROTOCOL_VERSION:
        exec(compile(g47_bundle()['wp2'], 'embedded_wp2', 'exec'), globals())

def g47_assert_review_protocol():
    """Reject stale definitions or a shortened run mislabeled as a review run."""
    g47_load_wp2_definitions()
    required = ('g47_cold_offline', 'g47_batch_timing', 'g47_wp2_matched', 'g47_wp2_qk_for_domain', 'g47_largest_batch', 'g47_mfs_predict', 'g47_lgnn_predict', 'run_section_472_wp2')
    stale = [name for name in required if getattr(globals().get(name), '__g47_protocol_version__', None) != G47_PROTOCOL_VERSION]
    if stale:
        raise RuntimeError(f'Stale Section 4.7 definitions: {stale}. Reload both NEW gate cells.')
    if not G47_DIAGNOSTIC_ONLY:
        actual = (G47_N_TEST, G47_N_TUNE, G47_WARMUPS, G47_REPEATS, G47_OFFLINE_REPEATS)
        if actual != (50, 5, 3, 20, 3) or not G47_WP2_COLD_PROCESS:
            raise RuntimeError(f'Non-review timing settings {actual}, cold={G47_WP2_COLD_PROCESS}. Use G47_DIAGNOSTIC_ONLY=True only for labeled smoke tests.')
        if (G47_WP2_LGNN_BATCH, G47_WP2_MFS_BATCH) != (50, 50) or not G47_WP2_VERIFY:
            raise RuntimeError('Review runs require maximum-fitting batching and automatic verification.')
        for name in G47_WP2_DOMAINS:
            draft = G47_QK[name]
            if not {draft, (16, draft[1])} <= set(g47_wp2_qk_for_domain(name)):
                raise RuntimeError(f'Missing paper or q=16 configuration for {name}.')
    print(f'[4.7 protocol] {G47_PROTOCOL_VERSION}; independent cold workers; diagnostic_only={G47_DIAGNOSTIC_ONLY}')

def g47_new_run():
    """Start a timestamped run without mixing old and new protocols or models."""
    global G47_RUN_ID, G47_OUT
    G47_RUN_ID = _g47_datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    G47_OUT = G47_ROOT / G47_RUN_ID
    G47_OFFLINE_RECORDS.clear()
    G47_MODEL_CACHE.clear()
    G47_GEOFNO_CACHE.clear()
    return g47_output_dir()

def g47_storage_bytes(obj):
    """Count unique persistent array allocations, including nested plans."""
    seen = set()
    totals = {'GPU': 0, 'CPU': 0}

    def visit(value):
        if torch.is_tensor(value):
            key = (str(value.device), value.untyped_storage().data_ptr())
            if key not in seen:
                seen.add(key)
                totals['GPU' if value.is_cuda else 'CPU'] += value.untyped_storage().nbytes()
        elif isinstance(value, np.ndarray):
            root = value
            while isinstance(root.base, np.ndarray):
                root = root.base
            key = ('numpy', root.__array_interface__['data'][0])
            if key not in seen:
                seen.add(key)
                totals['CPU'] += root.nbytes
        elif isinstance(value, dict):
            for v in value.values():
                visit(v)
        elif isinstance(value, (tuple, list)):
            for v in value:
                visit(v)
        elif hasattr(value, 'indptr') and hasattr(value, 'indices'):
            visit((value.data, value.indices, value.indptr))
    visit(obj)
    return totals

def g47_write_manifest():
    """Required files and actual verification outcomes, never implied passes."""
    import os
    import subprocess
    import sys
    from threadpoolctl import threadpool_info
    directory = g47_output_dir()
    needed = ('wp1_reciprocity.csv', 'wp1_jump.csv', 'wp1_pointload.csv', 'wp1_kelvin_circle.csv', 'wp1_kelvin_table2.csv', 'Figure_kelvin.png', 'wp1_dirichlet.csv', 'wp1_geofno.csv', 'wp1_conditioning.csv', 'wp1_timings.csv', 'wp2.csv', 'wp2_b1_verification_circle.csv', 'wp2_b1_verification_triangle.csv', 'wp2_b2_verification.csv')
    manifest = []
    for name in needed:
        path = directory / name
        status = 'present_not_a_claim_of_pass' if path.is_file() else 'pending'
        if path.is_file() and 'verification' in name:
            table = pd.read_csv(path)
            flags = [col for col in table if 'target_below' in col or col == 'order_at_least_2' or col.endswith('_check_passed')]
            if flags and any((not table[col].dropna().astype(bool).all() for col in flags)):
                status = 'verification_failed_report_and_resolve_before_headline_claim'
        manifest.append({'file': name, 'status': status})
    g47_save_csv('deliverables_status.csv', manifest)
    protocol = {'run_id': G47_RUN_ID, 'protocol_version': G47_PROTOCOL_VERSION, 'diagnostic_only': G47_DIAGNOSTIC_ONLY, 'torch': torch.__version__, 'numpy': np.__version__, 'device': str(DEVICE), 'gpu': torch.cuda.get_device_name(DEVICE) if DEVICE.type == 'cuda' else None, 'cpu': _g47_platform.processor(), 'dtype': 'float64/complex128_all_methods', 'queries': G47_N_TEST, 'tuning_queries': G47_N_TUNE, 'warmups': G47_WARMUPS, 'repeats': G47_REPEATS, 'offline_repeats': G47_OFFLINE_REPEATS, 'cpu_threads': G47_CPU_THREADS, 'threadpools': threadpool_info(), 'thread_env': {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}, 'thread_note': 'cold workers set env before imports; live kernel additionally uses threadpoolctl', 'LGNN_qK': G47_QK, 'LGNN_extra_qK': G47_EXTRA_QK, 'WP2_qK': globals().get('G47_WP2_LGNN_QK'), 'WP2_qK_by_domain': {name: g47_wp2_qk_for_domain(name) for name in G47_WP2_DOMAINS}, 'boundary_points_fit': globals().get('BOUNDARY_POINTS'), 'projection_nb': globals().get('BOX_MFS_NB'), 'AMG': {'solver': 'ruge_stuben_solver', 'tol': 1e-10, 'maxiter': 200, 'accel': 'cg'}, 'offline': 'post-import cold process; includes geometry, matrices, decomposition, kernels, basis', 'online': 'host f to host u; no source-dependent precomputation offline', 'B1_verification': 'fresh boundary max|u| threshold 1e-8 is ABSOLUTE', 'notes': 'Full entry point includes Geo-FNO. Partial runs and manual figure edits remain pending.'}
    (directory / 'protocol.json').write_text(_g47_json.dumps(protocol, indent=2), encoding='utf-8')
    for command, name in (([sys.executable, '-m', 'pip', 'freeze'], 'pip_freeze.txt'), (['nvidia-smi'], 'nvidia_smi.txt')):
        try:
            run = subprocess.run(command, capture_output=True, text=True, timeout=30)
            (directory / name).write_text(run.stdout or run.stderr, encoding='utf-8')
        except (OSError, subprocess.TimeoutExpired) as exc:
            (directory / name).write_text(str(exc), encoding='utf-8')
    config_path = directory / ('protocol_config.yaml' if (directory / 'config.yaml').exists() else 'config.yaml')
    config_path.write_text('protocol_json: protocol.json\n' + 'test_seed: 20260924\ntuning_seed: 20260925\npoint_seed: 20260926\n' + f'queries: {G47_N_TEST}\nwarmups: {G47_WARMUPS}\nrepeats: {G47_REPEATS}\n' + 'precision: float64\noffline_repeats: 3\n', encoding='utf-8')
    try:
        git = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=10)
        git_hash = git.stdout.strip() if git.returncode == 0 else 'unavailable_not_a_git_checkout'
    except (OSError, subprocess.TimeoutExpired):
        git_hash = 'unavailable'
    import hashlib
    bundle = g47_bundle()
    protocol['implementation_sha256'] = {key: hashlib.sha256(bundle[key].encode()).hexdigest() for key in ('wp1', 'wp2', 'section45', 'official', 'audit')}
    (directory / 'protocol.json').write_text(_g47_json.dumps(protocol, indent=2), encoding='utf-8')
    environment = {'git_hash': git_hash, 'python': sys.version, 'cpu': _g47_platform.processor(), 'gpu': protocol['gpu'], 'cuda_runtime': torch.version.cuda, 'cpu_threads': G47_CPU_THREADS, 'protocol_version': G47_PROTOCOL_VERSION}
    (directory / 'environment.json').write_text(_g47_json.dumps(environment, indent=2), encoding='utf-8')
    if G47_OFFLINE_RECORDS:
        g47_save_csv('offline_worker_records.csv', G47_OFFLINE_RECORDS)
    task_file = directory / 'checkpoint_figure_edits_status.csv'
    if not task_file.exists():
        g47_save_csv(task_file.name, [{'task': task, 'status': 'pending_original_figure_or_manuscript_check'} for task in ('E1_single_panel_pointload', 'E2_existing_figure_vocabulary', 'E3_saved_square_plateau_and_offline_values', 'four_checkpoint_answers')])
    audit_namespace = {}
    exec(compile(g47_bundle()['audit'], 'embedded_protocol_audit', 'exec'), audit_namespace)
    audit = audit_namespace['audit_gate_results'](directory)
    audit.to_csv(directory / 'protocol_checks.csv', index=False)
    print('[4.7 audit]', audit.status.value_counts().to_dict(), '(numerical and delivery gates included)')

def g47_output_dir():
    G47_OUT.mkdir(parents=True, exist_ok=True)
    existing = G47_OUT / 'protocol.json'
    if existing.is_file():
        version = _g47_json.loads(existing.read_text(encoding='utf-8')).get('protocol_version')
        if version != G47_PROTOCOL_VERSION:
            raise RuntimeError('This output folder contains an older protocol. Call g47_new_run() first.')
    return G47_OUT

def g47_save_csv(name, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(g47_output_dir() / name, index=False)
    print(f'[4.7] {name}: {len(frame)} rows')
    return frame

def g47_load_parameters(domain, count, seed, suffix=''):
    """Immutable JSON seed record shared by every WP1/WP2 method."""
    path = g47_output_dir() / f'loads_{domain.name}{suffix}.json'
    if path.exists():
        payload = _g47_json.loads(path.read_text(encoding='utf-8'))
        if int(payload['seed']) != int(seed) or int(payload['count']) != int(count):
            raise ValueError(f'Existing load file has different protocol: {path}')
        return {k: np.asarray(v, dtype=np.float64) for k, v in payload['parameters'].items()}
    parameters = _sample_mms_parameters(domain, int(count), SECTION45_GAUSSIAN_MAX, int(seed))
    payload = {'domain': domain.name, 'seed': int(seed), 'count': int(count), 'n_terms': int(SECTION45_GAUSSIAN_MAX), 'parameters': {k: np.asarray(v).tolist() for k, v in parameters.items()}}
    path.write_text(_g47_json.dumps(payload, indent=2), encoding='utf-8')
    return parameters

def g47_fields(domain, M, tuning=False):
    params = g47_load_parameters(domain, G47_N_TUNE if tuning else G47_N_TEST, 20260925 if tuning else 20260924, suffix='_tune' if tuning else '')
    return _evaluate_mms_family(domain, int(M), params, output_dtype=np.float64)

def g47_model(domain_name, q=None, K=None):
    q0, K0 = G47_QK[domain_name]
    q, K = (int(q if q is not None else q0), int(K if K is not None else K0))
    key = (domain_name, q, K)
    if key not in G47_MODEL_CACHE:
        g47_sync()
        fit_start = time.perf_counter()
        ext = globals().get('trained_models_step2', {})
        trained = ext.get(key) if isinstance(ext, dict) else None
        if trained is None:
            trained = _section45_train_manual_model(domain_name, {'q': q, 'K': K})
            g47_sync()
            trained['g47_fit_wall_s'] = time.perf_counter() - fit_start
            trained['g47_fit_wall_note'] = 'fresh_fit_including_source_and_boundary_sampling'
        else:
            trained['g47_fit_wall_s'] = float(trained.get('train_time', np.nan))
            trained['g47_fit_wall_note'] = 'cached_model_fit_build_plus_solve_only'
        G47_MODEL_CACHE[key] = trained
    return G47_MODEL_CACHE[key]

def g47_sync():
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()

def g47_error(pred, reference, mask):
    p = np.asarray(npack(pred), dtype=np.float64)[..., mask]
    r = np.asarray(npack(reference), dtype=np.float64)[..., mask]
    return np.linalg.norm(p - r, axis=-1) / np.maximum(np.linalg.norm(r, axis=-1), 1e-300)

def g47_summary(values):
    x = np.asarray(values, dtype=np.float64)
    return {'median': float(np.median(x)), 'p95': float(np.percentile(x, 95)), 'maximum': float(np.max(x)), 'mean': float(np.mean(x))}

def g47_boundary_distance(domain, points):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if domain.name == 'circle':
        return domain.radius - np.linalg.norm(points - domain.center, axis=1)
    if domain.name == 'square':
        return np.min(np.stack((points[:, 0], points[:, 1], 500.0 - points[:, 0], 500.0 - points[:, 1])), axis=0)
    vertices = np.asarray(domain.vertices)
    distances = []
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        edge = b - a
        t = np.clip((points - a) @ edge / (edge @ edge), 0.0, 1.0)
        distances.append(np.linalg.norm(points - (a + t[:, None] * edge), axis=1))
    return np.min(distances, axis=0)

def g47_random_sources(domain, count, seed, margin=0.0):
    rng = np.random.default_rng(seed)
    accepted = []
    while sum((len(v) for v in accepted)) < count:
        batch = rng.uniform(domain.bbox_min, domain.bbox_max, (max(512, count), 2))
        batch = batch[domain.inside(batch)]
        batch = batch[g47_boundary_distance(domain, batch) > margin]
        if len(batch):
            accepted.append(batch)
    return np.concatenate(accepted)[:count]

def g47_reference_green(domain, points, source):
    x, y = (points[:, 0], points[:, 1])
    if domain.name == 'circle':
        return np.asarray(analytical_disk_green(domain, x, y, source), dtype=np.float64)
    ref = g47_rectangle_green(domain, x, y, source, terms=1024)
    if domain.name == 'triangle':
        mirror = np.array([500.0 - source[1], 500.0 - source[0]])
        ref = ref - g47_rectangle_green(domain, x, y, mirror, terms=1024)
    return np.asarray(ref, dtype=np.float64)

def g47_rectangle_green(domain, X, Y, source, terms=1024, mode_chunk=128):
    """Stable single-index separated Green series; not a 1024x1024 tensor."""
    x = np.asarray(X, dtype=np.float64).reshape(-1) - domain.bbox_min[0]
    y = np.asarray(Y, dtype=np.float64).reshape(-1) - domain.bbox_min[1]
    sx = float(source[0] - domain.bbox_min[0])
    sy = float(source[1] - domain.bbox_min[1])
    use_x = np.abs(y - sy) >= np.abs(x - sx)
    out = np.empty_like(x)

    def evaluate(eigen, transverse, source_eigen, source_transverse, Le, Lt):
        result = np.zeros(len(eigen), dtype=np.float64)
        for p0 in range(0, len(eigen), 32768):
            p1 = min(p0 + 32768, len(eigen))
            xx = eigen[p0:p1]
            yy = transverse[p0:p1]
            low = np.minimum(yy, source_transverse)
            high = np.maximum(yy, source_transverse)
            block = np.zeros(len(xx), dtype=np.float64)
            for m0 in range(1, terms + 1, mode_chunk):
                m = np.arange(m0, min(m0 + mode_chunk, terms + 1), dtype=np.float64)[:, None]
                wave = m * math.pi / Le
                left = -np.expm1(-2 * wave * low[None])
                right = -np.expm1(-2 * wave * (Lt - high[None]))
                denom = -np.expm1(-2 * wave * Lt)
                ratio = 0.5 * np.exp(-wave * (high - low)[None]) * left * right / denom
                block += 2 / Le * np.sum(np.sin(wave * source_eigen) * np.sin(wave * xx[None]) * ratio / wave, axis=0)
            result[p0:p1] = block
        return result
    if np.any(use_x):
        out[use_x] = evaluate(x[use_x], y[use_x], sx, sy, domain.L[0], domain.L[1])
    if np.any(~use_x):
        out[~use_x] = evaluate(y[~use_x], x[~use_x], sy, sx, domain.L[1], domain.L[0])
    return out.reshape(np.asarray(X).shape)

def g47_kelvin(domain, sources):
    delta = sources - domain.center
    radii2 = np.sum(delta * delta, axis=1)
    kelvin = domain.center + (domain.radius ** 2 / radii2)[:, None] * delta
    inside = np.all((kelvin >= domain.bbox_min) & (kelvin <= domain.bbox_max), axis=1)
    inner_distance = np.min(np.column_stack((kelvin[:, 0], kelvin[:, 1], 500.0 - kelvin[:, 0], 500.0 - kelvin[:, 1])), axis=1)
    return (kelvin, inside, -inner_distance)

def g47_figure_style():
    return {'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.5, 'pdf.fonttype': 42, 'ps.fonttype': 42}

def g47_plot_kelvin_diagnostic(kelvin, q=None, K=None, output_dir=None):
    """Plot source-position errors and Kelvin-box distance, not solution fields."""
    if plt is None:
        raise RuntimeError('Matplotlib is required for the Kelvin diagnostic')
    from scipy.stats import spearmanr
    q0, K0 = G47_QK['circle']
    q = q0 if q is None else int(q)
    K = K0 if K is None else int(K)
    selected = kelvin[(kelvin.q == q) & (kelvin.K == K)]
    if selected.empty:
        raise ValueError(f'No saved circle point-load errors for q={q}, K={K}')
    domain = DOMAINS['circle']
    sources = selected[['xi_x', 'xi_y']].to_numpy(dtype=np.float64)
    source_r = np.linalg.norm(sources - domain.center, axis=1)
    if np.any(source_r >= domain.radius + 1e-10):
        raise ValueError('Saved circle source positions include points outside the disk')
    distance = selected.d_K.to_numpy(dtype=np.float64)
    errors = selected.err_masked.to_numpy(dtype=np.float64)
    kelvin_points = selected[['kelvin_x', 'kelvin_y']].to_numpy(dtype=np.float64)
    box_margin = np.column_stack((kelvin_points - domain.bbox_min, domain.bbox_max - kelvin_points)).min(axis=1)
    if not np.allclose(distance, -box_margin, rtol=1e-11, atol=1e-10):
        raise ValueError('Saved signed Kelvin distances do not match Kelvin coordinates')
    if np.any(selected.kelvin_in_box.to_numpy(dtype=bool) != (box_margin >= 0)):
        raise ValueError('Saved Kelvin-in-box flags do not match Kelvin coordinates')
    rho = float(spearmanr(distance, errors).statistic)
    directions = (sources - domain.center) / source_r[:, None]
    threshold_radius = domain.radius * np.max(np.abs(directions), axis=1)
    if np.any(selected.kelvin_in_box.to_numpy(dtype=bool) != (source_r >= threshold_radius)):
        raise ValueError('Kelvin-in-box flags disagree with the source-position threshold')
    destination = g47_output_dir() if output_dir is None else Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(g47_figure_style()):
        fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.05), layout='constrained')
        colors = {False: '#0072B2', True: '#D55E00'}
        for flag in (False, True):
            sample = selected[selected.kelvin_in_box == flag]
            axes[0].scatter(sample.d_K, sample.err_masked, s=5, alpha=0.62, linewidths=0, color=colors[flag], rasterized=True, label='Kelvin outside box' if not flag else 'Kelvin inside box')
        axes[0].axvline(0, color='0.25', ls='--', lw=0.8)
        axes[0].set_yscale('log')
        axes[0].set_xlabel('Signed Kelvin-box distance $d_K$')
        axes[0].set_ylabel('Masked relative $L_2$ error')
        axes[0].set_title(f'(a) Circle, $q={q}$, $K={K}$', loc='left')
        axes[0].legend(loc='upper right', frameon=False)
        axes[0].text(0.98, 0.76, f'Spearman $\\rho={rho:.3f}$', ha='right', va='top', transform=axes[0].transAxes)
        zoom = axes[0].inset_axes([0.5, 0.13, 0.46, 0.37])
        for flag in (False, True):
            sample = selected[selected.kelvin_in_box == flag]
            zoom.scatter(sample.d_K, sample.err_masked, s=2.5, alpha=0.55, linewidths=0, color=colors[flag], rasterized=True)
        zoom.axvline(0, color='0.25', ls='--', lw=0.6)
        zoom.set_xlim(-80, 600)
        zoom.set_ylim(max(0.008, np.min(errors) * 0.8), 100)
        zoom.set_yscale('log')
        zoom.set_title('Near $d_K=0$', fontsize=6.5)
        zoom.tick_params(labelsize=6, length=2)
        for spine in zoom.spines.values():
            spine.set_color('0.5')
        scatter = axes[1].scatter(selected.xi_x, selected.xi_y, c=np.log10(np.maximum(errors, 1e-16)), s=5.5, cmap='viridis', linewidths=0, rasterized=True)
        theta = np.linspace(0, 2 * math.pi, 500)
        directions_curve = np.column_stack((np.cos(theta), np.sin(theta)))
        kelvin_threshold = domain.radius * np.max(np.abs(directions_curve), axis=1)
        axes[1].plot(domain.center[0] + kelvin_threshold * np.cos(theta), domain.center[1] + kelvin_threshold * np.sin(theta), 'k-', lw=1.0, label='Kelvin-in-box boundary')
        axes[1].plot(domain.center[0] + domain.radius * np.cos(theta), domain.center[1] + domain.radius * np.sin(theta), color='0.4', ls='--', lw=0.8, label='Physical circle')
        axes[1].set_aspect('equal')
        axes[1].set_xlim(domain.bbox_min[0], domain.bbox_max[0])
        axes[1].set_ylim(domain.bbox_min[1], domain.bbox_max[1])
        axes[1].set_xlabel('Source position $\\xi_x$')
        axes[1].set_ylabel('Source position $\\xi_y$')
        axes[1].set_title('(b) Source positions', loc='left')
        axes[1].legend(loc='upper left', frameon=False, fontsize=6)
        fig.colorbar(scatter, ax=axes[1], shrink=0.86, pad=0.02, label='$\\log_{10}$(masked relative $L_2$ error)')
        fig.savefig(destination / 'Figure_kelvin.png', dpi=300)
        fig.savefig(destination / 'Figure_kelvin.pdf')
        plt.close(fig)
    return {'q': q, 'K': K, 'n_sources': len(selected), 'spearman_rho': rho, 'source_radius_max': float(source_r.max()), 'figure_png': str(destination / 'Figure_kelvin.png')}

def g47_wp1_reciprocity(domains=('circle', 'triangle', 'square'), n_pairs=2000):
    rows = []
    for name in domains:
        domain = DOMAINS[name]
        for q, K in (G47_QK[name],) + G47_EXTRA_QK.get(name, ()):
            model = g47_model(name, q, K)['model']
            rng = np.random.default_rng(20260926)
            x, y = ([], [])
            while len(x) < n_pairs:
                candidates = g47_random_sources(domain, 2 * n_pairs, int(rng.integers(2 ** 31)))
                a, b = (candidates[::2], candidates[1::2])
                use = np.linalg.norm(a - b, axis=1) > 11.72
                x.extend(a[use].tolist())
                y.extend(b[use].tolist())
            errors = []
            np.savez(g47_output_dir() / f'wp1_pairs_{name}_q{q}.npz', x=np.asarray(x[:n_pairs]), xi=np.asarray(y[:n_pairs]), seed=20260926)
            for a, b in zip(x[:n_pairs], y[:n_pairs]):
                gab = float(model.green_eval(np.asarray(a)[None], b)[0].item())
                gba = float(model.green_eval(np.asarray(b)[None], a)[0].item())
                errors.append(abs(gab - gba) / max(abs(gab), 1e-14))
            rows.append({'domain': name, 'q': q, 'K': K, 'pairs': n_pairs, 'denominator_floor': 1e-14, **g47_summary(errors)})
    return g47_save_csv('wp1_reciprocity.csv', rows)

def g47_wp1_jump(domains=('circle', 'triangle', 'square'), n_faces=200, n_receivers=2000):
    rows = []
    for name in domains:
        domain = DOMAINS[name]
        for q, K in (G47_QK[name],) + G47_EXTRA_QK.get(name, ()):
            if q < 2:
                continue
            model = g47_model(name, q, K)['model']
            rng = np.random.default_rng(20260926)
            receivers = g47_random_sources(domain, n_receivers, 20260927)
            jumps = []
            faces = []
            attempts = 0
            while len(jumps) < n_faces and attempts < 100 * n_faces:
                attempts += 1
                axis = int(rng.integers(2))
                face = int(rng.integers(1, q))
                xi = rng.uniform(0.0, 500.0, 2)
                xi[axis] = 500.0 * face / q
                normal = np.eye(2)[axis]
                left, right = (xi - 1e-06 * normal, xi + 1e-06 * normal)
                if not bool(domain.inside(left)) or not bool(domain.inside(right)):
                    continue
                keep = np.linalg.norm(receivers - xi, axis=1) > 11.72
                pts = receivers[keep]
                gl = npack(model.green_eval(pts, left))
                gr = npack(model.green_eval(pts, right))
                jumps.append(np.abs(gr - gl) / np.maximum(np.abs(gl), 1e-14))
                faces.append(np.r_[xi, normal])
            if len(jumps) < n_faces:
                raise RuntimeError(f'Only {len(jumps)} valid internal faces for {name}, q={q}')
            values = np.concatenate(jumps)
            np.savez(g47_output_dir() / f'wp1_faces_{name}_q{q}.npz', faces=np.asarray(faces), receivers=receivers, epsilon=1e-06, seed=20260926)
            rows.append({'domain': name, 'q': q, 'K': K, 'faces': n_faces, 'receivers_per_face': n_receivers, 'evaluated_pairs': len(values), 'epsilon_physical': 1e-06, **g47_summary(values)})
    return g47_save_csv('wp1_jump.csv', rows)

def g47_wp1_pointload(domains=('circle', 'triangle', 'square'), n_sources=1000):
    rows, kelvin_rows = ([], [])
    for name in domains:
        domain = DOMAINS[name]
        _, _, grid, inside, h = cell_centered_grid(domain, G47_M_POINT)
        points = grid[inside.ravel()]
        sources = g47_random_sources(domain, n_sources, 20260926)
        distance = g47_boundary_distance(domain, sources)
        references = [g47_reference_green(domain, points, source) for source in sources]
        for q, K in (G47_QK[name],) + G47_EXTRA_QK.get(name, ()):
            model = g47_model(name, q, K)['model']
            for i, source in enumerate(sources):
                ref = references[i]
                pred = npack(model.green_eval(points, source))
                mask = np.linalg.norm(points - source, axis=1) > 11.72
                free = -(1.0 / (2 * math.pi)) * np.log(np.maximum(np.linalg.norm(points - source, axis=1), 1e-14))
                corrector = ref - free
                err = float(np.linalg.norm((pred - ref)[mask]) / max(np.linalg.norm(ref[mask]), 1e-300))
                cerr = float(np.linalg.norm(pred - ref) / max(np.linalg.norm(corrector), 1e-300))
                rows.append({'domain': name, 'q': q, 'K': K, 'source_index': i, 'xi_x': source[0], 'xi_y': source[1], 'near_flag': bool(distance[i] < 15), 'distance_to_boundary': distance[i], 'err_masked': err, 'err_corrector': cerr, 'mask_radius': 11.72, 'reference': 'disk_closed_form' if name == 'circle' else 'separated_1024_modes'})
                if name == 'circle':
                    kp, kin, d = g47_kelvin(domain, source[None])
                    kelvin_rows.append({'q': q, 'K': K, 'xi_x': source[0], 'xi_y': source[1], 'near_flag': bool(distance[i] < 15), 'kelvin_x': kp[0, 0], 'kelvin_y': kp[0, 1], 'kelvin_in_box': bool(kin[0]), 'd_K': d[0], 'err_masked': err, 'err_corrector': cerr})
                if (i + 1) % 100 == 0:
                    print(f'[4.7.1 point] {name}, q={q}, K={K}: {i + 1}/{len(sources)} sources')
    detail = g47_save_csv('wp1_pointload.csv', rows)
    point_summary = []
    for name in domains:
        for (q, K), group in detail[detail.domain == name].groupby(['q', 'K']):
            for near, sub in group.groupby('near_flag'):
                print(f'[4.7.1 point] {name} q={q}, K={K}, near={near}: {g47_summary(sub.err_masked)}')
                point_summary.append({'domain': name, 'q': q, 'K': K, 'near_flag': bool(near), 'n_sources': len(sub), **{f'masked_{k}': v for k, v in g47_summary(sub.err_masked).items()}, **{f'corrector_{k}': v for k, v in g47_summary(sub.err_corrector).items()}})
    g47_save_csv('wp1_pointload_summary.csv', point_summary)
    if kelvin_rows:
        kelvin = g47_save_csv('wp1_kelvin_circle.csv', kelvin_rows)
        from scipy.stats import spearmanr
        kelvin_summary = []
        for (q, K), group in kelvin.groupby(['q', 'K']):
            inside = group[group.kelvin_in_box]
            outside = group[~group.kelvin_in_box]
            kelvin_summary.append({'q': q, 'K': K, 'kelvin_in_box_fraction': len(inside) / len(group), 'median_error_in_box': float(np.median(inside.err_masked)) if len(inside) else np.nan, 'median_error_out_box': float(np.median(outside.err_masked)) if len(outside) else np.nan, 'spearman_error_vs_d_K': float(spearmanr(group.d_K, group.err_masked).statistic)})
        g47_save_csv('wp1_kelvin_summary.csv', kelvin_summary)
        if plt is not None:
            g47_plot_kelvin_diagnostic(kelvin)
        g47_wp1_kelvin_table2()
    return detail

def g47_wp1_kelvin_table2():
    """Use the saved Section 4.3.3 positions and refitted errors."""
    candidates = [Path(DATA_DIR) / 'section433_circle_test_errors.csv', Path('D:\\博士\\research\\Green_function\\code\\section4_lgnn_outputs\\data\\section433_circle_test_errors.csv')]
    available = next((p for p in candidates if p.exists()), None)
    if available is None:
        print('[4.7.1] Table-2 circle source CSV unavailable; Kelvin audit deferred.')
        return pd.DataFrame()
    previous = pd.read_csv(available)
    previous = previous[(previous.q == 1) & (previous.K == 2)].copy()
    if len(previous) != 100:
        raise ValueError(f'Expected 100 original Table-2 positions, found {len(previous)}')
    sources = previous[['source_x', 'source_y']].to_numpy(dtype=np.float64)
    kp, kin, d = g47_kelvin(DOMAINS['circle'], sources)
    rows = []
    for i, source in enumerate(sources):
        rows.append({'index': int(previous.iloc[i]['test_source_index']), 'xi_x': source[0], 'xi_y': source[1], 'kelvin_x': kp[i, 0], 'kelvin_y': kp[i, 1], 'kelvin_in_box': bool(kin[i]), 'd_K': d[i], 'single_source_refit_error': float(previous.iloc[i]['single_source_refit_error'])})
    frame = g47_save_csv('wp1_kelvin_table2.csv', rows)
    for flag in (True, False):
        errors = frame[frame.kelvin_in_box == flag].single_source_refit_error
        print(f'[4.7.1 Kelvin Table 2] in_box={flag}, count={len(errors)}, median_refit_error={(np.median(errors) if len(errors) else np.nan):.3e}')
    return frame

def g47_wp1_conditioning(domains=('circle', 'square', 'triangle'), q_list=(1, 2, 4), K_list=range(1, 11)):
    rows = []
    for name in domains:
        domain = DOMAINS[name]
        collocation = build_collocation(domain, n_boundary=BOUNDARY_POINTS, n_sources=1, seed=SEED)
        for q in q_list:
            for K in K_list:
                A, rhs, _ = build_A_b(domain, collocation, int(q), int(K))
                singular = torch.linalg.svdvals(torch.linalg.qr(A, mode='reduced').R)
                kept = singular > 1e-10 * singular[0]
                solved = solve_box_mfs_svd_arnoldi(A, rhs, domain, collocation['xb'])
                rows.append({'domain': name, 'q': q, 'K': K, 'N_columns': A.shape[1], 'raw_condition': float((singular[0] / singular[-1]).item()), 'raw_retained_rank': int(kept.sum().item()), 'raw_effective_condition': float((singular[0] / singular[kept][-1]).item()), 'transformed_condition': solved['eff_cond'], 'mfs_retained_rank': solved['rank'], 'rank_tolerance': 1e-10, 'solver_rank_tolerance': BOX_MFS_RCOND})
    frame = g47_save_csv('wp1_conditioning.csv', rows)
    if plt is not None:
        g47_plot_wp1_conditioning(frame)
    return frame

def g47_plot_wp1_conditioning(frame, output_dir=None):
    """Paper-sized raw/rebased conditioning and retained-rank comparisons."""
    if plt is None:
        raise RuntimeError('Matplotlib is required for the conditioning plots')
    from matplotlib.lines import Line2D
    destination = g47_output_dir() if output_dir is None else Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    outputs = {}
    palette = ('#0072B2', '#D55E00', '#009E73', '#CC79A7')
    for domain_name, domain_rows in frame.groupby('domain', sort=False):
        with plt.rc_context(g47_figure_style()):
            fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.75), layout='constrained')
            q_handles = []
            for color, (q, group) in zip(palette, domain_rows.groupby('q', sort=True)):
                group = group.sort_values('K')
                k = group['K'].to_numpy(dtype=float)
                q_handles.append(Line2D([], [], color=color, lw=1.3, label=f'$q={int(q)}$'))
                axes[0].semilogy(k, group['raw_condition'], '-o', color=color, lw=1, ms=2.5)
                axes[0].semilogy(k, group['transformed_condition'], '--', color=color, lw=1)
                axes[1].plot(k, group['raw_retained_rank'], '-o', color=color, lw=1, ms=2.5)
                axes[1].plot(k, group['mfs_retained_rank'], '--', color=color, lw=1)
            axes[0].set_title(f'(a) {domain_name.capitalize()}: conditioning', loc='left')
            axes[0].set_ylabel('Spectral condition number $\\kappa_2$')
            axes[0].set_yticks([1, 100000.0, 10000000000.0, 1000000000000000.0, 1e+20])
            axes[0].legend(handles=q_handles, loc='upper left', frameon=False, fontsize=6.5, ncol=1)
            axes[1].set_title('(b) Retained dimensions', loc='left')
            axes[1].set_ylabel('Numerical rank')
            for ax in axes:
                ax.set_xlabel('Image layers $K$')
                ax.set_xticks(sorted(domain_rows['K'].unique()))
                ax.grid(alpha=0.2, lw=0.5)
            style_handles = [Line2D([], [], color='0.2', ls='-', marker='o', markersize=2.5, lw=1, label='Raw ($10^{-10}$)'), Line2D([], [], color='0.2', ls='--', lw=1, label='MFS-SVD ($10^{-12}$)')]
            axes[1].legend(handles=style_handles, loc='lower right', frameon=False, fontsize=6.5)
            stem = f'wp1_conditioning_{domain_name}'
            fig.savefig(destination / f'{stem}.png', dpi=300)
            fig.savefig(destination / f'{stem}.pdf')
            plt.close(fig)
            outputs[domain_name] = str(destination / f'{stem}.png')
    return outputs

def g47_wp1_dirichlet(M=128, boundary_points=128):
    """Test the Green boundary integral, not an exact harmonic add-back."""
    g47_load_wp2_definitions()
    domain = DOMAINS['circle']
    q, K = G47_QK['circle']
    trained = g47_model('circle', q, K)
    model = trained['model']
    fields = g47_fields(domain, M)
    _, _, grid, mask, h = cell_centered_grid(domain, M)
    target = grid[mask.ravel()]
    boundary, normals, _ = domain.sample_boundary(boundary_points)
    eps = h / 4.0
    derivative = np.zeros(len(target), dtype=np.float64)
    hb = boundary[:, 0] ** 2 - boundary[:, 1] ** 2 + 0.3 * boundary[:, 0] * boundary[:, 1] + 5.0
    ds = 2 * math.pi * domain.radius / boundary_points
    for source, normal, g in zip(boundary, normals, hb):
        values = []
        for multiplier in (1, 2, 3):
            shifted = source - multiplier * eps * normal
            values.append(npack(model.green_eval(target, shifted, batch_size=4096)))
        derivative += (5 * values[0] - 8 * values[1] + 3 * values[2]) * (g * ds / (2 * eps))
    plan, _ = g47_lgnn_plan(domain, M, trained)
    f = fields['f'].to(device=DEVICE, dtype=torch.float64)
    pred = g47_lgnn_predict(f, plan, domain, model).cpu().numpy()
    harmonic = grid[:, 0] ** 2 - grid[:, 1] ** 2 + 0.3 * grid[:, 0] * grid[:, 1] + 5.0
    pred[:, mask] += (-derivative)[None]
    exact = fields['u'].numpy() + harmonic.reshape(M, M)[None]
    errors = g47_error(pred, exact, mask)
    rows = [{'domain': 'circle', 'M': M, 'q': q, 'K': K, 'n_loads': len(errors), 'error_mean': float(np.mean(errors)), 'error_median': float(np.median(errors)), 'error_max': float(np.max(errors)), 'boundary_points': boundary_points, 'boundary_step': eps, 'boundary_quadrature': 'periodic_trapezoid', 'normal_derivative': 'quadratic inward extrapolation of learned G', 'boundary_term': '- integral g d_n G ds'}]
    (g47_output_dir() / 'wp1_dirichlet_note.txt').write_text('Circle: g=x^2-y^2+0.3xy+5. The Green boundary term is evaluated by periodic trapezoid on equally spaced boundary points. The outward source-normal derivative is estimated from G(x,y-t*n_out) at t=eps,2eps,3eps using [5G(eps)-8G(2eps)+3G(3eps)]/(2eps). No boundary sources were trained. This approximation is piecewise within the nearest source cell and is not claimed exact; the reported error includes derivative/quadrature error.\n', encoding='utf-8')
    return g47_save_csv('wp1_dirichlet.csv', rows)

def g47_batch_timing(call, source_cpu, name, device='GPU', warmups=G47_WARMUPS, repeats=G47_REPEATS, allow_float32=False):
    """Host-to-host batch latency, including transfers, with explicit sync."""
    g47_fix_threads()
    if source_cpu.dtype != torch.float64 and (not (allow_float32 and source_cpu.dtype == torch.float32)):
        raise TypeError('WP1/WP2 timed source must be float64 unless official Geo-FNO float32 is declared')
    if device == 'GPU' and DEVICE.type == 'cuda':
        g47_sync()
        torch.cuda.reset_peak_memory_stats(DEVICE)
        resident_bytes = torch.cuda.memory_allocated(DEVICE)
    else:
        resident_bytes = 0
    for _ in range(warmups):
        warm_result = call(source_cpu)
        del warm_result
    g47_sync()
    times = []
    for _ in range(repeats):
        g47_sync()
        t0 = time.perf_counter()
        result = call(source_cpu)
        g47_sync()
        if torch.is_tensor(result):
            _ = result.cpu()
        times.append((time.perf_counter() - t0) / len(source_cpu))
        del result
    np.save(g47_output_dir() / f'{name}_timings.npy', np.asarray(times))
    peak_extra = max(0, torch.cuda.max_memory_allocated(DEVICE) - resident_bytes) if device == 'GPU' and DEVICE.type == 'cuda' else np.nan
    if device == 'CPU':
        import threading
        import psutil
        process = psutil.Process()
        baseline = process.memory_info().rss
        seen = [baseline]
        stop = threading.Event()

        def monitor():
            while not stop.is_set():
                seen.append(process.memory_info().rss)
                stop.wait(0.001)
        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
        try:
            _ = call(source_cpu)
        finally:
            stop.set()
            thread.join()
        seen.append(process.memory_info().rss)
        peak_extra = max(0, max(seen) - baseline)
    return {'b_median_s': float(np.median(times)), 'b_q1_s': float(np.percentile(times, 25)), 'b_q3_s': float(np.percentile(times, 75)), 'warmups': warmups, 'repeats': repeats, 'device': device, 'timed_loads': len(source_cpu), 'CPU_threads': G47_CPU_THREADS, 'timing_scope': 'host_f_to_host_u_all_source_dependent_operations', 'gpu_peak_allocated_MiB': float(torch.cuda.max_memory_allocated(DEVICE) / 1024 ** 2) if device == 'GPU' and DEVICE.type == 'cuda' else np.nan, 'gpu_resident_allocated_MiB': resident_bytes / 1024 ** 2 if device == 'GPU' else np.nan, 'peak_query_extra_MiB': float(peak_extra / 1024 ** 2) if np.isfinite(peak_extra) else np.nan}

def g47_cold_offline(method, domain, M, q=None, K=None, Ns=None, eta=None, device=None, mode=None):
    """Portable independent post-import builds; no external worker required."""
    import subprocess
    import sys
    import os
    bootstrap = '\nimport json, sys, types, time\nimport torch\npayload=json.load(sys.stdin)\nns={"__name__":"g47_worker", "RUN_SECTION45":False}\nofficial=types.ModuleType("geofno_official")\nexec(compile(payload["bundle"]["official"], "official", "exec"),official.__dict__)\nsys.modules["geofno_official"]=official\nfor code in payload["bundle"]["base"]:\n    exec(compile(code,"base","exec"),ns)\nns["RUN_SECTION45"]=False\nexec(compile(payload["bundle"]["section45"],"section45","exec"),ns)\nfor key in ("wp1","wp2"):\n    exec(compile(payload["bundle"][key],key,"exec"),ns)\nns.update(payload["config"])\nns["G47_OUT"]=ns["Path"](ns["G47_OUT"])\nimport base64,zlib\nns["G47_EMBEDDED_BUNDLE"]=base64.b64encode(zlib.compress(json.dumps(payload["bundle"]).encode())).decode()\nif payload["args"].get("device")=="CPU": ns["DEVICE"]=torch.device("cpu")\nns["G47_MODEL_CACHE"]={}\nns["g47_fix_threads"]()\ntorch.backends.cuda.matmul.allow_tf32=False\ntorch.backends.cudnn.allow_tf32=False\nargs=payload["args"]; domain=ns["DOMAINS"][args["domain"]]\ndevice=ns["DEVICE"]\nns["g47_sync"]()\nif device.type=="cuda":\n    torch.cuda.reset_peak_memory_stats(device)\n    resident=torch.cuda.memory_allocated(device)\nelse: resident=0\nstart=time.perf_counter(); phases={}\nif args["method"]=="LGNN":\n    trained=ns["_section45_train_manual_model"](args["domain"],{"q":args["q"],"K":args["K"]})\n    ns["g47_sync"](); phases["fit_and_sampling_s"]=time.perf_counter()-start\n    plan,prep=ns["g47_lgnn_plan"](domain,args["M"],trained)\n    phases["kernel_and_masks_s"]=prep\nelif args["method"]=="B1":\n    factor=ns["g47_mfs_factor"](domain,args["Ns"],args["eta"])\n    plan=ns["g47_mfs_grid_plan"](domain,args["M"],args["Ns"],args["eta"],factor)\n    phases.update(plan["offline_phases"])\nelif args["method"]=="B2":\n    system=ns["g47_b2_build"](domain,args["M"])\n    phases={"assembly_s":system["assembly_time_s"],"LU_s":system["factor_time_s"]}\nelif args["method"]=="Geo-FNO":\n    namespace=ns["g47_geofno_namespace"](args["mode"])\n    debug={}\n    if ns.get("G47_DIAGNOSTIC_ONLY") and ns.get("G47_GEOFNO_DIAGNOSTIC_JSON"):\n        debug=json.loads(ns["G47_GEOFNO_DIAGNOSTIC_JSON"])\n        namespace.update({"GEOFNO_EPOCHS":debug["epochs"],"GEOFNO_MODES":debug["modes"],\n                          "GEOFNO_WIDTH":debug["width"],"GEOFNO_BATCH_SIZE":debug["batch"]})\n    ns["g47_sync"](); start=time.perf_counter()\n    dataset=ns["g47_geofno_fd_dataset"](domain,args["M"],namespace,\n                    n_train=debug.get("n_train",1000),n_val=debug.get("n_val",200))\n    entry=namespace["train_official_geofno"](dataset,seed=20260924)\n    phases={"generation_time_s":dataset["generation_time_s"],\n            "training_time_s":entry["optimization_time_s"],"epochs":entry["epochs_completed"]}\nelse:\n    system=ns["build_cellface_fdm_amg"](domain,args["M"])\n    phases={"assembly_s":system["assembly_time_s"],"AMG_setup_s":system["setup_time_s"]}\nif args["method"] in ("LGNN","B1","Geo-FNO"):\n    prepare=time.perf_counter()\n    dummy=(torch.zeros_like(dataset["f_test"]) if args["method"]=="Geo-FNO" else\n           torch.zeros((ns["G47_N_TEST"],args["M"],args["M"]),dtype=torch.float64))\n    if args["method"]=="LGNN":\n        def probe(host): return ns["g47_lgnn_predict"](host,plan,domain,trained["model"]).cpu()\n    elif args["method"]=="B1":\n        def probe(host): return ns["g47_mfs_predict"](host,plan,domain).cpu()\n    else:\n        plan={"sample_batch":ns["G47_N_TEST"]}\n        entry["_g47_namespace"]=namespace\n        def probe(host):\n            entry["inference_micro_batch_size"]=plan["sample_batch"]\n            return ns["g47_geofno_apply"](entry,dataset,host).cpu()\n    ns["g47_largest_batch"](probe,dummy,plan)\n    probe(dummy[:1])\n    ns["g47_sync"]()\n    phases["query_FFT_plan_and_batch_calibration_s"]=time.perf_counter()-prepare\n    phases["selected_subbatch"]=plan["sample_batch"]\n    del dummy\nns["g47_sync"]()\nrecord={"method":args["method"],"domain":args["domain"],"M":args["M"],\n    "A_s":time.perf_counter()-start,"cold_process":True,**phases,\n    "device":"GPU" if device.type=="cuda" else "CPU",\n    "worker_pid":ns["os"].getpid(),"threads":torch.get_num_threads(),"dtype":"float64",\n    "peak_offline_extra_MiB":max(0,torch.cuda.max_memory_allocated(device)-resident)/1024**2\n        if device.type=="cuda" else None}\nif args["method"]=="Geo-FNO":\n    from pathlib import Path\n    path=Path(args["artifact"])\n    slim={k:v for k,v in dataset.items() if k not in\n        ("f_train","u_train","f_val","u_val","_coords_device","_coords_device_scope")}\n    meta={k:v for k,v in entry.items() if k not in ("model","iphi","_g47_namespace")}\n    torch.save({"dataset":slim,"entry":meta,"model":ns["_cpu_state_dict"](entry["model"]),\n                "iphi":ns["_cpu_state_dict"](entry["iphi"])},path)\n    record["artifact"]=str(path)\n    record["mode"]=args["mode"]\nprint("G47_COLD_JSON="+json.dumps(record),flush=True)\n'
    bundle = g47_bundle()
    config_names = ('BOUNDARY_POINTS', 'SECTION44_BASE_SOURCES', 'SECTION44_MIN_SOURCES_PER_CELL', 'SECTION44_VAL_SOURCES_PER_CELL', 'BOX_MFS_NB', 'BOX_MFS_RCOND', 'GPU_BLOCK_RCOND', 'S_STAR', 'G47_CPU_THREADS', 'G47_N_TEST', 'G47_DIAGNOSTIC_ONLY', 'G47_GEOFNO_DIAGNOSTIC_JSON')
    config = {key: globals()[key] for key in config_names if key in globals() and isinstance(globals()[key], (int, float, str, bool))}
    worker_device = 'CPU' if method in ('AMG', 'B2') else device
    args = {'method': method, 'domain': domain, 'M': int(M), 'q': q, 'K': K, 'Ns': Ns, 'eta': eta, 'device': worker_device, 'mode': mode}
    environment = dict(os.environ, OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8')
    times = []
    for repeat in range(G47_OFFLINE_REPEATS):
        args['artifact'] = str((g47_output_dir() / f'geofno_{domain}_{mode}_M{M}_cold{repeat}.pt').resolve())
        worker_output = (g47_output_dir() / 'cold_runs' / f'{method}_{domain}_M{M}_q{q}_K{K}_Ns{Ns}_eta{eta}_{mode}_{repeat}').resolve()
        config['G47_OUT'] = str(worker_output)
        result = subprocess.run([sys.executable, '-c', bootstrap], text=True, input=_g47_json.dumps({'bundle': bundle, 'config': config, 'args': args}), capture_output=True, env=environment)
        if result.returncode:
            raise RuntimeError(f'Cold offline worker failed; no fallback timing: {result.stderr[-3000:]}')
        raw = result.stdout
        payloads = [line[len('G47_COLD_JSON='):] for line in raw.splitlines() if line.startswith('G47_COLD_JSON=')]
        if len(payloads) != 1:
            raise RuntimeError(f'Cold worker returned no unique timing record: {raw[-1000:]}')
        record = _g47_json.loads(payloads[0])
        record.update({'run': repeat, 'q': q, 'K': K, 'N_s': Ns, 'eta': eta})
        record['protocol_version'] = G47_PROTOCOL_VERSION
        record['diagnostic_only'] = G47_DIAGNOSTIC_ONLY
        G47_OFFLINE_RECORDS.append(record)
        pd.DataFrame(G47_OFFLINE_RECORDS).to_csv(g47_output_dir() / 'offline_worker_records.csv', index=False)
        times.append(float(record['A_s']))
    return times

def g47_wp1_offline_repeats(method, domain_name, M, q=None, K=None):
    return (g47_cold_offline(method, domain_name, M, q=q, K=K), True)

def g47_wp1_timings(domains=('circle', 'triangle', 'square'), M=None, cpu_lgnn=True):
    g47_load_wp2_definitions()
    g47_fix_threads()
    rows = []
    offline_rows = []
    requested_M = M
    for name in domains:
        M = int(SECTION45_LOOSE_SELECTIONS[name]['M'] if requested_M is None else requested_M)
        domain = DOMAINS[name]
        fields = g47_fields(domain, M)
        source = fields['f'].to(dtype=torch.float64, device='cpu')
        for q, K in (G47_QK[name],) + G47_EXTRA_QK.get(name, ()):
            trained = g47_model(name, q, K)
            g47_sync()
            t0 = time.perf_counter()
            plan, _ = g47_lgnn_plan(domain, M, trained)
            g47_sync()
            prep = time.perf_counter() - t0

            def apply(cpu):
                return g47_lgnn_predict(cpu, plan, domain, trained['model']).cpu()
            batch = g47_largest_batch(apply, source, plan)
            stat = g47_batch_timing(apply, source, f'wp1_lgnn_{name}_q{q}_K{K}_M{M}')
            memory = g47_storage_bytes({'plan': plan, 'alpha': trained['model'].alpha})
            del plan
            if DEVICE.type == 'cuda':
                torch.cuda.empty_cache()
            offline, cold_process = g47_wp1_offline_repeats('LGNN', name, M, q=q, K=K)
            offline_rows.extend(({'domain': name, 'method': 'LGNN', 'q': q, 'K': K, 'M': M, 'run': i, 'A_s': value, 'cold_process': cold_process} for i, value in enumerate(offline)))
            rows.append({'domain': name, 'method': 'LGNN', 'q': q, 'K': K, 'M': M, 'A_s': float(np.median(offline)), 'A_repeats': len(offline), **stat, 'cold_process': cold_process, 'precision': 'float64', 'storage_MiB': sum(memory.values()) / 1024 ** 2, 'subbatch_size': batch, 'notes': 'GPU host-to-host; offline uses cold worker' if cold_process else 'GPU host-to-host; offline uses same-process rebuilds'})
            if cpu_lgnn:
                saved_device = DEVICE
                cpu_plan = None
                try:
                    import copy
                    cpu_model = copy.copy(trained['model'])
                    cpu_model.__dict__ = {k: v.cpu() if torch.is_tensor(v) else v for k, v in cpu_model.__dict__.items()}
                    globals()['DEVICE'] = torch.device('cpu')
                    cpu_plan, _ = g47_lgnn_plan(domain, M, {'model': cpu_model})

                    def cpu_apply(host):
                        return g47_lgnn_predict(host, cpu_plan, domain, cpu_model)
                    cpu_stat = g47_batch_timing(cpu_apply, source, f'wp1_lgnn_CPU_{name}_q{q}_K{K}_M{M}', device='CPU')
                    cpu_memory = g47_storage_bytes({'plan': cpu_plan, 'alpha': cpu_model.alpha})
                    del cpu_plan
                    cpu_plan = None
                    cpu_offline = g47_cold_offline('LGNN', name, M, q=q, K=K, device='CPU')
                    rows.append({'domain': name, 'method': 'LGNN', 'device': 'CPU', 'q': q, 'K': K, 'M': M, 'A_s': float(np.median(cpu_offline)), 'A_repeats': len(cpu_offline), 'storage_MiB': sum(cpu_memory.values()) / 1024 ** 2, 'cold_process': True, 'precision': 'float64', 'subbatch_size': len(source), **cpu_stat})
                except (RuntimeError, MemoryError) as exc:
                    rows.append({'domain': name, 'method': 'LGNN', 'device': 'CPU', 'q': q, 'K': K, 'M': M, 'status': 'failed', 'notes': str(exc).splitlines()[0]})
                finally:
                    globals()['DEVICE'] = saved_device
                    del cpu_plan
        if pyamg is not None:
            system = build_cellface_fdm_amg(domain, M)

            def amg_apply(cpu):
                return torch.from_numpy(np.stack([solve_cellface_amg(system, grid)[0] for grid in cpu.numpy()]))
            stat = g47_batch_timing(amg_apply, source, f'wp1_amg_{name}_M{M}', device='CPU')
            retained = [system['A'], system['inside_ids'], system['mask']]
            for level in system['hierarchy'].levels:
                retained.extend((getattr(level, k, None) for k in ('A', 'P', 'R', 'B')))
            sparse_bytes = sum(g47_storage_bytes(retained).values())
            del system
            offline, cold_process = g47_wp1_offline_repeats('AMG', name, M)
            offline_rows.extend(({'domain': name, 'method': 'FDM(AMG)', 'M': M, 'run': i, 'A_s': value, 'cold_process': cold_process} for i, value in enumerate(offline)))
            rows.append({'domain': name, 'method': 'FDM(AMG)', 'M': M, 'A_s': float(np.median(offline)), 'A_repeats': len(offline), 'cold_process': cold_process, 'storage_MiB': sparse_bytes / 1024 ** 2, 'subbatch_size': 1, 'batching_note': '50-solve host call; PyAMG single-RHS API; shared hierarchy', **stat, 'tol': 1e-10, 'maxiter': 200, 'acceleration': 'cg', 'precision': 'float64', 'notes': 'CPU pyamg; not compared as GPU speed; ' + ('offline uses cold worker' if cold_process else 'offline uses same-process rebuilds')})
        else:
            rows.append({'domain': name, 'method': 'FDM(AMG)', 'M': M, 'status': 'not_measured', 'notes': 'pyamg unavailable'})
        entry_data = G47_GEOFNO_CACHE.get((name, 'early_stop'))
        if entry_data is not None and int(entry_data[1]['M']) != int(M):
            rows.append({'domain': name, 'method': 'Geo-FNO', 'M': M, 'status': 'not_measured', 'notes': f"trained Geo-FNO grid M={entry_data[1]['M']} differs from timing M={M}"})
            entry_data = None
        if entry_data is not None:
            entry, dataset = entry_data
            entry['model'].to(DEVICE).eval()
            entry['iphi'].to(DEVICE).eval()
            fhost = dataset['f_test'].contiguous()
            micro = int(entry.get('inference_micro_batch_size', entry['micro_batch_size']))

            def geofno_apply(cpu):
                return g47_geofno_apply(entry, dataset, cpu).cpu()
            stat = g47_batch_timing(geofno_apply, fhost, f'wp1_geofno_{name}_M{M}', allow_float32=False)
            rows.append({'domain': name, 'method': 'Geo-FNO', 'M': M, 'A_s': entry['g47_A_s'], 'A_repeats': G47_OFFLINE_REPEATS, **stat, 'micro_batch': micro, 'subbatch_size': micro, 'precision': 'float64', 'storage_MiB': sum(g47_geofno_storage(entry, dataset).values()) / 1024 ** 2, 'notes': 'same GPU; official topology with float64/complex128'})
            entry['model'].cpu()
            entry['iphi'].cpu()
            _release_geofno_domain_cache(dataset)
            saved = entry['_g47_namespace']['DEVICE']
            try:
                entry['_g47_namespace']['DEVICE'] = torch.device('cpu')
                cpu_stat = g47_batch_timing(geofno_apply, fhost, f'wp1_geofno_CPU_{name}_M{M}', device='CPU')
                rows.append({'domain': name, 'method': 'Geo-FNO', 'M': M, **cpu_stat, 'A_s': np.nan, 'A_repeats': 0, 'precision': 'float64', 'micro_batch': micro, 'subbatch_size': micro, 'storage_MiB': sum(g47_geofno_storage(entry, dataset).values()) / 1024 ** 2, 'notes': 'CPU inference supported; CPU cold training not measured; no total-cost claim'})
            finally:
                entry['_g47_namespace']['DEVICE'] = saved
                _release_geofno_domain_cache(dataset)
            if DEVICE.type == 'cuda':
                torch.cuda.empty_cache()
        elif not any((row.get('domain') == name and row.get('method') == 'Geo-FNO' and (row.get('M') == M) for row in rows)):
            rows.append({'domain': name, 'method': 'Geo-FNO', 'M': M, 'status': 'not_measured', 'notes': 'run g47_wp1_geofno first'})
    g47_save_csv('wp1_offline_repeats.csv', offline_rows)
    g47_save_csv('wp1_cold_phase_records.csv', G47_OFFLINE_RECORDS)
    return g47_save_csv('wp1_timings.csv', rows)

def g47_wp1_paper_timings():
    """Include the loose-table grids and the tight square grid already in paper."""
    frames = [g47_wp1_timings()]
    saved_qK = G47_QK.copy()
    saved_extra = G47_EXTRA_QK.copy()
    try:
        for name, spec in SECTION45_TIGHT_SELECTIONS.items():
            if int(spec['M']) == int(SECTION45_LOOSE_SELECTIONS[name]['M']):
                continue
            G47_QK[name] = (int(spec['q']), int(spec['K']))
            G47_EXTRA_QK[name] = ()
            part = g47_wp1_timings(domains=(name,), M=int(spec['M']))
            frames.append(part[part.method != 'Geo-FNO'])
    finally:
        G47_QK.clear()
        G47_QK.update(saved_qK)
        G47_EXTRA_QK.clear()
        G47_EXTRA_QK.update(saved_extra)
    g47_save_csv('wp1_offline_repeats.csv', [r for r in G47_OFFLINE_RECORDS if r['method'] in ('LGNN', 'AMG')])
    return g47_save_csv('wp1_timings.csv', pd.concat(frames, ignore_index=True))

def g47_wp1_geofno(domains=G47_GEOFNO_DOMAINS, M=None):
    """FD-label, float64 early-stop/full-500 comparison; expensive opt-in."""
    rows = []
    requested_M = M
    for name in domains:
        M = int(SECTION45_LOOSE_SELECTIONS[name]['M'] if requested_M is None else requested_M)
        domain = DOMAINS[name]
        g47_load_parameters(domain, G47_N_TEST, 20260924)
        for mode in ('early_stop', 'full_500'):
            namespace = g47_geofno_namespace(mode)
            offline = g47_cold_offline('Geo-FNO', name, M, mode=mode)
            records = G47_OFFLINE_RECORDS[-len(offline):]
            chosen = sorted(records, key=lambda row: row['A_s'])[len(records) // 2]
            artifact = torch.load(chosen['artifact'], map_location='cpu', weights_only=False)
            dataset = artifact['dataset']
            entry = artifact['entry']
            entry['model'] = namespace['OfficialGeoFNO2d'](GEOFNO_MODES, GEOFNO_MODES, GEOFNO_WIDTH, in_channels=3, out_channels=1, s1=M, s2=M).to(DEVICE).double()
            entry['iphi'] = namespace['OfficialGeoIPHI'](width=GEOFNO_WIDTH).to(DEVICE).double()
            entry['model'].load_state_dict(artifact['model'])
            entry['iphi'].load_state_dict(artifact['iphi'])
            entry['model'].eval()
            entry['iphi'].eval()
            for module in (entry['model'], entry['iphi']):
                for parameter in module.parameters():
                    expected = torch.complex128 if parameter.is_complex() else torch.float64
                    if parameter.dtype != expected:
                        raise TypeError('Geo-FNO precision drift')
            entry['_g47_namespace'] = namespace
            entry['g47_A_s'] = float(np.median(offline))

            def apply(host):
                return g47_geofno_apply(entry, dataset, host).cpu()
            pred = apply(dataset['f_test'])
            errors = np.linalg.norm(pred.numpy() - dataset['u_test'].numpy(), axis=1) / np.maximum(np.linalg.norm(dataset['u_test'].numpy(), axis=1), 1e-300)
            timing = g47_batch_timing(apply, dataset['f_test'], f'wp1_geofno_{name}_{mode}_M{M}')
            G47_GEOFNO_CACHE[name, mode] = (entry, dataset)
            rows.append({'domain': name, 'mode': mode, 'M': M, 'n_train': 1000, 'n_val': 200, 'n_test': G47_N_TEST, 'generation_time_s': dataset['generation_time_s'], 'label_generation_method': 'cellface_FDM_AMG_1200_solutions', 'training_time_s': entry['optimization_time_s'], 'epochs': entry['epochs_completed'], 'error_mean': float(np.mean(errors)), 'error_median': float(np.median(errors)), 'error_max': float(np.max(errors)), 'evaluation_checkpoint': 'best_validation_state', 'precision': 'float64/complex128', 'fresh_start_epoch': 1, 'latent_grid_M': M, 'physical_training_grid_M': M, 'training_micro_batch_size': entry['micro_batch_size'], 'subbatch_size': entry.get('inference_micro_batch_size', entry['micro_batch_size']), 'training_output_chunk': entry['training_output_points_per_step'], 'early_stop_reason': entry['early_stop_reason'], 'A_s': float(np.median(offline)), 'offline_A_repeats': len(offline), 'offline_cold_process': True, 'offline_protocol_status': 'three_independent_post_import_builds', **timing})
            entry['history'].to_csv(g47_output_dir() / f'wp1_geofno_history_{name}_{mode}.csv', index=False)
            entry['model'].cpu()
            entry['iphi'].cpu()
            _release_geofno_domain_cache(dataset)
            if DEVICE.type == 'cuda':
                torch.cuda.empty_cache()
            g47_save_csv('wp1_geofno.csv', rows)
    g47_write_manifest()
    return g47_save_csv('wp1_geofno.csv', rows)

def g47_geofno_namespace(mode='early_stop'):
    """Precision-only AST adaptation, leaving the official architecture intact."""
    import ast
    bundle = g47_bundle()

    class FP64(ast.NodeTransformer):

        def visit_Attribute(self, node):
            self.generic_visit(node)
            if isinstance(node.value, ast.Name) and node.value.id in ('torch', 'np'):
                node.attr = {'cfloat': 'cdouble', 'float32': 'float64'}.get(node.attr, node.attr)
            if node.attr == 'float':
                node.attr = 'double'
            return node

        def visit_Assign(self, node):
            self.generic_visit(node)
            if any((isinstance(t, ast.Attribute) and t.attr == 'allow_tf32' for t in node.targets)):
                node.value = ast.Constant(False)
            return node
    official = {'__name__': 'g47_official_fp64'}
    tree = ast.fix_missing_locations(FP64().visit(ast.parse(bundle['official'])))
    exec(compile(tree, 'g47_official_fp64', 'exec'), official)
    namespace = dict(globals())
    namespace.update({'OfficialGeoFNO2d': official['FNO2d'], 'OfficialGeoIPHI': official['IPHI'], 'geofno_count_params': official['count_params']})
    tree = ast.parse(bundle['section45'])
    definitions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and ('geofno' in n.name or n.name == 'generate_geofno_dataset')]
    tree = ast.fix_missing_locations(FP64().visit(ast.Module(body=definitions, type_ignores=[])))
    exec(compile(tree, 'g47_geofno_fp64', 'exec'), namespace)
    namespace.update({'GEOFNO_NUMPY_DTYPE': np.float64, 'GEOFNO_EPOCHS': 500, 'GEOFNO_ENABLE_CHECKPOINT': False, 'GEOFNO_RESUME_CHECKPOINT': False, 'GEOFNO_CHECKPOINT_DIR': g47_output_dir() / 'new_geofno_runs', 'GEOFNO_EARLY_STOP_TARGET': 0.0095 if mode == 'early_stop' else -1.0, 'GEOFNO_EARLY_STOP_MIN_EPOCHS': 50 if mode == 'early_stop' else 501, 'GEOFNO_EARLY_STOP_PATIENCE_CHECKS': 12 if mode == 'early_stop' else 10 ** 9, 'GEOFNO_FULL_VALIDATION_SAMPLES': 200})
    return namespace

def g47_geofno_fd_dataset(domain, M, namespace, n_train=1000, n_val=200):
    """Generation includes FD assembly, AMG setup and all training/val solves."""
    start = time.perf_counter()
    data = namespace['generate_geofno_dataset'](domain, M, n_train, n_val, 0, seed=20260924)
    parameters = _sample_mms_parameters(domain, n_train + n_val, SECTION45_GAUSSIAN_MAX, 20260924)
    system = build_cellface_fdm_amg(domain, M)
    mask = data['mask'].ravel()
    f_points = torch.cat((data['f_train'], data['f_val'])).numpy()
    labels = []
    for index, f in enumerate(f_points):
        grid = np.zeros(M * M, dtype=np.float64)
        grid[mask] = f
        labels.append(solve_cellface_amg(system, grid.reshape(M, M))[0].ravel()[mask])
        if (index + 1) % 100 == 0:
            print(f'[4.7.1/Geo-FNO FD labels] {domain.name}: {index + 1}/{n_train + n_val}')
    labels = torch.from_numpy(np.stack(labels))
    data['u_train'] = labels[:n_train].contiguous()
    data['u_val'] = labels[n_train:].contiguous()
    data['u_mean'] = float(data['u_train'].mean())
    data['u_std'] = max(float(data['u_train'].std()), 1e-12)
    test = g47_fields(domain, M)
    data['f_test_grid'], data['u_test_grid'] = (test['f'], test['u'])
    data['f_test'] = test['f'].reshape(G47_N_TEST, -1)[:, mask].contiguous()
    data['u_test'] = test['u'].reshape(G47_N_TEST, -1)[:, mask].contiguous()
    data['n_test'] = G47_N_TEST
    data['coords'] = data['coords'].double()
    data['generation_time_s'] = time.perf_counter() - start
    (g47_output_dir() / f'geofno_training_loads_{domain.name}.json').write_text(_g47_json.dumps({'seed': 20260924, 'count': n_train + n_val, 'parameters': {k: v.tolist() for k, v in parameters.items()}}), encoding='utf-8')
    return data

def g47_geofno_apply(entry, dataset, source):
    namespace = entry['_g47_namespace']
    output = []
    micro = int(entry.get('inference_micro_batch_size', entry['micro_batch_size']))
    with torch.inference_mode():
        for i0 in range(0, len(source), micro):
            output.append(namespace['_geofno_forward_full'](entry['model'], entry['iphi'], source[i0:i0 + micro].to(namespace['DEVICE']), dataset))
    return torch.cat(output)

def g47_geofno_storage(entry, dataset):
    excluded = {'f_train', 'u_train', 'f_val', 'u_val', 'f_test', 'u_test', 'f_train_grid', 'u_train_grid', 'f_test_grid', 'u_test_grid'}
    geometry = {key: value for key, value in dataset.items() if key not in excluded}
    module_state = [module.__dict__ for model in (entry['model'], entry['iphi']) for module in model.modules()]
    caches = {key: value for key, value in entry['_g47_namespace'].items() if key.startswith('_GEOFNO_') and isinstance(value, (dict, list, tuple))}
    return g47_storage_bytes((module_state, geometry, caches))

def run_section_471_wp1(items=('reciprocity', 'jump', 'pointload', 'dirichlet', 'conditioning', 'geofno', 'timings')):
    required = ('DOMAINS', '_section45_train_manual_model', '_sample_mms_parameters', '_evaluate_mms_family', 'build_fast_cellwise_fft_plan')
    missing = [k for k in required if k not in globals()]
    if missing:
        raise RuntimeError(f'Run base and Section 4.5 definitions first: {missing}')
    g47_assert_review_protocol()
    dispatch = {'reciprocity': g47_wp1_reciprocity, 'jump': g47_wp1_jump, 'pointload': g47_wp1_pointload, 'conditioning': g47_wp1_conditioning, 'timings': g47_wp1_paper_timings, 'geofno': g47_wp1_geofno, 'dirichlet': g47_wp1_dirichlet, 'kelvin_table2': g47_wp1_kelvin_table2}
    output = {}
    g47_fix_threads()
    for item in items:
        if item not in dispatch:
            raise ValueError(item)
        output[item] = dispatch[item]()
    g47_write_manifest()
    return output
