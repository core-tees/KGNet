"""Section 4.7.2: reduced classical fast-solver references (WP2).

Requires the Section 4.7.1 definitions. B1 and LGNN run on the same CUDA
device; B2 is reported as a CPU reference, not a GPU speed winner/loser.
"""
from scipy.sparse import csr_matrix as _g47_csr_matrix
from scipy.sparse.linalg import splu as _g47_splu
from contextlib import nullcontext
G47_WP2_PROTOCOL_VERSION = 'review-v3-20260926'
G47_WP2_DOMAINS = ('circle', 'triangle')
G47_WP2_GRIDS = (128, 256, 512)
G47_WP2_LGNN_QK = None
G47_WP2_EXTRA_LGNN_QK = ((2, 3), (16, 3))
G47_WP2_MFS_SOURCES = (32, 64, 128, 256)
G47_WP2_ETA = (0.5, 1.0, 2.0, 4.0)
G47_WP2_OFFLINE_REPEATS = 3
G47_WP2_COLD_PROCESS = True
G47_WP2_TRACE_TOL = 1e-12
G47_WP2_BASIS_LIMIT_BYTES = 2 * 1024 ** 3
G47_WP2_LGNN_BATCH = 50
G47_WP2_MFS_BATCH = 50
G47_WP2_VERIFY = True
G47_WP2_B2_VERIFY_GRIDS = (64, 128, 256, 512, 1024)
G47_WP2_MATCH_TARGETS = (0.1, 0.01, 0.001, 0.0001)
RUN_SECTION472 = False

def g47_wp2_qk_for_domain(name):
    if G47_WP2_LGNN_QK is not None:
        return tuple((tuple(pair) for pair in G47_WP2_LGNN_QK))
    draft = G47_QK.get(name, (int(SECTION45_LOOSE_SELECTIONS[name]['q']), int(SECTION45_LOOSE_SELECTIONS[name]['K'])))
    return tuple(dict.fromkeys((draft, (16, draft[1]), *G47_WP2_EXTRA_LGNN_QK)))

def g47_wp2_use_cold_process():
    """Validate the portable bundle; no silent non-cold fallback."""
    if not G47_WP2_COLD_PROCESS:
        if not G47_DIAGNOSTIC_ONLY:
            raise RuntimeError('Review runs require independent cold-process offline timing.')
        print('[4.7.2] NON-PROTOCOL diagnostic: cold-process timing explicitly disabled.')
        return False
    g47_bundle()
    return True

def g47_wp2_lgnn_offline_rebuilds(domain_name, domain, M, q, K):
    """Time fresh fits and FFT plans, without reusing the evaluation model."""
    import gc
    times = []
    for _ in range(G47_WP2_OFFLINE_REPEATS):
        gc.collect()
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
        g47_sync()
        start = time.perf_counter()
        trained = _section45_train_manual_model(domain_name, {'q': q, 'K': K})
        plan, _ = g47_lgnn_plan(domain, M, trained)
        g47_sync()
        times.append(time.perf_counter() - start)
        del plan, trained
    return times

def g47_square_self(M, domain=None):
    h = 500.0 / int(M) if domain is None else float(domain.L[0]) / int(M)
    return -(math.log(h) + G47_CELL_LOG_C0) / (2.0 * math.pi)

def g47_disk_self(M, domain=None):
    h = 500.0 / int(M) if domain is None else float(domain.L[0]) / int(M)
    return -(math.log(h / math.sqrt(math.pi)) - 0.5) / (2.0 * math.pi)

def g47_lag_kernel_fft(M, device, extended=True):
    """Square-cell averaged 2D logarithmic kernel on a non-wrapping FFT grid."""
    P = int(M) + (4 if extended else 0)
    indices = torch.arange(2 * P, device=device, dtype=torch.float64)
    lag = torch.where(indices <= P, indices, indices - 2 * P)
    h = 500.0 / int(M)
    radius = h * torch.sqrt(lag[:, None] ** 2 + lag[None, :] ** 2)
    kernel = -(1.0 / (2 * math.pi)) * torch.log(torch.clamp(radius, min=1e-30))
    kernel[0, 0] = g47_square_self(M)
    return torch.fft.rfft2(kernel)

def freespace_conv(f, M, kernel_hat=None, extended=True, subbatch=G47_WP2_MFS_BATCH):
    """Shared midpoint particular solution, including square-cell self weight."""
    f = torch.as_tensor(f, dtype=torch.float64, device=DEVICE)
    if f.ndim == 2:
        f = f[None]
    if f.dtype != torch.float64:
        raise TypeError('float64 required')
    P = int(M) + (4 if extended else 0)
    khat = g47_lag_kernel_fft(M, DEVICE, extended) if kernel_hat is None else kernel_hat
    parts = []
    for start in range(0, len(f), int(subbatch)):
        chunk = f[start:start + int(subbatch)]
        padded = torch.zeros((len(chunk), 2 * P, 2 * P), device=DEVICE, dtype=torch.float64)
        offset = 2 if extended else 0
        padded[:, offset:offset + M, offset:offset + M] = chunk
        out = torch.fft.irfft2(torch.fft.rfft2(padded) * khat[None], s=(2 * P, 2 * P))[:, :P, :P]
        parts.append(out * (500.0 / int(M)) ** 2)
    return torch.cat(parts, dim=0)

def g47_polygon_boundary_cheb(domain, n_points):
    vertices = np.asarray(domain.vertices, dtype=np.float64)
    edges = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.linalg.norm(edges, axis=1)
    exact = n_points * lengths / lengths.sum()
    counts = np.floor(exact).astype(int)
    for i in np.argsort(exact - counts)[::-1][:n_points - counts.sum()]:
        counts[i] += 1
    orientation = np.sign(np.sum(vertices[:, 0] * np.roll(vertices[:, 1], -1) - vertices[:, 1] * np.roll(vertices[:, 0], -1)))
    points = []
    normals = []
    for a, e, count in zip(vertices, edges, counts):
        t = 0.5 * (1.0 + np.cos(np.pi * (np.arange(count) + 0.5) / count))
        points.append(a + t[:, None] * e)
        n = orientation * np.array([e[1], -e[0]]) / np.linalg.norm(e)
        normals.append(np.broadcast_to(n, (count, 2)))
    return (np.concatenate(points), np.concatenate(normals))

def g47_mfs_boundary(domain, count):
    if domain.name == 'circle':
        return domain.sample_boundary(count)[:2]
    return g47_polygon_boundary_cheb(domain, count)

def g47_mfs_exterior(domain, Ns, eta):
    if domain.name == 'circle':
        base, normals, _ = domain.sample_boundary(Ns)
    else:
        vertices = np.asarray(domain.vertices, dtype=np.float64)
        edges = np.roll(vertices, -1, axis=0) - vertices
        lengths = np.linalg.norm(edges, axis=1)
        arc = (np.arange(Ns) + 0.5) * lengths.sum() / Ns
        cumulative = np.r_[0, np.cumsum(lengths)]
        edge_id = np.searchsorted(cumulative[1:], arc, side='right')
        t = (arc - cumulative[edge_id]) / lengths[edge_id]
        base = vertices[edge_id] + t[:, None] * edges[edge_id]
        orientation = np.sign(np.sum(vertices[:, 0] * np.roll(vertices[:, 1], -1) - vertices[:, 1] * np.roll(vertices[:, 0], -1)))
        ee = edges[edge_id]
        normals = orientation * np.column_stack((ee[:, 1], -ee[:, 0])) / lengths[edge_id, None]
        at_start = t < 1e-12
        at_end = t > 1 - 1e-12
        for index in np.flatnonzero(at_start | at_end):
            vertex = int(edge_id[index] if at_start[index] else (edge_id[index] + 1) % len(edges))
            before = edges[(vertex - 1) % len(edges)]
            after = edges[vertex]
            n_before = orientation * np.array([before[1], -before[0]]) / np.linalg.norm(before)
            n_after = orientation * np.array([after[1], -after[0]]) / np.linalg.norm(after)
            bisector = n_before + n_after
            normals[index] = bisector / np.linalg.norm(bisector)
    exterior = base + float(eta) * 500.0 * math.pi / Ns * normals
    if np.any(domain.inside(exterior)):
        raise ValueError('At least one MFS source is not strictly exterior')
    return exterior

def g47_mfs_factor(domain, Ns, eta):
    g47_sync()
    start = time.perf_counter()
    boundary, _ = g47_mfs_boundary(domain, 4 * Ns)
    exterior = g47_mfs_exterior(domain, Ns, eta)
    xb = tpack(domain.normalize(boundary))
    z = tpack(domain.normalize(exterior))
    A = torch.cat((pairwise_phi_torch(xb, z, domain), torch.ones((len(boundary), 1), device=DEVICE, dtype=torch.float64)), dim=1)
    g47_sync()
    assembly_time = time.perf_counter() - start
    factor_start = time.perf_counter()
    scales = torch.linalg.vector_norm(A, dim=0)
    U, s, Vh = torch.linalg.svd(A / scales[None], full_matrices=False)
    keep = s / s[0] > G47_WP2_TRACE_TOL
    P = Vh[keep].T / s[keep][None] / scales[:, None] @ U[:, keep].T
    raw_s = torch.linalg.svdvals(A)
    raw_cond = float((raw_s[0] / raw_s[-1]).item())
    g47_sync()
    return {'boundary': boundary, 'exterior': exterior, 'z': z, 'P': P, 'rank': int(keep.sum().item()), 'cond_A': raw_cond, 'factor_time_s': time.perf_counter() - start, 'matrix_assembly_s': assembly_time, 'SVD_and_pseudoinverse_s': time.perf_counter() - factor_start, 'factor_storage_bytes': sum((t.numel() * t.element_size() for t in (P, z)))}

def g47_cubic_interpolation(domain, M, boundary, extended=True):
    """Tensor-product 4x4 Lagrange trace map, including two ghost-grid cells."""
    P = M + (4 if extended else 0)
    offset = 2 if extended else 0
    axes = []
    for axis in range(2):
        pos = (boundary[:, axis] - domain.bbox_min[axis]) / (domain.L[axis] / M) - 0.5 + offset
        left = np.clip(np.floor(pos).astype(int) - 1, 0, P - 4)
        nodes = left[:, None] + np.arange(4)[None]
        weights = np.ones((len(boundary), 4), dtype=np.float64)
        for j in range(4):
            for k in range(4):
                if j != k:
                    weights[:, j] *= (pos - nodes[:, k]) / (j - k)
        axes.append((nodes, weights))
    nx, wx = axes[0]
    ny, wy = axes[1]
    ids = []
    weights = []
    for iy in range(4):
        for ix in range(4):
            ids.append(ny[:, iy] * P + nx[:, ix])
            weights.append(wy[:, iy] * wx[:, ix])
    return (torch.as_tensor(np.stack(ids, axis=1), device=DEVICE, dtype=torch.long), torch.as_tensor(np.stack(weights, axis=1), device=DEVICE, dtype=torch.float64))

def g47_mfs_grid_plan(domain, M, Ns, eta, factor=None):
    g47_sync()
    start = time.perf_counter()
    factor = g47_mfs_factor(domain, Ns, eta) if factor is None else factor
    prepare_start = time.perf_counter()
    _, _, points, mask, h = cell_centered_grid(domain, M)
    active = np.flatnonzero(mask.ravel())
    target = tpack(domain.normalize(points[active]))
    ids, weights = g47_cubic_interpolation(domain, M, factor['boundary'], extended=True)
    kernel = g47_lag_kernel_fft(M, DEVICE, extended=True)
    g47_sync()
    prepare_time = time.perf_counter() - prepare_start
    basis_start = time.perf_counter()
    basis_bytes = len(active) * (Ns + 1) * 8
    free = torch.cuda.mem_get_info(DEVICE)[0] if DEVICE.type == 'cuda' else 2 ** 60
    store_basis = basis_bytes < G47_WP2_BASIS_LIMIT_BYTES and basis_bytes < 0.25 * free
    basis = None
    if store_basis:
        basis = torch.empty((len(target), Ns + 1), device=DEVICE, dtype=torch.float64)
        for i0 in range(0, len(target), 32768):
            vals = pairwise_phi_torch(target[i0:i0 + 32768], factor['z'], domain)
            basis[i0:i0 + len(vals), :-1] = vals
            basis[i0:i0 + len(vals), -1] = 1.0
    g47_sync()
    basis_time = time.perf_counter() - basis_start
    plan = {'factor': factor, 'M': M, 'mask': torch.as_tensor(mask, device=DEVICE), 'active': torch.as_tensor(active, device=DEVICE, dtype=torch.long), 'target': target, 'basis': basis, 'basis_stored': bool(store_basis), 'trace_ids': ids, 'trace_weights': weights, 'kernel': kernel, 'sample_batch': G47_WP2_MFS_BATCH, 'offline_phases': {'matrix_assembly_s': factor['matrix_assembly_s'], 'SVD_and_pseudoinverse_s': factor['SVD_and_pseudoinverse_s'], 'grid_kernel_interpolation_s': prepare_time, 'basis_generation_s': basis_time}, 'plan_time_s': time.perf_counter() - start}
    storage = g47_storage_bytes(plan)
    plan['storage_bytes'] = sum(storage.values())
    plan['storage_gpu_bytes'] = storage['GPU']
    plan['storage_cpu_bytes'] = storage['CPU']
    plan['basis_bytes'] = 0 if basis is None else basis.numel() * basis.element_size()
    return plan

@torch.inference_mode()
def g47_mfs_predict(source, plan, domain, phases=None):

    def tick(name, start):
        if phases is not None:
            g47_sync()
            phases[name] = phases.get(name, 0.0) + time.perf_counter() - start
        return time.perf_counter() if phases is not None else 0.0
    stamp = time.perf_counter() if phases is not None else 0.0
    f = torch.as_tensor(source, device=DEVICE, dtype=torch.float64)
    stamp = tick('host_to_device_s', stamp)
    if f.ndim == 2:
        f = f[None]
    M = plan['M']
    results = []
    batch = int(plan.get('sample_batch', G47_WP2_MFS_BATCH))
    for i0 in range(0, len(f), batch):
        chunk = f[i0:i0 + batch] * plan['mask'][None]
        p = freespace_conv(chunk, M, plan['kernel'], extended=True, subbatch=batch)
        stamp = tick('mask_and_particular_FFT_s', stamp)
        trace = (p.reshape(len(chunk), -1)[:, plan['trace_ids']] * plan['trace_weights'][None]).sum(-1)
        stamp = tick('boundary_interpolation_s', stamp)
        alpha = -(trace @ plan['factor']['P'].T)
        stamp = tick('coefficient_matmul_s', stamp)
        if plan['basis'] is not None:
            corrected = alpha @ plan['basis'].T
        else:
            blocks = []
            for j0 in range(0, len(plan['target']), 32768):
                vals = pairwise_phi_torch(plan['target'][j0:j0 + 32768], plan['factor']['z'], domain)
                vals = torch.cat((vals, torch.ones((len(vals), 1), device=DEVICE, dtype=torch.float64)), dim=1)
                blocks.append(alpha @ vals.T)
            corrected = torch.cat(blocks, dim=1)
        stamp = tick('basis_generation_and_field_matmul_s', stamp)
        out = p[:, 2:2 + M, 2:2 + M].reshape(len(chunk), -1).clone()
        out[:, plan['active']] += corrected
        results.append(out.reshape(-1, M, M) * plan['mask'][None])
        stamp = tick('grid_scatter_s', stamp)
    result = torch.cat(results, dim=0)
    tick('output_concat_s', stamp)
    return result

def g47_largest_batch(call, sources, plan):
    """Choose largest fitting subbatch by bisection; probing is not timed."""
    lo, hi, best = (1, len(sources), None)
    attempts = []
    first = True
    while lo <= hi:
        batch = hi if first else (lo + hi) // 2
        first = False
        plan['sample_batch'] = batch
        try:
            result = call(sources)
            g47_sync()
            del result
        except torch.OutOfMemoryError:
            attempts.append(batch)
            hi = batch - 1
            torch.cuda.empty_cache()
        else:
            best = batch
            lo = batch + 1
    if best is None:
        raise MemoryError('Even one query does not fit; configuration is retained as failed.')
    plan['sample_batch'] = best
    plan['OOM_probe_batches'] = attempts
    return best

def g47_b1_phase_audit(source, plan, domain, tag):
    """Synchronized phase probes; diagnostic, not the headline timing."""
    rows = []
    for repeat in range(G47_REPEATS):
        phases = {}
        result = g47_mfs_predict(source, plan, domain, phases=phases)
        start = time.perf_counter()
        host = result.cpu()
        g47_sync()
        phases['device_to_host_s'] = time.perf_counter() - start
        del result, host
        rows.append({'run': repeat, 'loads': len(source), 'basis_stored': plan['basis_stored'], 'synchronization_per_phase': True, **{k: v / len(source) for k, v in phases.items()}})
    frame = g47_save_csv(f'{tag}_phases.csv', rows)
    return {'B1_phase_sum_probe_s': float(frame.select_dtypes(include='number').filter(regex='_s$').sum(axis=1).median()), 'B1_phase_note': 'extra per-phase synchronizations; not headline b; stored matrices built offline'}

def g47_lgnn_plan(domain, M, trained):
    g47_sync()
    start = time.perf_counter()
    if SECTION45_FAST_FFT_DTYPE != torch.float64 or trained['model'].alpha.dtype != torch.float64:
        raise TypeError('WP1/WP2 require float64 LGNN coefficients and FFT fields.')
    if DEVICE.type == 'cuda':
        plan = build_fast_cellwise_fft_plan(trained['model'], domain, M)
    else:
        import psutil
        model = trained['model']
        cell_ids, active_ids, cells, mask = _section45_vectorized_cell_layout(domain, model.q, M)
        estimate = 4 * len(cells) * (2 * M) * (M + 1) * 16
        if estimate > 0.5 * psutil.virtual_memory().available:
            raise MemoryError('CPU kernel-bank preflight failed; configuration is reported, not dropped.')
        kernels = torch.empty((4, len(cells), 2 * M, M + 1), device=DEVICE, dtype=torch.complex128)
        _section45_batched_kernel_bank(model, domain, M, cells, kernels)
        plan = {'M': M, 'active_cell_count': len(cells), 'active_ids': active_ids, 'cells_tensor': cells, 'cell_ids': cell_ids, 'kernels': kernels, 'active_masks': cell_ids[None] == active_ids[:, None, None], 'domain_mask': mask.double(), 'real_dtype': torch.float64, 'complex_dtype': torch.complex128, 'frequency_width': M + 1}
    shared_free = g47_lag_kernel_fft(M, DEVICE, extended=False)
    old_free = shared_free - (g47_square_self(M, domain) - g47_disk_self(M, domain))
    plan['kernels'][0].sub_(old_free[None])
    plan['shared_free_kernel'] = shared_free
    plan['g47_mask'] = torch.as_tensor(cell_centered_grid(domain, M)[3], device=DEVICE)
    plan['freespace_self_scheme'] = 'shared_square_cell_average'
    plan['sample_batch'] = G47_WP2_LGNN_BATCH
    g47_sync()
    return (plan, time.perf_counter() - start)

@torch.inference_mode()
def g47_lgnn_predict(source, plan, domain, model):
    f = torch.as_tensor(source, device=DEVICE, dtype=torch.float64)
    if f.ndim == 2:
        f = f[None]
    parts = []
    batch = int(plan.get('sample_batch', G47_WP2_LGNN_BATCH))
    for i0 in range(0, len(f), batch):
        chunk = f[i0:i0 + batch]
        u = apply_fast_cellwise_fft_batch(model, domain, chunk, plan, sample_batch=batch)
        mask = plan['g47_mask']
        p = freespace_conv(chunk * mask[None], plan['M'], plan['shared_free_kernel'], extended=False, subbatch=batch)[:, :plan['M'], :plan['M']]
        parts.append((u + p) * mask[None])
    return torch.cat(parts, dim=0)

def g47_wp2_error(pred, exact, mask):
    return g47_error(pred, exact, mask)

def g47_wp2_row(domain, method, device, M, error, offline, timing, storage, notes='', **params):
    return {'domain': domain, 'method': method, 'device': device, 'M': M, 'q': params.get('q', np.nan), 'K': params.get('K', np.nan), 'N_s': params.get('N_s', np.nan), 'eta': params.get('eta', np.nan), 'subbatch_size': params.get('subbatch', np.nan), 'A_s': float(offline), 'b_median_s': timing['b_median_s'], 'b_q1_s': timing['b_q1_s'], 'b_q3_s': timing['b_q3_s'], 'E_mean': float(np.mean(error)), 'E_median': float(np.median(error)), 'E_max': float(np.max(error)), 'storage_MiB': float(storage / 1024 ** 2), 'peak_query_extra_MiB': timing['peak_query_extra_MiB'], 'gpu_peak_allocated_MiB': timing.get('gpu_peak_allocated_MiB', np.nan), 'gpu_resident_allocated_MiB': timing.get('gpu_resident_allocated_MiB', np.nan), 'timed_loads': timing.get('timed_loads', G47_N_TEST), 'T_50_s': float(offline) + G47_N_TEST * timing['b_median_s'], 'headline_eligible': params.get('headline_eligible', True), 'warmups': timing['warmups'], 'repeats': timing['repeats'], 'notes': notes, 'status': 'ok'}

def g47_b2_arm(domain, P, Q):
    """Distance from an interior cell center to the analytic boundary on PQ."""
    delta = Q - P
    if domain.name == 'circle':
        r = P - domain.center
        aa = delta @ delta
        bb = 2 * (r @ delta)
        cc = r @ r - domain.radius ** 2
        roots = np.roots([aa, bb, cc])
        candidates = [z.real for z in roots if abs(z.imag) < 1e-10 and z.real > 0]
        if not candidates:
            raise RuntimeError('No circle segment intersection')
        return float(min(candidates)) * np.linalg.norm(delta)
    vertices = np.asarray(domain.vertices, dtype=np.float64)
    hit = []
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        edge = b - a
        den = delta[0] * edge[1] - delta[1] * edge[0]
        if abs(den) < 1e-14:
            continue
        z = a - P
        t = (z[0] * edge[1] - z[1] * edge[0]) / den
        s = (z[0] * delta[1] - z[1] * delta[0]) / den
        if 0 < t <= 1 + 1e-10 and -1e-10 <= s <= 1 + 1e-10:
            hit.append(t)
    if not hit:
        raise RuntimeError('No polygon segment intersection')
    return min(hit) * np.linalg.norm(delta)

def g47_b2_build(domain, M):
    """Shortley-Weller -Laplace, nonsymmetric cut-cell stencil and reused LU."""
    from scipy.sparse import coo_matrix
    t0 = time.perf_counter()
    _, _, points, mask, h = cell_centered_grid(domain, M)
    active = np.flatnonzero(mask.ravel())
    lookup = np.full(M * M, -1, dtype=np.int64)
    lookup[active] = np.arange(len(active))
    rows = []
    cols = []
    data = []
    collapsed = 0
    collapsed_ids = []
    directions = ((1, 0), (-1, 0), (0, 1), (0, -1))
    for row, flat in enumerate(active):
        iy, ix = divmod(int(flat), M)
        P = points[flat]
        arms = []
        neighbours = []
        for dx, dy in directions:
            nx, ny = (ix + dx, iy + dy)
            if 0 <= nx < M and 0 <= ny < M and mask[ny, nx]:
                arms.append(h)
                neighbours.append(lookup[ny * M + nx])
                continue
            Q = P + h * np.array([dx, dy], dtype=np.float64)
            arms.append(g47_b2_arm(domain, P, Q))
            neighbours.append(-1)
        if min(arms) < 1e-08 * h:
            rows.append(row)
            cols.append(row)
            data.append(1.0)
            collapsed += 1
            collapsed_ids.append(row)
            continue
        diag = 0.0
        for a, b, j, k in ((0, 1, 0, 1), (2, 3, 2, 3)):
            ha, hb = (arms[a], arms[b])
            diag += 2.0 / (ha * hb)
            for side, other in ((a, hb), (b, ha)):
                neighbor = neighbours[side]
                if neighbor >= 0:
                    value = -2.0 / (arms[side] * (ha + hb))
                    rows.append(row)
                    cols.append(neighbor)
                    data.append(value)
        rows.append(row)
        cols.append(row)
        data.append(diag)
    A = coo_matrix((data, (rows, cols)), shape=(len(active), len(active))).tocsr()
    assembly = time.perf_counter() - t0
    t1 = time.perf_counter()
    lu = _g47_splu(A.tocsc(), permc_spec='COLAMD')
    factor = time.perf_counter() - t1
    storage = A.data.nbytes + A.indices.nbytes + A.indptr.nbytes + lu.L.data.nbytes + lu.L.indices.nbytes + lu.L.indptr.nbytes + lu.U.data.nbytes + lu.U.indices.nbytes + lu.U.indptr.nbytes
    storage += active.nbytes + mask.nbytes + lu.perm_r.nbytes + lu.perm_c.nbytes + len(collapsed_ids) * 8
    return {'M': M, 'mask': mask, 'active': active, 'matrix': A, 'lu': lu, 'assembly_time_s': assembly, 'factor_time_s': factor, 'collapsed_rows': collapsed, 'collapsed_ids': np.asarray(collapsed_ids, dtype=np.int64), 'storage_bytes': int(storage)}

def g47_b2_predict(source, system):
    arr = np.asarray(npack(source), dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None]
    M = system['M']
    rhs = arr.reshape(len(arr), -1)[:, system['active']].T.copy()
    rhs[system['collapsed_ids']] = 0.0
    sol = system['lu'].solve(rhs)
    out = np.zeros((len(arr), M * M), dtype=np.float64)
    out[:, system['active']] = sol.T
    return torch.from_numpy(out.reshape(-1, M, M))

def g47_wp2_tune_b1(domain, M, Ns, source_tune, exact_tune, mask):
    trials = []
    for eta in G47_WP2_ETA:
        g47_sync()
        tune_start = time.perf_counter()
        try:
            factor = g47_mfs_factor(domain, Ns, eta)
            plan = g47_mfs_grid_plan(domain, M, Ns, eta, factor)
            pred = g47_mfs_predict(source_tune, plan, domain).cpu().numpy()
            error = g47_wp2_error(pred, exact_tune, mask)
            g47_sync()
            trials.append({'eta': eta, 'E_mean_tune': float(np.mean(error)), 'rank': factor['rank'], 'tuning_time_s': time.perf_counter() - tune_start})
            del plan
        except (RuntimeError, ValueError, torch.OutOfMemoryError) as exc:
            g47_sync()
            trials.append({'eta': eta, 'E_mean_tune': np.nan, 'tuning_time_s': time.perf_counter() - tune_start, 'status': str(exc).splitlines()[0]})
            if DEVICE.type == 'cuda':
                torch.cuda.empty_cache()
    return trials

def g47_pareto_indices(cost, error):
    x, y = (np.asarray(cost), np.asarray(error))
    order = np.lexsort((y, x))
    y = y[order]
    frontier = np.r_[True, y[1:] < np.minimum.accumulate(y)[:-1]] if len(y) else np.array([], dtype=bool)
    return order[frontier]

def g47_wp2_pareto(frame, domain):
    if plt is None:
        return None
    fig, ax = plt.subplots(figsize=(5.1, 3.9))
    for method, color, marker in (('LGNN', '#286e9e', 'o'), ('B1 FFT+MFS', '#bb4937', 's'), ('B2 SW+LU CPU', '#536b51', '^')):
        subset = frame[(frame.domain == domain) & (frame.method == method) & (frame.status == 'ok')]
        if 'headline_eligible' in subset:
            subset = subset[subset.headline_eligible.fillna(False)]
        if len(subset) == 0:
            continue
        x = np.asarray(subset.b_median_s, dtype=float)
        y = np.asarray(subset.E_mean, dtype=float)
        valid = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        x, y = (x[valid], y[valid])
        if len(x) == 0:
            continue
        frontier = g47_pareto_indices(x, y)
        label = method + (' (CPU, not same-device)' if 'CPU' in method else '')
        ax.scatter(x, y, c=color, marker=marker, s=20, label=label)
        ax.plot(x[frontier], y[frontier], color=color, ls='--' if 'CPU' in method else '-')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Median host-to-host time / query (s)')
    ax.set_ylabel('Mean relative $L_2$ error')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(g47_output_dir() / f'wp2_{domain}_pareto.pdf')
    fig.savefig(g47_output_dir() / f'wp2_{domain}_pareto.png', dpi=300)
    return fig

def g47_wp2_matched(frame):
    rows = []
    for domain, M in sorted(set(zip(frame.domain, frame.M))):
        sub = frame[(frame.domain == domain) & (frame.M == M) & (frame.status == 'ok')]
        if 'headline_eligible' not in sub or 'verification_status' not in sub:
            sub = sub[sub.method != 'B1 FFT+MFS']
        else:
            sub = sub[sub.headline_eligible.fillna(False)]
            sub = sub[(sub.method != 'B1 FFT+MFS') | (sub.verification_status == 'passed')]
        for target in G47_WP2_MATCH_TARGETS:
            selected = {}
            for method in ('LGNN', 'B1 FFT+MFS'):
                eligible = sub[(sub.method == method) & (sub.device == 'GPU') & (sub.E_mean <= target)]
                if len(eligible):
                    selected[method] = eligible.sort_values('b_median_s').iloc[0]
            row = {'domain': domain, 'M': M, 'error_target': target, 'L_eligible': 'LGNN' in selected, 'B1_eligible': 'B1 FFT+MFS' in selected, 'same_device_matched': len(selected) == 2, 'B1_verification_required': True}
            for method, prefix in (('LGNN', 'L'), ('B1 FFT+MFS', 'B1')):
                if method in selected:
                    item = selected[method]
                    row[f'{prefix}_E_mean'] = item.E_mean
                    row[f'{prefix}_b_median_s'] = item.b_median_s
                    row[f'{prefix}_A_s'] = item.A_s
                    row[f'{prefix}_N_s'] = item.N_s
                    row[f'{prefix}_eta'] = item.eta
                    row[f'{prefix}_q'] = item.q
                    row[f'{prefix}_K'] = item.K
            if len(selected) == 2:
                row['B1_over_L_online_time'] = selected['B1 FFT+MFS'].b_median_s / selected['LGNN'].b_median_s
            rows.append(row)
    return g47_save_csv('wp2_matched.csv', rows)

def g47_direct_potential_on_points(domain, M, f_grid, boundary, point_batch=16):
    """Independent midpoint sum for checking FFT boundary trace interpolation."""
    _, _, points, mask, h = cell_centered_grid(domain, M)
    source = points[mask.ravel()]
    weights = np.asarray(npack(f_grid), dtype=np.float64).reshape(-1)[mask.ravel()]
    source_t = tpack(domain.normalize(source))
    weight_t = tpack(weights)
    answers = []
    for i0 in range(0, len(boundary), point_batch):
        boundary_t = tpack(domain.normalize(boundary[i0:i0 + point_batch]))
        potential = pairwise_phi_torch(boundary_t, source_t, domain) @ weight_t
        answers.append(npack(potential) * (h * h))
    return np.concatenate(answers)

def g47_wp2_verify_b1(domain_name='circle', Ns=128, eta=1.0, grids=(128, 256, 512)):
    """Write the interpolation and fresh-boundary tests without hiding failures."""
    domain = DOMAINS[domain_name]
    rows = []
    boundary, _ = g47_mfs_boundary(domain, 4 * Ns)
    for M in grids:
        fields = g47_fields(domain, M, tuning=True)
        one = fields['f'][0].to(DEVICE)
        kernel = g47_lag_kernel_fft(M, DEVICE, extended=True)
        p = freespace_conv(one, M, kernel, extended=True)[0]
        ids, weights = g47_cubic_interpolation(domain, M, boundary, extended=True)
        interpolated = npack((p.reshape(-1)[ids] * weights).sum(-1))
        direct = g47_direct_potential_on_points(domain, M, one, boundary)
        discrepancy = float(np.max(np.abs(interpolated - direct)) / max(np.max(np.abs(direct)), 1e-300))
        rows.append({'domain': domain_name, 'M': M, 'N_s': Ns, 'eta': eta, 'trace_interpolation_rel_max': discrepancy, 'target_below_1e-3_at_M256': bool(discrepancy < 0.001) if M == 256 else np.nan})
        if domain_name == 'circle' and M == 256 and (Ns == 128):
            factor = g47_mfs_factor(domain, Ns, eta)
            trace = tpack(interpolated)
            alpha = -(factor['P'] @ trace)
            A = torch.cat((pairwise_phi_torch(tpack(domain.normalize(boundary)), factor['z'], domain), torch.ones((len(boundary), 1), device=DEVICE, dtype=torch.float64)), dim=1)
            rows[-1]['collocation_abs_max'] = float(torch.max(torch.abs(trace + A @ alpha)).item())
            n_fresh = 4 * len(boundary)
            angles = 2 * math.pi * (np.arange(n_fresh) + 0.5) / n_fresh
            fresh = np.column_stack((250 + 250 * np.cos(angles), 250 + 250 * np.sin(angles)))
            p_fresh = g47_direct_potential_on_points(domain, M, one, fresh)
            B = pairwise_phi_torch(tpack(domain.normalize(fresh)), factor['z'], domain)
            B = torch.cat((B, torch.ones((n_fresh, 1), device=DEVICE, dtype=torch.float64)), dim=1)
            residual = p_fresh + npack(B @ alpha)
            fresh_ids, fresh_weights = g47_cubic_interpolation(domain, M, fresh, extended=True)
            fresh_interpolated = npack((p.reshape(-1)[fresh_ids] * fresh_weights).sum(-1))
            rows[-1]['fresh_interpolated_boundary_abs_max'] = float(np.max(np.abs(fresh_interpolated + npack(B @ alpha))))
            rows[-1]['fresh_trace_interpolation_abs_max'] = float(np.max(np.abs(fresh_interpolated - p_fresh)))
            relative = float(np.max(np.abs(residual)) / max(np.max(np.abs(p_fresh)), 1e-300))
            absolute = float(np.max(np.abs(residual)))
            rows[-1]['fresh_boundary_abs_max'] = absolute
            rows[-1]['fresh_boundary_rel_max'] = relative
            rows[-1]['fresh_boundary_target_below_1e-8'] = bool(absolute < 1e-08)
            rows[-1]['fresh_boundary_threshold_is_absolute'] = True
    for i in range(1, len(rows)):
        if rows[i]['trace_interpolation_rel_max'] > 0 and rows[i - 1]['trace_interpolation_rel_max'] > 0:
            rows[i]['observed_order'] = math.log(rows[i - 1]['trace_interpolation_rel_max'] / rows[i]['trace_interpolation_rel_max']) / math.log(rows[i]['M'] / rows[i - 1]['M'])
    if len(rows) > 1:
        overall = math.log(rows[0]['trace_interpolation_rel_max'] / rows[-1]['trace_interpolation_rel_max']) / math.log(rows[-1]['M'] / rows[0]['M'])
        local_pass = all((row.get('observed_order', 2.0) >= 2.0 for row in rows))
        for row in rows:
            row['end_to_end_order'] = overall
            row['overall_order_at_least_2'] = bool(overall >= 2.0)
            row['order_at_least_2'] = bool(local_pass)
    return g47_save_csv(f'wp2_b1_verification_{domain_name}.csv', rows)

def g47_wp2_verify_b2(domains=('circle', 'triangle'), grids=(64, 128, 256, 512, 1024)):
    rows = []
    mms_namespace = dict(globals())
    exec(compile(g47_bundle()['section44_mms'], 'section44_mms_definitions_only', 'exec'), mms_namespace)
    for name in domains:
        domain = DOMAINS[name]
        for M in grids:
            if M >= 1024:
                import psutil
                available = psutil.virtual_memory().available
                if available < 8 * 1024 ** 3:
                    rows.append({'domain': name, 'M': M, 'E_rel': np.nan, 'status': 'memory_preflight_skipped', 'notes': f'available_RAM_GiB={available / 1024 ** 3:.2f}<8; LU fill may exhaust the process'})
                    continue
            try:
                X, Y, _, mask, _ = cell_centered_grid(domain, M)
                exact, source = mms_namespace['manufactured_solution'](domain, X, Y)
                system = g47_b2_build(domain, M)
                pred = g47_b2_predict(source, system)
                error = float(g47_wp2_error(pred, exact[None], mask)[0])
                rows.append({'domain': name, 'M': M, 'E_rel': error, 'collapsed_rows': system['collapsed_rows'], 'status': 'ok'})
                del system, pred
            except (RuntimeError, MemoryError) as exc:
                rows.append({'domain': name, 'M': M, 'E_rel': np.nan, 'status': 'failed', 'notes': str(exc).splitlines()[0]})
        available = [r for r in rows if r['domain'] == name and r['status'] == 'ok']
        for previous, current in zip(available, available[1:]):
            current['local_order'] = math.log(previous['E_rel'] / current['E_rel']) / math.log(current['M'] / previous['M'])
    frame = g47_save_csv('wp2_b2_verification.csv', rows)
    for name in domains:
        part = frame[(frame.domain == name) & (frame.status == 'ok')]
        slopes = part.get('local_order', pd.Series(dtype=float)).dropna()
        complete = set(grids).issubset(set(part.M))
        passed = bool(complete and len(slopes) >= 2 and np.all(np.abs(slopes.iloc[-2:] - 2.0) <= 0.25))
        frame.loc[frame.domain == name, 'convergence_check_passed'] = passed
        frame.loc[frame.domain == name, 'order_acceptance_band'] = '2 +/- 0.25, last two intervals; all requested levels required'
    frame.to_csv(g47_output_dir() / 'wp2_b2_verification.csv', index=False)
    if plt is not None:
        with plt.rc_context(g47_figure_style()):
            fig, ax = plt.subplots(figsize=(4, 3))
            for name in domains:
                part = frame[(frame.domain == name) & (frame.status == 'ok')]
                ax.loglog(part.M, part.E_rel, '-o', ms=3, label=name)
                if len(part):
                    ax.loglog(part.M, part.E_rel.iloc[0] * (part.M.iloc[0] / part.M) ** 2, '--', lw=0.7, color='0.5')
            ax.set_xlabel('Grid size M')
            ax.set_ylabel('Relative $L_2$ error')
            ax.legend()
            ax.grid(alpha=0.2)
            fig.tight_layout()
            fig.savefig(g47_output_dir() / 'wp2_b2_verification.png', dpi=300)
            fig.savefig(g47_output_dir() / 'wp2_b2_verification.pdf')
            plt.close(fig)
    return frame

def g47_verify_gaussian(grids=(64, 128, 256, 512)):
    """Known Newton potential, unit-mass Gaussian; tail outside box negligible."""
    from scipy.special import exp1
    sigma = 25.0
    rows = []
    domain = DOMAINS['square']
    for M in grids:
        X, Y, _, _, h = cell_centered_grid(domain, M)
        radius = np.hypot(X - 250.0, Y - 250.0)
        f = np.exp(-radius ** 2 / (2 * sigma ** 2)) / (2 * math.pi * sigma ** 2)
        exact = -(np.log(radius) + 0.5 * exp1(radius ** 2 / (2 * sigma ** 2))) / (2 * math.pi)
        pred = npack(freespace_conv(f, M, extended=False)[0])
        use = radius < 125.0
        error = float(np.linalg.norm((pred - exact)[use]) / np.linalg.norm(exact[use]))
        row = {'M': M, 'h': h, 'relative_error': error, 'sigma': sigma, 'mass_midpoint': float(f.sum() * h * h), 'self_scheme': 'square_cell_average'}
        if rows:
            row['local_order'] = math.log(rows[-1]['relative_error'] / error) / math.log(M / rows[-1]['M'])
        rows.append(row)
    orders = [row['local_order'] for row in rows if 'local_order' in row]
    passed = len(orders) >= 2 and all((abs(value - 2.0) <= 0.25 for value in orders))
    for row in rows:
        row['second_order_check_passed'] = passed
        row['observed_order_tolerance'] = 0.25
    return g47_save_csv('shared_gaussian_convolution_verification.csv', rows)

def run_section_472_wp2(domains=G47_WP2_DOMAINS, grids=G47_WP2_GRIDS, run_b2=True):
    if DEVICE.type != 'cuda':
        raise RuntimeError('WP2 L and B1 same-device comparison requires CUDA')
    g47_assert_review_protocol()
    g47_fix_threads()
    torch.backends.cuda.matmul.allow_tf32 = False
    verification = {}
    b1_validation = {}
    if G47_WP2_VERIFY:
        gaussian = g47_verify_gaussian()
        gaussian_pass = bool(gaussian.second_order_check_passed.all())
        for name in domains:
            verification[name] = g47_wp2_verify_b1(name)
            audit = verification[name]
            flags = [c for c in audit if 'target_below' in c or c == 'order_at_least_2']
            b1_validation[name] = 'passed' if gaussian_pass and flags and all((audit[c].dropna().astype(bool).all() for c in flags)) else 'failed'
            if b1_validation[name] != 'passed':
                print(f'[4.7.2 verification] {name}: B1 check FAILED; retain diagnostics, withhold validated speed claims.')
        if run_b2:
            verification['B2'] = g47_wp2_verify_b2(domains, G47_WP2_B2_VERIFY_GRIDS)
    cold_process = g47_wp2_use_cold_process()
    rows = []
    tune_rows = []
    offline_rows = []
    for name in domains:
        domain = DOMAINS[name]
        for M in grids:
            print(f'[4.7.2] {name}, M={M}, {G47_N_TEST} test loads + {G47_N_TUNE} tune loads')
            test = g47_fields(domain, M)
            tune = g47_fields(domain, M, tuning=True)
            mask = test['mask']
            sources = test['f'].to(dtype=torch.float64, device='cpu')
            for q, K in g47_wp2_qk_for_domain(name):
                try:
                    trained = g47_model(name, q, K)
                    plan, _ = g47_lgnn_plan(domain, M, trained)

                    def apply(cpu):
                        return g47_lgnn_predict(cpu.to(DEVICE), plan, domain, trained['model']).cpu()
                    batch = g47_largest_batch(apply, sources, plan)
                    pred = apply(sources)
                    err = g47_wp2_error(pred, test['u'], mask)
                    timing = g47_batch_timing(apply, sources, f'wp2_{name}_M{M}_L_q{q}_K{K}')
                    latency = g47_batch_timing(apply, sources[:1], f'wp2_{name}_M{M}_L_q{q}_K{K}_single')
                    memory = g47_storage_bytes({'plan': plan, 'alpha': trained['model'].alpha})
                    storage = sum(memory.values())
                    del plan
                    if DEVICE.type == 'cuda':
                        torch.cuda.empty_cache()
                    if cold_process:
                        offline = g47_cold_offline('LGNN', name, M, q=q, K=K)
                    else:
                        offline = g47_wp2_lgnn_offline_rebuilds(name, domain, M, q, K)
                    for repeat, elapsed in enumerate(offline):
                        offline_rows.append({'domain': name, 'method': 'LGNN', 'M': M, 'q': q, 'K': K, 'run': repeat, 'A_s': elapsed, 'cold_process': cold_process})
                    row = g47_wp2_row(name, 'LGNN', 'GPU', M, err, np.median(offline), timing, storage, notes=f"q={q} K={K} requested; square self-term corrected; fit={trained['g47_fit_wall_note']}; cold_process_offline={cold_process}", q=q, K=K, subbatch=batch)
                    row.update({'storage_GPU_MiB': memory['GPU'] / 1024 ** 2, 'storage_CPU_MiB': memory['CPU'] / 1024 ** 2, 'single_query_latency_median_s': latency['b_median_s'], 'single_query_latency_q1_s': latency['b_q1_s'], 'single_query_latency_q3_s': latency['b_q3_s']})
                    rows.append(row)
                except (RuntimeError, MemoryError, torch.OutOfMemoryError) as exc:
                    rows.append({'domain': name, 'method': 'LGNN', 'device': 'GPU', 'M': M, 'q': q, 'K': K, 'status': 'failed', 'notes': str(exc).splitlines()[0]})
                if DEVICE.type == 'cuda':
                    torch.cuda.empty_cache()
            for Ns in G47_WP2_MFS_SOURCES:
                trials = g47_wp2_tune_b1(domain, M, Ns, tune['f'], tune['u'], mask)
                for item in trials:
                    tune_rows.append({'domain': name, 'M': M, 'N_s': Ns, **item})
                good = [t for t in trials if np.isfinite(t['E_mean_tune'])]
                chosen = min(good, key=lambda x: x['E_mean_tune'])['eta'] if good else None
                for eta in G47_WP2_ETA:
                    if not any((t['eta'] == eta and np.isfinite(t['E_mean_tune']) for t in trials)):
                        rows.append({'domain': name, 'method': 'B1 FFT+MFS', 'device': 'GPU', 'M': M, 'N_s': Ns, 'eta': eta, 'status': 'failed', 'notes': 'failed during tuning; see wp2_tuning.csv'})
                        continue
                    try:
                        offline = []
                        factor = None
                        plan = None
                        if cold_process:
                            offline = g47_cold_offline('B1', name, M, Ns=Ns, eta=eta)
                            factor = g47_mfs_factor(domain, Ns, eta)
                            plan = g47_mfs_grid_plan(domain, M, Ns, eta, factor)
                        else:
                            for repeat in range(G47_WP2_OFFLINE_REPEATS):
                                g47_sync()
                                t0 = time.perf_counter()
                                factor = g47_mfs_factor(domain, Ns, eta)
                                plan = g47_mfs_grid_plan(domain, M, Ns, eta, factor)
                                g47_sync()
                                offline.append(time.perf_counter() - t0)
                                if repeat + 1 < G47_WP2_OFFLINE_REPEATS:
                                    del plan, factor
                                    if DEVICE.type == 'cuda':
                                        torch.cuda.empty_cache()
                        for repeat, elapsed in enumerate(offline):
                            offline_rows.append({'domain': name, 'method': 'B1', 'M': M, 'N_s': Ns, 'eta': eta, 'run': repeat, 'A_s': elapsed, 'cold_process': cold_process})

                        def apply(cpu):
                            return g47_mfs_predict(cpu, plan, domain).cpu()
                        batch = g47_largest_batch(apply, sources, plan)
                        pred = apply(sources)
                        err = g47_wp2_error(pred, test['u'], mask)
                        timing = g47_batch_timing(apply, sources, f'wp2_{name}_M{M}_B1_N{Ns}_eta{eta}')
                        latency = g47_batch_timing(apply, sources[:1], f'wp2_{name}_M{M}_B1_N{Ns}_eta{eta}_single')
                        row = g47_wp2_row(name, 'B1 FFT+MFS', 'GPU', M, err, np.median(offline), timing, plan['storage_bytes'], notes=f"rank={factor['rank']}; condA={factor['cond_A']:.3e}; basis_stored={plan['basis_stored']}; tuned_eta={chosen}; cold_process_offline={cold_process}", N_s=Ns, eta=eta, subbatch=batch, headline_eligible=bool(eta == chosen))
                        row.update({'eta_locked_on_tune': chosen, 'basis_stored': plan['basis_stored'], 'storage_GPU_MiB': plan['storage_gpu_bytes'] / 1024 ** 2, 'storage_CPU_MiB': plan['storage_cpu_bytes'] / 1024 ** 2, 'basis_MiB': plan['basis_bytes'] / 1024 ** 2, 'single_query_latency_median_s': latency['b_median_s'], 'single_query_latency_q1_s': latency['b_q1_s'], 'single_query_latency_q3_s': latency['b_q3_s'], 'verification_status': b1_validation.get(name, 'not_run'), **plan['offline_phases']})
                        if eta == chosen:
                            row.update(g47_b1_phase_audit(sources, plan, domain, f'wp2_{name}_M{M}_B1_N{Ns}_eta{eta}'))
                        rows.append(row)
                        del plan, factor
                    except (RuntimeError, MemoryError, torch.OutOfMemoryError) as exc:
                        rows.append({'domain': name, 'method': 'B1 FFT+MFS', 'device': 'GPU', 'M': M, 'N_s': Ns, 'eta': eta, 'status': 'failed', 'notes': str(exc).splitlines()[0]})
                    if DEVICE.type == 'cuda':
                        torch.cuda.empty_cache()
            if run_b2:
                try:
                    if cold_process:
                        offline = g47_cold_offline('B2', name, M)
                        system = g47_b2_build(domain, M)
                    else:
                        offline = []
                        for repeat in range(G47_WP2_OFFLINE_REPEATS):
                            system = g47_b2_build(domain, M)
                            offline.append(system['assembly_time_s'] + system['factor_time_s'])
                            if repeat + 1 < G47_WP2_OFFLINE_REPEATS:
                                del system
                    for repeat, elapsed in enumerate(offline):
                        offline_rows.append({'domain': name, 'method': 'B2', 'M': M, 'run': repeat, 'A_s': elapsed, 'cold_process': cold_process})

                    def apply(cpu):
                        return g47_b2_predict(cpu, system)
                    pred = apply(sources)
                    err = g47_wp2_error(pred, test['u'], mask)
                    timing = g47_batch_timing(apply, sources, f'wp2_{name}_M{M}_B2', device='CPU')
                    rows.append(g47_wp2_row(name, 'B2 SW+LU CPU', 'CPU', M, err, np.median(offline), timing, system['storage_bytes'], notes=f"collapsed_rows={system['collapsed_rows']}; cold_process_offline={cold_process}", verification_status='passed' if 'B2' in verification and verification['B2'].loc[verification['B2'].domain == name, 'convergence_check_passed'].all() else 'not_passed_or_not_run', subbatch=G47_N_TEST))
                    del system
                except (RuntimeError, MemoryError) as exc:
                    rows.append({'domain': name, 'method': 'B2 SW+LU CPU', 'device': 'CPU', 'M': M, 'status': 'failed', 'notes': str(exc).splitlines()[0]})
            g47_save_csv('wp2.csv', rows)
            g47_save_csv('wp2_tuning.csv', tune_rows)
            g47_save_csv('wp2_offline_repeats.csv', offline_rows)
            g47_save_csv('wp2_cold_phase_records.csv', G47_OFFLINE_RECORDS)
    frame = g47_save_csv('wp2.csv', rows)
    g47_wp2_matched(frame)
    with plt.rc_context(g47_figure_style()) if plt is not None else nullcontext():
        figures = {name: g47_wp2_pareto(frame, name) for name in domains}
    g47_write_manifest()
    return (frame, pd.DataFrame(tune_rows), figures)

def main_section47_review(include_geofno=True, new_run=True):
    """Full WP1/WP2 experiment entry point; no earlier experiment reruns."""
    if new_run:
        g47_new_run()
    g47_assert_review_protocol()
    items = ['reciprocity', 'jump', 'pointload', 'dirichlet', 'conditioning']
    if include_geofno:
        items.append('geofno')
        print('[4.7] Full FP64 Geo-FNO: three independent early-stop and full-500 training runs per domain. This is intentionally a long experiment.')
    else:
        print('[4.7] PARTIAL RUN: Geo-FNO remains pending; not full WP1 completion.')
    items.append('timings')
    wp1 = run_section_471_wp1(tuple(items))
    wp2 = run_section_472_wp2(domains=G47_WP2_DOMAINS, grids=G47_WP2_GRIDS)
    return {'WP1': wp1, 'WP2': wp2, 'output_directory': str(G47_OUT)}
