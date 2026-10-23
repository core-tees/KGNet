if torch is None:
    raise RuntimeError('This Section 4 notebook now requires PyTorch. Install torch before running the experiments.')
try:
    import pyamg
    from scipy.sparse import lil_matrix
except Exception:
    pyamg = None
    lil_matrix = None
"Exact source-density rearrangement for the notebook's 2D LGNN images.\n\nThe definitions are embedded in the notebook by migrate_lgnn_merged_fft.py.\nOne forward real FFT and one inverse real FFT are used per query. No image\ncoefficient or quadrature weight is fitted or changed here.\n"
import math
import numpy as np
import torch

def _merged_available_bytes(device):
    if device.type == 'cuda':
        return int(torch.cuda.mem_get_info(device)[0])
    import psutil
    return int(psutil.virtual_memory().available)

def _merged_image_map(plan, first, last):
    m = plan['image_cells'][first:last]
    rx, ry = (plan['source_cell_x'], plan['source_cell_y'])
    if plan['aligned']:
        n = plan['M'] // plan['q']
        ix = (m[:, 0, None] + plan['K']) * n + torch.where((m[:, 0, None] - rx) % 2 == 0, plan['local_x'], n - 1 - plan['local_x'])
        iy = (m[:, 1, None] + plan['K']) * n + torch.where((m[:, 1, None] - ry) % 2 == 0, plan['local_y'], n - 1 - plan['local_y'])
    else:
        cell_step = plan['fine_cell_step']
        ix = torch.where((m[:, 0, None] - rx) % 2 == 0, (m[:, 0, None] - rx) * cell_step + plan['true_x'], (m[:, 0, None] + 1 + rx) * cell_step - plan['true_x']) + plan['shift']
        iy = torch.where((m[:, 1, None] - ry) % 2 == 0, (m[:, 1, None] - ry) * cell_step + plan['true_y'], (m[:, 1, None] + 1 + ry) * cell_step - plan['true_y']) + plan['shift']
    destination = iy * plan['pad'] + ix
    if plan['alpha_mode'] == 'cellwise':
        weights = plan['image_alpha'][ry, rx, first:last].T.contiguous()
    else:
        weights = plan['image_alpha'][first:last, None].expand_as(destination)
    return (destination, weights)

def build_merged_image_fft_plan(model, domain, M, dtype=None, device=None, self_scheme='disk', memory_fraction=0.65, mapping_cache_bytes=96 * 1024 ** 2, image_chunk=8):
    """Include ALL existing image cells, including safe nonconvex complements.

    Non-aligned partitions use an exact rational fine lattice, not interpolation.
    Its increased memory is checked before allocation. Large mappings are made
    in image chunks; the source density itself is assembled before ONE FFT.
    """
    M, q, K = (int(M), int(model.q), int(model.K))
    if M <= 0 or q <= 0 or K < 0:
        raise ValueError('M, q must be positive and K nonnegative.')
    device = torch.device(model.alpha.device if device is None else device)
    dtype = model.alpha.dtype if dtype is None else dtype
    if dtype not in (torch.float64, torch.float32):
        raise TypeError('A real floating-point FFT dtype is required.')
    itemsize = 8 if dtype == torch.float64 else 4
    aligned = M % q == 0
    if aligned:
        stride, shift, fine_side = (1, K * (M // q), M)
        first_true = shift
    else:
        fine_side = 2 * math.lcm(M, q)
        stride, shift = (fine_side // M, K * (fine_side // q))
        first_true = shift + stride // 2
    pad = 2 * (fine_side + shift)
    real_bytes = pad * pad * itemsize
    complex_bytes = pad * (pad // 2 + 1) * 2 * itemsize
    images_np = np.asarray(exterior_m_list(q, K, domain=domain), dtype=np.int64).reshape(-1, 2)
    J = len(images_np)
    mapping_size = J * M * M * (8 + itemsize)
    cache_mapping = mapping_size <= int(mapping_cache_bytes)
    map_bytes = mapping_size if cache_mapping else 0
    chunk = min(max(1, int(image_chunk)), max(1, J))
    map_workspace = chunk * M * M * (48 + 2 * itemsize)
    map_workspace += (J if cache_mapping else chunk) * M * M * itemsize
    per_query = 3 * real_bytes + 4 * complex_bytes + map_workspace
    persistent = complex_bytes + map_bytes + M * M * 64 + model.alpha.numel() * itemsize
    available = _merged_available_bytes(device)
    budget = int(float(memory_fraction) * available)
    estimate = persistent + per_query
    if estimate > budget:
        raise MemoryError(f'All-image LGNN FFT: M={M}, q={q}, K={K}, extended grid={pad}x{pad}, estimated peak={estimate / 1024 ** 3:.2f} GiB, budget={budget / 1024 ** 3:.2f} GiB. The exact one-convolution path cannot fit. No parity fallback, coefficient truncation, or grid reduction was performed.')
    alpha = model.alpha.to(device=device, dtype=dtype)
    offset = 1 if model.use_a0 else 0
    image_alpha = alpha[offset:]
    if model.alpha_mode == 'cellwise':
        image_alpha = image_alpha.reshape(q, q, J)
    yy, xx = torch.meshgrid(torch.arange(M, device=device), torch.arange(M, device=device), indexing='ij')
    rx = ((2 * xx + 1) * q // (2 * M)).reshape(-1)
    ry = ((2 * yy + 1) * q // (2 * M)).reshape(-1)
    _, _, _, mask, _ = cell_centered_grid(domain, M)
    mask_flat = torch.as_tensor(mask, device=device).reshape(-1)
    plan = {'backend': 'all-images-merged-v1', 'M': M, 'q': q, 'K': K, 'pad': pad, 'shift': shift, 'aligned': aligned, 'stride': stride, 'first_true': first_true, 'fine_cell_step': fine_side // q, 'true_x': ((2 * xx + 1) * (math.lcm(M, q) // M)).reshape(-1), 'true_y': ((2 * yy + 1) * (math.lcm(M, q) // M)).reshape(-1), 'source_cell_x': rx, 'source_cell_y': ry, 'local_x': (xx % max(1, M // q)).reshape(-1), 'local_y': (yy % max(1, M // q)).reshape(-1), 'image_cells': torch.as_tensor(images_np, device=device), 'image_alpha': image_alpha, 'alpha_mode': model.alpha_mode, 'a0': alpha[0] if model.use_a0 else alpha.new_zeros(()), 'domain_mask': torch.as_tensor(mask, device=device, dtype=dtype), 'area': float(np.prod(domain.L)) / M ** 2, 'real_dtype': dtype, 'complex_dtype': torch.complex128 if dtype == torch.float64 else torch.complex64, 'device': device, 'image_chunk': chunk, 'mapping_cached': cache_mapping, 'estimated_kernel_bytes': complex_bytes, 'estimated_peak_bytes': estimate, 'estimated_persistent_bytes': persistent, 'max_sample_batch': max(1, min(8, (budget - persistent) // per_query)), 'active_cell_count': int(torch.unique(ry[mask_flat] * q + rx[mask_flat]).numel()), 'frequency_width': pad // 2 + 1, 'transform': 'single-rfft2/irfft2', 'parity_fft_mode': 'all-images-merged-single-rfft2', 'kernel_cell_batch': chunk, 'coefficient_solver': str(getattr(model, 'solver_backend', '')), 'freespace_self_scheme': self_scheme}
    del yy, xx
    axis = torch.arange(pad, device=device, dtype=dtype)
    lag = torch.where(axis < pad // 2, axis, axis - pad)
    dx, dy = (float(domain.L[0]) / fine_side, float(domain.L[1]) / fine_side)
    radius2 = (lag[:, None] * dy) ** 2 + (lag[None, :] * dx) ** 2
    kernel = -torch.log(radius2.clamp_min(1e-28)) / (4 * math.pi)
    physical_dx, physical_dy = (float(domain.L[0]) / M, float(domain.L[1]) / M)
    if self_scheme == 'disk':
        self_value = -(math.log(math.sqrt(physical_dx * physical_dy / math.pi)) - 0.5) / (2 * math.pi)
    elif self_scheme == 'square':
        if not math.isclose(physical_dx, physical_dy, rel_tol=1e-12):
            raise ValueError('The square-cell self average requires equal physical side lengths.')
        self_value = -(math.log(physical_dx) + math.pi / 4 - 1.5 - 0.5 * math.log(2)) / (2 * math.pi)
    else:
        raise ValueError(f'Unknown self-cell convention: {self_scheme}')
    kernel[0, 0] = self_value
    plan['self_value'] = self_value
    plan['kernel_hat'] = torch.fft.rfft2(kernel)
    del kernel, radius2, axis, lag
    if cache_mapping:
        destination = torch.empty((J, M * M), device=device, dtype=torch.int64)
        weights = torch.empty((J, M * M), device=device, dtype=dtype)
        for j0 in range(0, J, chunk):
            dest, value = _merged_image_map(plan, j0, min(j0 + chunk, J))
            destination[j0:j0 + chunk] = dest
            weights[j0:j0 + chunk] = value
        plan['destination'], plan['weights'] = (destination, weights)
    return plan

@torch.inference_mode()
def apply_merged_image_fft_batch(model, domain, source_batch, plan, sample_batch=8):
    if plan.get('backend') != 'all-images-merged-v1':
        raise ValueError('Reload the updated FFT definitions and rebuild the old cached plan.')
    source = torch.as_tensor(source_batch, device=plan['device'], dtype=plan['real_dtype'])
    if source.ndim == 2:
        source = source[None]
    M, pad = (plan['M'], plan['pad'])
    if source.ndim != 3 or tuple(source.shape[-2:]) != (M, M):
        raise ValueError('Expected source_batch with shape (batch, M, M).')
    batch_size = max(1, min(int(sample_batch), int(plan['max_sample_batch'])))
    sl = slice(plan['first_true'], plan['first_true'] + M * plan['stride'], plan['stride'])
    outputs = []
    J = len(plan['image_cells'])
    for b0 in range(0, len(source), batch_size):
        f = source[b0:b0 + batch_size] * plan['domain_mask']
        rho = f.new_zeros((len(f), pad, pad))
        rho[:, sl, sl] = f
        flat = f.reshape(len(f), -1)
        step = J if plan['mapping_cached'] else plan['image_chunk']
        for j0 in range(0, J, max(1, step)):
            j1 = min(j0 + step, J)
            if plan['mapping_cached']:
                dest, weight = (plan['destination'][j0:j1], plan['weights'][j0:j1])
            else:
                dest, weight = _merged_image_map(plan, j0, j1)
            charge = (flat[:, None] * weight[None]).reshape(len(f), -1)
            rho.reshape(len(f), -1).scatter_add_(1, dest.reshape(1, -1).expand(len(f), -1), charge)
            del charge
        spectrum = torch.fft.rfft2(rho)
        spectrum.mul_(plan['kernel_hat'])
        potential = torch.fft.irfft2(spectrum, s=(pad, pad))
        u = potential[:, sl, sl].contiguous() * plan['area']
        u += plan['a0'] * f.sum((-2, -1))[:, None, None] * plan['area']
        outputs.append(u)
        del rho, spectrum, potential
    return torch.cat(outputs)

def rel_l2_np(u, v, mask=None):
    u_np = npack(u)
    v_np = npack(v)
    if mask is None:
        mask_np = np.ones_like(v_np, dtype=bool)
    else:
        mask_np = npack(mask).astype(bool)
    valid = mask_np & np.isfinite(u_np) & np.isfinite(v_np)
    diff = u_np[valid] - v_np[valid]
    ref = v_np[valid]
    den = np.linalg.norm(ref.ravel())
    if den == 0 or diff.size == 0:
        return np.nan
    return np.linalg.norm(diff.ravel()) / den

def phi_laplace_torch(r):
    return -1.0 / (2.0 * math.pi) * torch.log(torch.clamp(r, min=1e-14))

def pairwise_phi_torch(points_hat, images_hat, domain, chunk_terms=2048):
    pts = tpack(points_hat)
    imgs = tpack(images_hat)
    Ldiag = tpack(domain.L).view(1, 1, 2)
    out = torch.empty((pts.shape[0], imgs.shape[0]), device=pts.device, dtype=pts.dtype)
    for j0 in range(0, imgs.shape[0], chunk_terms):
        j1 = min(j0 + chunk_terms, imgs.shape[0])
        diff_phys = (pts[:, None, :] - imgs[None, j0:j1, :]) * Ldiag
        r = torch.linalg.norm(diff_phys, dim=-1)
        out[:, j0:j1] = phi_laplace_torch(r)
    return out

def source_free_phi_torch(boundary_hat, sources_hat, domain):
    b = tpack(boundary_hat)
    s = tpack(sources_hat)
    Ldiag = tpack(domain.L).view(1, 1, 2)
    diff_phys = (b[None, :, :] - s[:, None, :]) * Ldiag
    r = torch.linalg.norm(diff_phys, dim=-1)
    return phi_laplace_torch(r)

def source_cell_indices(domain, sources_phys, q):
    sources_hat = domain.normalize(sources_phys)
    cells = np.floor(float(q) * sources_hat).astype(np.int64)
    return np.clip(cells, 0, int(q) - 1)

def raw_matrix_spectrum_diagnostics(matrix, relative_tolerance=RANK_TOL):
    """Section-3 numerical rank of the untransformed image-trace matrix."""
    matrix = tpack(matrix)
    if matrix.ndim != 2:
        raise ValueError('The raw image-trace matrix must be two-dimensional.')
    if matrix.numel() == 0 or min(matrix.shape) == 0:
        return {'rank': 0, 'eff_cond': math.inf, 'sigma_max': np.nan, 'sigma_min_kept': np.nan}
    R = torch.linalg.qr(matrix, mode='reduced').R
    singular = torch.linalg.svdvals(R)
    if singular.numel() == 0 or not bool(singular[0] > 0.0):
        return {'rank': 0, 'eff_cond': math.inf, 'sigma_max': 0.0, 'sigma_min_kept': np.nan}
    keep = singular > float(relative_tolerance) * singular[0]
    kept = singular[keep]
    rank = int(kept.numel())
    condition = float((kept[0] / kept[-1]).detach().cpu()) if rank else math.inf
    return {'rank': rank, 'eff_cond': condition, 'sigma_max': float(singular[0].detach().cpu()), 'sigma_min_kept': float(kept[-1].detach().cpu()) if rank else np.nan}

def build_cell_basis_rhs_torch(sources_phys, boundary_phys, domain, q, K, r_cell, image_chunk=GPU_IMAGE_CHUNK):
    """Build one occupied source-cell block directly on DEVICE."""
    sources_hat = domain.normalize(sources_phys)
    boundary_hat = domain.normalize(boundary_phys)
    sources_t = tpack(sources_hat)
    boundary_t = tpack(boundary_hat)
    Ldiag = tpack(domain.L).view(1, 1, 1, 2)
    images_t, _ = partitioned_cell_images_hat_batch(sources_hat, q, K, r_cell, domain=domain)
    ns, nb, n_img = (sources_t.shape[0], boundary_t.shape[0], images_t.shape[1])
    B = torch.empty((ns * nb, n_img), device=DEVICE, dtype=DTYPE)
    y = -source_free_phi_torch(boundary_hat, sources_hat, domain).reshape(ns * nb, 1)
    for j0 in range(0, n_img, int(image_chunk)):
        j1 = min(j0 + int(image_chunk), n_img)
        diff = boundary_t.view(1, nb, 1, 2) - images_t[:, None, j0:j1, :]
        rphys = torch.linalg.norm(diff * Ldiag, dim=-1)
        B[:, j0:j1] = phi_laplace_torch(rphys).reshape(ns * nb, j1 - j0)
    return (B, y)

def qr_svd_multi_rhs(B, rhs, rcond=GPU_BLOCK_RCOND, column_normalize=True):
    """All-GPU rank-revealing least squares via QR reduction and SVD(R).

    Supports one matrix [m,n] or a micro-batch [c,m,n].  Singular values of
    the normalized tall matrix and its triangular R factor are identical.
    """
    single = B.ndim == 2
    if single:
        B = B.unsqueeze(0)
        rhs = rhs.unsqueeze(0) if rhs.ndim == 2 else rhs
    if rhs.ndim != 3:
        raise ValueError('rhs must have shape [m,k] or [batch,m,k].')
    if B.shape[-2] < B.shape[-1]:
        raise ValueError('QR-SVD requires a tall or square matrix.')
    if column_normalize:
        col_norm = torch.linalg.norm(B, dim=-2)
        col_safe = torch.where(col_norm > 0.0, col_norm, torch.ones_like(col_norm))
        B_scaled = B / col_safe.unsqueeze(-2)
    else:
        col_safe = torch.ones(B.shape[:-2] + (B.shape[-1],), device=B.device, dtype=B.dtype)
        B_scaled = B
    householder, tau = torch.geqrf(B_scaled)
    n_cols = B_scaled.shape[-1]
    R = torch.triu(householder[..., :n_cols, :])
    qt_rhs = torch.ormqr(householder, tau, rhs, left=True, transpose=True)[..., :n_cols, :]
    U, singular, Vh = torch.linalg.svd(R, full_matrices=False)
    threshold = float(rcond) * singular[..., :1]
    keep = singular > threshold
    inv_s = torch.where(keep, torch.reciprocal(torch.clamp(singular, min=1e-300)), torch.zeros_like(singular))
    projected = U.transpose(-2, -1) @ qt_rhs
    z = Vh.transpose(-2, -1) @ (projected * inv_s.unsqueeze(-1))
    x = z / col_safe.unsqueeze(-1)
    residual = B @ x - rhs
    rank = keep.sum(dim=-1)
    smallest = torch.where(keep, singular, torch.full_like(singular, torch.inf)).amin(dim=-1)
    eff_cond = torch.where(rank > 0, singular[..., 0] / smallest, torch.full_like(smallest, torch.inf))
    if single:
        return (x[0], rank[0], eff_cond[0], residual[0])
    return (x, rank, eff_cond, residual)

def truncated_svd_multi_rhs(B, rhs, rcond=GPU_BLOCK_RCOND):
    """Rank-revealing GPU least squares for several right-hand sides."""
    if B.numel() == 0:
        x = torch.zeros((B.shape[1], rhs.shape[1]), device=B.device, dtype=B.dtype)
        return (x, 0, np.inf, -rhs)
    U, singular, Vh = torch.linalg.svd(B, full_matrices=False)
    if singular.numel() == 0 or float(singular[0].detach().cpu()) == 0.0:
        x = torch.zeros((B.shape[1], rhs.shape[1]), device=B.device, dtype=B.dtype)
        return (x, 0, np.inf, -rhs)
    keep = singular > float(rcond) * singular[0]
    rank = int(torch.count_nonzero(keep).item())
    if rank == 0:
        x = torch.zeros((B.shape[1], rhs.shape[1]), device=B.device, dtype=B.dtype)
        return (x, 0, np.inf, -rhs)
    U_r = U[:, keep]
    S_r = singular[keep]
    Vh_r = Vh[keep, :]
    projected = U_r.transpose(0, 1) @ rhs
    x = Vh_r.transpose(0, 1) @ (projected / S_r[:, None])
    residual = B @ x - rhs
    eff_cond = float((S_r[0] / S_r[-1]).detach().cpu())
    return (x, rank, eff_cond, residual)

def build_cell_basis_rhs_batch_torch(sources_phys_batch, boundary_phys, domain, q, K, r_cells, image_chunk=GPU_IMAGE_CHUNK):
    """Build several independent source-cell matrices in one GPU operation."""
    sources_phys_t = tpack(sources_phys_batch)
    if sources_phys_t.ndim != 3:
        raise ValueError('sources_phys_batch must have shape [cells,sources,2].')
    r_t = torch.as_tensor(r_cells, device=DEVICE, dtype=torch.long).reshape(-1, 2)
    bbox = tpack(domain.bbox_min).view(1, 1, 2)
    L = tpack(domain.L).view(1, 1, 2)
    sources_hat = (sources_phys_t - bbox) / L
    boundary_hat = (tpack(boundary_phys) - tpack(domain.bbox_min)) / tpack(domain.L)
    source_r = torch.clamp(torch.floor(float(q) * sources_hat).to(torch.long), 0, int(q) - 1)
    if not bool(torch.all(source_r == r_t[:, None, :])):
        raise RuntimeError('A micro-batch contains a source assigned to the wrong q-cell.')
    lattice = lattice_metadata_qK(q, K, dim=2, device=DEVICE, domain=domain)
    m = lattice['m']
    theta = float(q) * sources_hat - r_t[:, None, :].to(DTYPE)
    even = torch.remainder(m[None, :, :] - r_t[:, None, :], 2) == 0
    images = torch.where(even[:, None, :, :], m[None, None, :, :].to(DTYPE) + theta[:, :, None, :], m[None, None, :, :].to(DTYPE) + 1.0 - theta[:, :, None, :]) / float(q)
    n_cells, n_sources, n_images = images.shape[:3]
    n_boundary = boundary_hat.shape[0]
    B = torch.empty((n_cells, n_sources * n_boundary, n_images), device=DEVICE, dtype=DTYPE)
    L4 = tpack(domain.L).view(1, 1, 1, 1, 2)
    for j0 in range(0, n_images, int(image_chunk)):
        j1 = min(j0 + int(image_chunk), n_images)
        diff = boundary_hat.view(1, 1, n_boundary, 1, 2) - images[:, :, None, j0:j1, :]
        rphys = torch.linalg.norm(diff * L4, dim=-1)
        B[..., j0:j1] = phi_laplace_torch(rphys).reshape(n_cells, n_sources * n_boundary, j1 - j0)
    source_diff = (boundary_hat.view(1, 1, n_boundary, 2) - sources_hat[:, :, None, :]) * tpack(domain.L).view(1, 1, 1, 2)
    y = -phi_laplace_torch(torch.linalg.norm(source_diff, dim=-1)).reshape(n_cells, n_sources * n_boundary, 1)
    return (B, y)

def iter_cell_basis_rhs_blocks_torch(sources_phys_cell, boundary_phys, domain, q, K, r_cell, image_chunk=GPU_IMAGE_CHUNK, source_chunk=None, boundary_chunk=GPU_STREAM_BOUNDARY_CHUNK):
    """Yield bounded row blocks of one source-cell least-squares system.

    The full matrix has (N_source_cell * N_boundary) rows.  Only a
    source_chunk x boundary_chunk x N_qK block is materialized on the GPU.
    """
    sources_hat = tpack(domain.normalize(sources_phys_cell))
    boundary_hat = tpack(domain.normalize(boundary_phys))
    r_t = torch.as_tensor(r_cell, device=DEVICE, dtype=torch.long).reshape(1, 2)
    source_r = torch.clamp(torch.floor(float(q) * sources_hat).to(torch.long), 0, int(q) - 1)
    if not bool(torch.all(source_r == r_t)):
        raise RuntimeError('Streaming source block contains a source in the wrong q-cell.')
    lattice = lattice_metadata_qK(q, K, dim=2, device=DEVICE, domain=domain)
    m = lattice['m']
    n_images = int(m.shape[0])
    n_boundary = int(boundary_hat.shape[0])
    boundary_chunk = max(1, min(int(boundary_chunk), n_boundary))
    if source_chunk is None:
        source_chunk = GPU_STREAM_SOURCE_CHUNK_MAX
        if DEVICE.type == 'cuda':
            free_bytes, _ = torch.cuda.mem_get_info(DEVICE)
            b = boundary_chunk
            j = min(int(image_chunk), n_images)
            bytes_per_source = DTYPE.itemsize * b * (n_images + 4 * j + 8)
            safe_bytes = max(64 * 1024 ** 2, int(GPU_STREAM_MEMORY_FRACTION * free_bytes))
            source_chunk = min(int(source_chunk), max(1, int(safe_bytes // max(bytes_per_source, 1))))
    source_chunk = max(1, min(int(source_chunk), int(sources_hat.shape[0])))
    L = tpack(domain.L).view(1, 1, 1, 2)
    even = torch.remainder(m - r_t, 2) == 0
    for s0 in range(0, int(sources_hat.shape[0]), source_chunk):
        s1 = min(s0 + source_chunk, int(sources_hat.shape[0]))
        source_block = sources_hat[s0:s1]
        theta = float(q) * source_block - r_t.to(DTYPE)
        images = torch.where(even[None, :, :], m[None, :, :].to(DTYPE) + theta[:, None, :], m[None, :, :].to(DTYPE) + 1.0 - theta[:, None, :]) / float(q)
        for b0 in range(0, n_boundary, boundary_chunk):
            b1 = min(b0 + boundary_chunk, n_boundary)
            boundary_block = boundary_hat[b0:b1]
            ns = int(source_block.shape[0])
            nb = int(boundary_block.shape[0])
            B = torch.empty((ns * nb, n_images), device=DEVICE, dtype=DTYPE)
            for j0 in range(0, n_images, int(image_chunk)):
                j1 = min(j0 + int(image_chunk), n_images)
                diff = boundary_block.view(1, nb, 1, 2) - images[:, None, j0:j1, :]
                rphys = torch.linalg.norm(diff * L, dim=-1)
                B[:, j0:j1] = phi_laplace_torch(rphys).reshape(ns * nb, j1 - j0)
            source_diff = (boundary_block.view(1, nb, 2) - source_block[:, None, :]) * tpack(domain.L).view(1, 1, 2)
            y = -phi_laplace_torch(torch.linalg.norm(source_diff, dim=-1)).reshape(ns * nb, 1)
            yield (B, y)

def _symmetric_psd_roundoff_cleanup(matrix):
    matrix = 0.5 * (matrix + matrix.transpose(-2, -1))
    diagonal = torch.diagonal(matrix)
    correction = torch.clamp(-diagonal, min=0.0)
    if bool(torch.any(correction > 0.0)):
        matrix = matrix + torch.diag(correction)
    return matrix

def _streaming_qr_update(R, compressed_rhs, orthogonal_gram, B, rhs):
    """Append a row block to a tall-skinny QR reduction."""
    if R is None:
        stacked_B = B
        stacked_rhs = rhs
    else:
        stacked_B = torch.cat([R, B], dim=0)
        stacked_rhs = torch.cat([compressed_rhs, rhs], dim=0)
    n_columns = int(stacked_B.shape[1])
    if int(stacked_B.shape[0]) < n_columns:
        return (stacked_B, stacked_rhs, orthogonal_gram)
    householder, tau = torch.geqrf(stacked_B)
    R_new = torch.triu(householder[:n_columns, :])
    qt_rhs = torch.ormqr(householder, tau, stacked_rhs, left=True, transpose=True)
    compressed_new = qt_rhs[:n_columns, :]
    discarded_coordinates = qt_rhs[n_columns:, :]
    discarded = discarded_coordinates.transpose(0, 1) @ discarded_coordinates
    orthogonal_gram = _symmetric_psd_roundoff_cleanup(orthogonal_gram + discarded)
    return (R_new, compressed_new, orthogonal_gram)

def stream_cell_qr_svd(sources_phys_cell, boundary_phys, domain, q, K, r_cell, rcond=GPU_BLOCK_RCOND, image_chunk=GPU_IMAGE_CHUNK):
    """Column-normalized truncated QR-SVD without storing the tall matrix.

    Successive row blocks are compressed to an N_qK x N_qK R factor.  Since
    B = Q R, column norms and singular values of the normalized full matrix
    are obtained from R without forming B^T B and without squaring the
    condition number.
    """
    n_images = count_images_qK(q, K, domain=domain)
    R = None
    compressed_rhs = None
    orthogonal_gram = torch.zeros((2, 2), device=DEVICE, dtype=DTYPE)
    rhs_norm2 = torch.zeros((), device=DEVICE, dtype=DTYPE)
    solve_events = []
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    total_start = time.perf_counter()
    for B, y in iter_cell_basis_rhs_blocks_torch(sources_phys_cell, boundary_phys, domain, q, K, r_cell, image_chunk=image_chunk):
        rhs = torch.cat([y, torch.ones_like(y)], dim=1)
        rhs_norm2 += torch.sum(y * y)
        if DEVICE.type == 'cuda':
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        else:
            solve_start = time.perf_counter()
        R, compressed_rhs, orthogonal_gram = _streaming_qr_update(R, compressed_rhs, orthogonal_gram, B, rhs)
        if DEVICE.type == 'cuda':
            end.record()
            solve_events.append((start, end))
        else:
            solve_events.append(time.perf_counter() - solve_start)
        del B, y, rhs
    if R is None:
        raise RuntimeError('Streaming QR received no collocation rows.')
    column_norm = torch.linalg.norm(R, dim=0)
    column_safe = torch.where(column_norm > 0.0, column_norm, torch.ones_like(column_norm))
    R_scaled = R / column_safe.view(1, -1)
    U, singular, Vh = torch.linalg.svd(R_scaled, full_matrices=False)
    if singular.numel() == 0 or float(singular[0].detach().cpu()) == 0.0:
        keep = torch.zeros_like(singular, dtype=torch.bool)
    else:
        keep = singular > float(rcond) * singular[0]
    inverse = torch.where(keep, torch.reciprocal(torch.clamp(singular, min=1e-300)), torch.zeros_like(singular))
    scaled_coef = Vh.transpose(0, 1) @ (U.transpose(0, 1) @ compressed_rhs * inverse.view(-1, 1))
    coef = scaled_coef / column_safe.view(-1, 1)
    compressed_residual = R @ coef - compressed_rhs
    residual_gram = _symmetric_psd_roundoff_cleanup(orthogonal_gram + compressed_residual.transpose(0, 1) @ compressed_residual)
    rank = int(torch.sum(keep).detach().cpu())
    if rank:
        kept = singular[keep]
        eff_cond = float((kept[0] / kept[-1]).detach().cpu())
    else:
        eff_cond = math.inf
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
        total_time = time.perf_counter() - total_start
        solve_time = sum((start.elapsed_time(end) for start, end in solve_events)) / 1000.0
    else:
        total_time = time.perf_counter() - total_start
        solve_time = float(sum(solve_events))
    build_time = max(0.0, total_time - solve_time)
    return (coef, rank, eff_cond, residual_gram, rhs_norm2, build_time, solve_time)
_BOX_TRACE_BASIS_CACHE = {}

def _box_arnoldi_real_krylov(coordinate, order):
    """Arnoldi-QR basis for [1,t,...,t^order] without forming powers."""
    coordinate = coordinate.reshape(-1)
    count = int(coordinate.numel())
    order = int(min(order, count - 1))
    Q = torch.empty((count, order + 1), device=coordinate.device, dtype=coordinate.dtype)
    Q[:, 0] = 1.0 / math.sqrt(count)
    for degree in range(order):
        candidate = coordinate * Q[:, degree]
        block = Q[:, :degree + 1]
        for _ in range(2):
            projection = block.transpose(0, 1) @ candidate
            candidate = candidate - block @ projection
        beta = torch.linalg.norm(candidate)
        if float(beta.detach().cpu()) <= 1e-28:
            return Q[:, :degree + 1]
        Q[:, degree + 1] = candidate / beta
    return Q

def _box_arnoldi_complex_trace_basis(domain, boundary, order):
    """Real trace basis generated from complex Arnoldi in box coordinates."""
    boundary_hat = domain.normalize(boundary)
    z_np = 2.0 * boundary_hat[:, 0] - 1.0 + 1j * (2.0 * boundary_hat[:, 1] - 1.0)
    z = torch.complex(tpack(z_np.real), tpack(z_np.imag))
    count = int(z.numel())
    order = int(min(order, max(0, (count - 1) // 2)))
    Qc = torch.empty((count, order + 1), device=DEVICE, dtype=torch.complex128)
    Qc[:, 0] = 1.0 / math.sqrt(count)
    for degree in range(order):
        candidate = z * Qc[:, degree]
        block = Qc[:, :degree + 1]
        for _ in range(2):
            projection = block.conj().transpose(0, 1) @ candidate
            candidate = candidate - block @ projection
        beta = torch.linalg.norm(candidate)
        if float(beta.detach().cpu()) <= 1e-28:
            Qc = Qc[:, :degree + 1]
            break
        Qc[:, degree + 1] = candidate / beta
    candidates = [Qc[:, :1].real]
    if Qc.shape[1] > 1:
        scale = math.sqrt(2.0)
        candidates.extend([scale * Qc[:, 1:].real, scale * Qc[:, 1:].imag])
    real_candidates = torch.cat(candidates, dim=1).to(DTYPE)
    Q, R = torch.linalg.qr(real_candidates, mode='reduced')
    diagonal = torch.abs(torch.diagonal(R))
    if diagonal.numel():
        tolerance = torch.finfo(DTYPE).eps * max(real_candidates.shape) * diagonal[0]
        Q = Q[:, diagonal > tolerance]
    return Q

def _box_side_trace_basis(domain, boundary, n_columns):
    """Four independent side-Arnoldi blocks for a square physical boundary."""
    boundary_hat = domain.normalize(boundary)
    side_distance = np.column_stack([np.abs(boundary_hat[:, 1]), np.abs(boundary_hat[:, 0] - 1.0), np.abs(boundary_hat[:, 1] - 1.0), np.abs(boundary_hat[:, 0])])
    side_ids = np.argmin(side_distance, axis=1)
    minimum_count = min((int(np.count_nonzero(side_ids == side)) for side in range(4)))
    target_per_side = int(math.ceil(float(n_columns) / 4.0))
    order = min(minimum_count - 1, BOX_MFS_ARNOLDI_MAX_ORDER, max(BOX_MFS_ARNOLDI_MIN_ORDER, target_per_side - 1 + BOX_MFS_ARNOLDI_OVERSAMPLE))
    Q = torch.zeros((len(boundary), 4 * (order + 1)), device=DEVICE, dtype=DTYPE)
    for side in range(4):
        indices = np.flatnonzero(side_ids == side)
        coordinate = 2.0 * boundary_hat[indices, 0] - 1.0 if side in (0, 2) else 2.0 * boundary_hat[indices, 1] - 1.0
        Q_side = _box_arnoldi_real_krylov(tpack(coordinate), order)
        rows = torch.as_tensor(indices, device=DEVICE, dtype=torch.long)
        column0 = side * (order + 1)
        Q[rows, column0:column0 + Q_side.shape[1]] = Q_side
    nonzero = torch.linalg.norm(Q, dim=0) > 0.0
    return (Q[:, nonzero], order)

def box_trace_arnoldi_basis(domain, boundary, n_columns):
    """Cached box-scaled Arnoldi trace basis independent of source locations."""
    boundary = np.asarray(boundary, dtype=np.float64)
    key = (domain.name, len(boundary), int(n_columns), float(boundary[0, 0]), float(boundary[0, 1]), float(boundary[-1, 0]), float(boundary[-1, 1]))
    cached = _BOX_TRACE_BASIS_CACHE.get(key)
    if cached is not None:
        return cached
    if domain.name == 'square':
        Q, order = _box_side_trace_basis(domain, boundary, int(n_columns))
        basis_kind = 'four-side-arnoldi'
    else:
        order = min(BOX_MFS_ARNOLDI_MAX_ORDER, max(BOX_MFS_ARNOLDI_MIN_ORDER, int(math.ceil(max(0, int(n_columns) - 1) / 2.0)) + BOX_MFS_ARNOLDI_OVERSAMPLE))
        Q = _box_arnoldi_complex_trace_basis(domain, boundary, order)
        basis_kind = 'box-complex-arnoldi'
    result = {'Q': Q, 'order': int(order), 'basis_kind': basis_kind}
    _BOX_TRACE_BASIS_CACHE[key] = result
    return result

def _box_project_source_rows(matrix, rhs, Q, n_boundary):
    """Apply I_source kron Q^T without forming the Kronecker product."""
    if matrix.ndim != 2 or rhs.ndim != 2:
        raise ValueError('matrix and rhs must be two-dimensional tensors.')
    if matrix.shape[0] % int(n_boundary):
        raise ValueError('The row count is not a multiple of the boundary size.')
    n_sources = matrix.shape[0] // int(n_boundary)
    matrix_blocks = matrix.reshape(n_sources, int(n_boundary), matrix.shape[1])
    rhs_blocks = rhs.reshape(n_sources, int(n_boundary), rhs.shape[1])
    projected_matrix = torch.einsum('bh,sbn->shn', Q, matrix_blocks).reshape(n_sources * Q.shape[1], matrix.shape[1])
    projected_rhs = torch.einsum('bh,sbk->shk', Q, rhs_blocks).reshape(n_sources * Q.shape[1], rhs.shape[1])
    reconstructed = torch.einsum('bh,shn->sbn', Q, projected_matrix.reshape(n_sources, Q.shape[1], matrix.shape[1]))
    gap = torch.linalg.norm(reconstructed - matrix_blocks) / torch.clamp(torch.linalg.norm(matrix_blocks), min=1e-300)
    return (projected_matrix, projected_rhs, gap)

def _box_truncated_svd_solve(matrix, rhs, rcond):
    """SVD solve and the explicit MFS basis transform T=V_r Sigma_r^{-1}."""
    U, singular, Vh = torch.linalg.svd(matrix, full_matrices=False)
    if singular.numel() == 0 or not bool(singular[0] > 0.0):
        coefficient = torch.zeros((matrix.shape[1], rhs.shape[1]), device=matrix.device, dtype=matrix.dtype)
        return (coefficient, 0, math.inf, None, None, singular)
    keep = singular > float(rcond) * singular[0]
    rank = int(torch.count_nonzero(keep).detach().cpu())
    if rank == 0:
        coefficient = torch.zeros((matrix.shape[1], rhs.shape[1]), device=matrix.device, dtype=matrix.dtype)
        return (coefficient, 0, math.inf, None, None, singular)
    U_r = U[:, keep]
    S_r = singular[keep]
    V_r = Vh[keep, :].transpose(0, 1)
    beta = U_r.transpose(0, 1) @ rhs
    transform = V_r / S_r.view(1, -1)
    coefficient = transform @ beta
    raw_condition = float((S_r[0] / S_r[-1]).detach().cpu())
    return (coefficient, rank, raw_condition, transform, beta, singular)

def solve_box_mfs_svd_arnoldi(A, rhs, domain, boundary, rcond=BOX_MFS_RCOND):
    """Point/global solve with a box trace Arnoldi compression and SVD basis."""
    if domain is None or boundary is None:
        raise ValueError('box MFS-SVD/Arnoldi requires domain and boundary points.')
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()
    A_t = tpack(A)
    rhs_t = tpack(rhs)
    if rhs_t.ndim == 1:
        rhs_t = rhs_t[:, None]
    trace = box_trace_arnoldi_basis(domain, boundary, A_t.shape[1])
    C, d, projection_gap = _box_project_source_rows(A_t, rhs_t, trace['Q'], len(boundary))
    coefficient, rank, raw_condition, transform, stable_beta, singular = _box_truncated_svd_solve(C, d, rcond)
    residual = A_t @ coefficient - rhs_t
    if transform is not None:
        transformed_boundary = A_t @ transform
        transformed_singular = torch.linalg.svdvals(transformed_boundary)
        stable_condition = float((transformed_singular[0] / transformed_singular[-1]).detach().cpu())
    else:
        stable_condition = math.inf
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    alpha = coefficient[:, 0]
    relative_residual = torch.linalg.norm(residual[:, 0]) / torch.clamp(torch.linalg.norm(rhs_t[:, 0]), min=1e-300)
    return {'alpha': alpha, 'rank': int(rank), 'train_residual': float(relative_residual.detach().cpu()), 'eff_cond': float(stable_condition), 'raw_eff_cond': float(raw_condition), 'train_time': float(elapsed), 'max_abs_alpha': float(torch.max(torch.abs(alpha)).detach().cpu()), 'box_projection_error': float(projection_gap.detach().cpu()), 'box_arnoldi_order': int(trace['order']), 'box_trace_basis': trace['basis_kind'], 'stable_transform': transform, 'stable_beta': stable_beta, 'solver_backend': 'bounding_box_mfs_svd_arnoldi'}

def evaluate_box_mfs_point_solution(domain, q, K, source_phys, target_phys, stable_transform, stable_beta, batch_size=65536):
    """Evaluate a fixed-source solution directly in the stable SVD basis."""
    source = np.asarray(source_phys, dtype=np.float64).reshape(1, 2)
    source_hat = domain.normalize(source)
    r_cell = np.floor(int(q) * source_hat[0]).astype(np.int64)
    r_cell = np.clip(r_cell, 0, int(q) - 1)
    images, _ = partitioned_cell_images_hat_batch(source_hat, q, K, r_cell, domain=domain)
    images = images[0]
    transform = tpack(stable_transform)
    beta = tpack(stable_beta)
    targets_hat = domain.normalize(np.asarray(target_phys, dtype=np.float64))
    output = torch.empty(len(targets_hat), device=DEVICE, dtype=DTYPE)
    with torch.no_grad():
        for start in range(0, len(targets_hat), int(batch_size)):
            stop = min(start + int(batch_size), len(targets_hat))
            target_hat = tpack(targets_hat[start:stop])
            basis = torch.cat([torch.ones((stop - start, 1), device=DEVICE, dtype=DTYPE), pairwise_phi_torch(target_hat, images, domain)], dim=1)
            free = source_free_phi_torch(target_hat, source_hat, domain).reshape(-1)
            correction = basis @ transform @ beta
            output[start:stop] = free + correction[:, 0]
    return output

def _box_cell_projected_solve(sources_cell, boundary, domain, q, K, r_cell, rcond=BOX_MFS_RCOND):
    """One cell solve with measured raw/projected and transformed conditioning."""
    n_images = count_images_qK(q, K, domain=domain)
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    trace_start = time.perf_counter()
    trace = box_trace_arnoldi_basis(domain, boundary, n_images)
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    build_time = time.perf_counter() - trace_start
    Q = trace['Q']
    projected_matrices = []
    projected_rhs = []
    projection_error2 = 0.0
    matrix_norm2 = 0.0
    for B, y in iter_cell_basis_rhs_blocks_torch(sources_cell, boundary, domain, q, K, r_cell, image_chunk=GPU_IMAGE_CHUNK, boundary_chunk=len(boundary)):
        t0 = time.perf_counter()
        rhs = torch.cat([y, torch.ones_like(y)], dim=1)
        C, d, gap = _box_project_source_rows(B, rhs, Q, len(boundary))
        projected_matrices.append(C)
        projected_rhs.append(d)
        norm2 = torch.sum(B * B)
        matrix_norm2 += float(norm2.detach().cpu())
        projection_error2 += float((gap * gap * norm2).detach().cpu())
        build_time += time.perf_counter() - t0
        del B, y, rhs
    C = torch.cat(projected_matrices, dim=0)
    d = torch.cat(projected_rhs, dim=0)
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    solve_start = time.perf_counter()
    coefficient, rank, projected_raw_condition, transform, _, _ = _box_truncated_svd_solve(C, d, rcond)
    if transform is not None:
        transformed_singular = torch.linalg.svdvals(C @ transform)
        stable_condition = float((transformed_singular[0] / transformed_singular[-1]).detach().cpu())
    else:
        stable_condition = math.inf
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    solve_time = time.perf_counter() - solve_start
    del C, d, projected_matrices, projected_rhs
    residual_gram = torch.zeros((2, 2), device=DEVICE, dtype=DTYPE)
    rhs_norm2 = torch.zeros((), device=DEVICE, dtype=DTYPE)
    residual_start = time.perf_counter()
    for B, y in iter_cell_basis_rhs_blocks_torch(sources_cell, boundary, domain, q, K, r_cell, image_chunk=GPU_IMAGE_CHUNK, boundary_chunk=len(boundary)):
        rhs = torch.cat([y, torch.ones_like(y)], dim=1)
        residual = B @ coefficient - rhs
        residual_gram += residual.transpose(0, 1) @ residual
        rhs_norm2 += torch.sum(y * y)
        del B, y, rhs, residual
    build_time += time.perf_counter() - residual_start
    projection_error = math.sqrt(projection_error2 / max(matrix_norm2, 1e-300))
    return (coefficient, int(rank), float(projected_raw_condition), float(stable_condition), _symmetric_psd_roundoff_cleanup(residual_gram), rhs_norm2, float(projection_error), float(build_time), float(solve_time))

def train_cellwise_box_mfs_svd_arnoldi(sources, boundary, domain, q, K, rcond=BOX_MFS_RCOND, image_chunk=GPU_IMAGE_CHUNK):
    """Cellwise MFS-SVD/Arnoldi with a shared a0 and measured conditioning."""
    del image_chunk
    n_images = count_images_qK(q, K, domain=domain)
    n_blocks = int(q) * int(q)
    alpha = torch.zeros(1 + n_blocks * n_images, device=DEVICE, dtype=DTYPE)
    coefficient_store = torch.zeros((n_blocks, n_images, 2), device=DEVICE, dtype=DTYPE)
    cells = source_cell_indices(domain, sources, q)
    block_ids = cells[:, 1] * int(q) + cells[:, 0]
    residual_gram = torch.zeros((2, 2), device=DEVICE, dtype=DTYPE)
    rhs_norm2 = torch.zeros((), device=DEVICE, dtype=DTYPE)
    retained_modes_total = 1
    projected_raw_condition_max = 0.0
    stable_condition_max = 0.0
    projection_error_max = 0.0
    build_time = 0.0
    solve_time = 0.0
    for block_id in np.unique(block_ids):
        selected = np.flatnonzero(block_ids == block_id)
        r_cell = np.asarray([int(block_id) % int(q), int(block_id) // int(q)], dtype=np.int64)
        coefficient, retained_modes, projected_raw_condition, stable_condition, cell_gram, cell_rhs_norm2, projection_error, cell_build_time, cell_solve_time = _box_cell_projected_solve(sources[selected], boundary, domain, q, K, r_cell, rcond=rcond)
        coefficient_store[int(block_id)] = coefficient
        residual_gram += cell_gram
        rhs_norm2 += cell_rhs_norm2
        retained_modes_total += int(retained_modes)
        projected_raw_condition_max = max(projected_raw_condition_max, float(projected_raw_condition))
        stable_condition_max = max(stable_condition_max, float(stable_condition))
        projection_error_max = max(projection_error_max, float(projection_error))
        build_time += float(cell_build_time)
        solve_time += float(cell_solve_time)
        del coefficient, cell_gram, cell_rhs_norm2
    residual_gram = _symmetric_psd_roundoff_cleanup(residual_gram)
    a0 = residual_gram[0, 1] / torch.clamp(residual_gram[1, 1], min=1e-300)
    alpha[0] = a0
    alpha[1:] = (coefficient_store[..., 0] - a0 * coefficient_store[..., 1]).reshape(-1)
    residual_norm2 = residual_gram[0, 0] - 2.0 * a0 * residual_gram[0, 1] + a0 * a0 * residual_gram[1, 1]
    train_residual = torch.sqrt(torch.clamp(residual_norm2, min=0.0) / torch.clamp(rhs_norm2, min=1e-300))
    train_cellwise_box_mfs_svd_arnoldi.last_backend = 'bounding_box_mfs_svd_arnoldi'
    train_cellwise_box_mfs_svd_arnoldi.last_projected_raw_condition = projected_raw_condition_max
    train_cellwise_box_mfs_svd_arnoldi.last_stable_condition = stable_condition_max
    train_cellwise_box_mfs_svd_arnoldi.last_projection_error = projection_error_max
    train_cellwise_box_mfs_svd_arnoldi.last_retained_modes = retained_modes_total
    return (alpha, int(retained_modes_total), float(stable_condition_max), float(train_residual.detach().cpu()), float(build_time), float(solve_time))

def train_cellwise_gpu_onepass(sources, boundary, domain, q, K, rcond=GPU_BLOCK_RCOND, image_chunk=GPU_IMAGE_CHUNK):
    """Hybrid all-GPU cellwise least squares with a shared a0.

    Small cell matrices use the original batched dense QR-SVD path.  A cell
    whose estimated workspace exceeds the live CUDA budget automatically uses
    streaming tall-skinny QR.  Both paths solve the same column-normalized,
    truncated least-squares problem.
    """
    if S_STAR == 'box_mfs_svd_arnoldi':
        return train_cellwise_box_mfs_svd_arnoldi(sources, boundary, domain, q, K, rcond=rcond, image_chunk=image_chunk)
    n_img = count_images_qK(q, K, domain=domain)
    n_blocks = int(q) * int(q)
    alpha = torch.zeros(1 + n_blocks * n_img, device=DEVICE, dtype=DTYPE)
    cells = source_cell_indices(domain, sources, q)
    block_ids = cells[:, 1] * int(q) + cells[:, 0]
    groups = []
    for block_id in np.unique(block_ids):
        selected = np.flatnonzero(block_ids == block_id)
        groups.append((int(block_id), sources[selected]))
    by_count = {}
    for block_id, source_group in groups:
        by_count.setdefault(int(source_group.shape[0]), []).append((block_id, source_group))
    coeff_store = torch.zeros((n_blocks, n_img, 2), device=DEVICE, dtype=DTYPE)
    residual_gram = torch.zeros((2, 2), device=DEVICE, dtype=DTYPE)
    rhs_norm2 = torch.zeros((), device=DEVICE, dtype=DTYPE)
    rank_total = 1
    eff_cond_max = 0.0
    build_time = 0.0
    solve_time = 0.0
    dense_cells = 0
    streaming_cells = 0
    if DEVICE.type == 'cuda':
        gc.collect()
        torch.cuda.empty_cache()
    for n_sources_cell, same_size_groups in by_count.items():
        element_size = torch.tensor([], dtype=DTYPE).element_size()
        matrix_bytes = int(n_sources_cell) * len(boundary) * n_img * element_size
        if DEVICE.type == 'cuda':
            free_bytes, _ = torch.cuda.mem_get_info(DEVICE)
            dense_budget = int(GPU_DENSE_WORKSPACE_FRACTION * free_bytes)
        else:
            dense_budget = 0
        estimated_workspace = int(GPU_DENSE_WORKSPACE_FACTOR * matrix_bytes)
        use_dense = DEVICE.type == 'cuda' and estimated_workspace <= dense_budget
        if use_dense:
            batch_size = max(1, min(GPU_CELL_BATCH_MAX, int(dense_budget // max(estimated_workspace, 1))))
            for g0 in range(0, len(same_size_groups), batch_size):
                current = same_size_groups[g0:g0 + batch_size]
                ids = [item[0] for item in current]
                source_batch = np.stack([item[1] for item in current], axis=0)
                r_cells = np.asarray([[block_id % q, block_id // q] for block_id in ids], dtype=np.int64)
                if DEVICE.type == 'cuda':
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                B, y = build_cell_basis_rhs_batch_torch(source_batch, boundary, domain, q, K, r_cells, image_chunk=image_chunk)
                if DEVICE.type == 'cuda':
                    torch.cuda.synchronize()
                build_time += time.perf_counter() - t0
                rhs = torch.cat([y, torch.ones_like(y)], dim=-1)
                t1 = time.perf_counter()
                coef, ranks, conds, residual = qr_svd_multi_rhs(B, rhs, rcond=rcond, column_normalize=True)
                if DEVICE.type == 'cuda':
                    torch.cuda.synchronize()
                solve_time += time.perf_counter() - t1
                ids_t = torch.as_tensor(ids, device=DEVICE, dtype=torch.long)
                coeff_store[ids_t] = coef
                residual_gram += torch.sum(residual.transpose(-2, -1) @ residual, dim=0)
                rhs_norm2 += torch.sum(y * y)
                rank_total += int(torch.sum(ranks).detach().cpu())
                eff_cond_max = max(eff_cond_max, float(torch.max(conds).detach().cpu()))
                dense_cells += len(ids)
                del B, y, rhs, coef, residual
        else:
            for block_id, source_group in same_size_groups:
                r_cell = np.asarray([block_id % q, block_id // q], dtype=np.int64)
                coef, rank, cond, cell_residual_gram, cell_rhs_norm2, cell_build_time, cell_solve_time = stream_cell_qr_svd(source_group, boundary, domain, q, K, r_cell, rcond=rcond, image_chunk=image_chunk)
                coeff_store[block_id] = coef
                residual_gram += cell_residual_gram
                rhs_norm2 += cell_rhs_norm2
                rank_total += int(rank)
                if math.isfinite(cond):
                    eff_cond_max = max(eff_cond_max, float(cond))
                build_time += float(cell_build_time)
                solve_time += float(cell_solve_time)
                streaming_cells += 1
                del coef, cell_residual_gram, cell_rhs_norm2
    residual_gram = _symmetric_psd_roundoff_cleanup(residual_gram)
    a0 = residual_gram[0, 1] / torch.clamp(residual_gram[1, 1], min=1e-300)
    alpha[0] = a0
    alpha[1:] = (coeff_store[..., 0] - a0 * coeff_store[..., 1]).reshape(-1)
    residual_norm2 = residual_gram[0, 0] - 2.0 * a0 * residual_gram[0, 1] + a0 * a0 * residual_gram[1, 1]
    train_residual = torch.sqrt(torch.clamp(residual_norm2, min=0.0) / torch.clamp(rhs_norm2, min=1e-300))
    train_cellwise_gpu_onepass.last_backend = f'hybrid_gpu_qr_svd[dense_cells={dense_cells},streaming_cells={streaming_cells}]'
    return (alpha, int(rank_total), float(eff_cond_max), float(train_residual.detach().cpu()), float(build_time), float(solve_time))

def boundary_residual_cellwise(model, sources, boundary, image_chunk=GPU_IMAGE_CHUNK):
    """Streaming validation residual with memory independent of row count."""
    cells = source_cell_indices(model.domain, sources, model.q)
    block_ids = cells[:, 1] * model.q + cells[:, 0]
    num2 = torch.zeros((), device=DEVICE, dtype=DTYPE)
    den2 = torch.zeros((), device=DEVICE, dtype=DTYPE)
    with torch.no_grad():
        for block_id in np.unique(block_ids):
            selected = np.flatnonzero(block_ids == block_id)
            source_group = sources[selected]
            r_cell = np.asarray([int(block_id) % model.q, int(block_id) // model.q], dtype=np.int64)
            alpha_cell = model.image_alpha_for_cell(r_cell[0], r_cell[1]).view(-1, 1)
            for B, y in iter_cell_basis_rhs_blocks_torch(source_group, boundary, model.domain, model.q, model.K, r_cell, image_chunk=image_chunk):
                residual = model.a0 + B @ alpha_cell - y
                num2 += torch.sum(residual * residual)
                den2 += torch.sum(y * y)
                del B, y, residual
    return float(torch.sqrt(num2 / torch.clamp(den2, min=1e-300)).detach().cpu())

def build_collocation(domain, n_boundary=BOUNDARY_POINTS, n_sources=1, seed=SEED):
    xb, normals, btypes = domain.sample_boundary(n_boundary)
    xs = domain.sample_sources(n_sources, seed=seed)
    return {'xb': xb, 'xb_hat': domain.normalize(xb), 'normals': normals, 'btypes': btypes, 'xs': xs, 'xs_hat': domain.normalize(xs), 'domain_name': domain.name}

def build_A_b(domain, C_omega, q, K, use_a0=True):
    xb_hat = C_omega['xb_hat']
    xs_hat = C_omega['xs_hat']
    P = xs_hat.shape[0]
    Nb = xb_hat.shape[0]
    A_blocks = []
    image_metas = []
    image_counts = []
    for s_hat in xs_hat:
        images_hat, meta = partitioned_cell_images_hat(s_hat, q=q, K=K, dim=2, domain=domain)
        image_metas.append(meta)
        image_counts.append(images_hat.shape[0])
        A_blocks.append(pairwise_phi_torch(xb_hat, images_hat, domain))
    if len(set(image_counts)) != 1:
        raise RuntimeError('Image count changed across source samples; avoid degenerate source placement on partition lines.')
    A_img_all = torch.cat(A_blocks, dim=0)
    b_free = source_free_phi_torch(xb_hat, xs_hat, domain).reshape(P * Nb)
    rhs = -b_free
    if use_a0:
        A = torch.cat([torch.ones((P * Nb, 1), device=A_img_all.device, dtype=A_img_all.dtype), A_img_all], dim=1)
    else:
        A = A_img_all
    return (A, rhs, image_metas)

def solve_coefficients(A, rhs, solver_spec, domain=None, boundary=None):
    t0 = time.perf_counter()
    A_t = tpack(A)
    rhs_t = tpack(rhs).reshape(-1)
    mode = solver_spec['mode']
    rcond = solver_spec.get('rcond', None)
    ncols = A_t.shape[1]
    if mode == 'direct_ls':
        alpha = torch.linalg.lstsq(A_t, rhs_t).solution
        svals = torch.linalg.svdvals(A_t)
        thresh = RANK_TOL * svals[0]
        rank = int(torch.sum(svals > thresh).item())
        kept = svals[svals > thresh]
        eff_cond = float((kept[0] / kept[-1]).detach().cpu()) if kept.numel() else np.nan
    elif mode == 'colnorm_lstsq':
        col_norm = torch.linalg.norm(A_t, dim=0)
        col_safe = torch.where(col_norm > 0, col_norm, torch.ones_like(col_norm))
        As = A_t / col_safe
        try:
            alpha_s = torch.linalg.lstsq(As, rhs_t, rcond=rcond).solution
        except TypeError:
            alpha_s = torch.linalg.lstsq(As, rhs_t).solution
        alpha = alpha_s / col_safe
        svals = torch.linalg.svdvals(As)
        thresh = (rcond if rcond is not None else RANK_TOL) * svals[0]
        rank = int(torch.sum(svals > thresh).item())
        kept = svals[svals > thresh]
        eff_cond = float((kept[0] / kept[-1]).detach().cpu()) if kept.numel() else np.nan
    elif mode == 'gpu_qr_svd':
        coef, rank_t, cond_t, residual_t = qr_svd_multi_rhs(A_t, rhs_t.reshape(-1, 1), rcond=rcond if rcond is not None else GPU_BLOCK_RCOND, column_normalize=True)
        alpha = coef[:, 0]
        rank = int(rank_t.detach().cpu())
        eff_cond = float(cond_t.detach().cpu())
    elif mode == 'box_mfs_svd_arnoldi':
        return solve_box_mfs_svd_arnoldi(A_t, rhs_t, domain, boundary, rcond=rcond if rcond is not None else BOX_MFS_RCOND)
    elif mode == 'pivoted_qr':
        if qr is None:
            raise RuntimeError('scipy.linalg.qr is required for pivoted QR. This is the only CPU/SciPy step because PyTorch has no rank-revealing pivoted QR.')
        A_np = A_t.detach().cpu().numpy()
        rhs_np = rhs_t.detach().cpu().numpy()
        col_norm = np.linalg.norm(A_np, axis=0)
        col_safe = np.where(col_norm > 0.0, col_norm, 1.0)
        As = A_np / col_safe
        _, R, piv = qr(As, mode='economic', pivoting=True)
        diag = np.abs(np.diag(R))
        tol = (rcond if rcond is not None else PIVOT_QR_TOL) * (diag[0] if len(diag) else 0.0)
        rank = int(np.sum(diag > tol))
        alpha_s = np.zeros(ncols, dtype=np.float64)
        if rank > 0:
            keep = piv[:rank]
            alpha_keep, *_ = np.linalg.lstsq(As[:, keep], rhs_np, rcond=None)
            alpha_s[keep] = alpha_keep
            eff_cond = float(diag[0] / diag[rank - 1])
        else:
            eff_cond = np.nan
        alpha = tpack(alpha_s / col_safe)
    else:
        raise ValueError(f'Unknown solver mode: {mode}')
    residual = torch.linalg.norm(A_t @ alpha - rhs_t) / torch.clamp(torch.linalg.norm(rhs_t), min=1e-300)
    train_time = time.perf_counter() - t0
    return {'alpha': alpha, 'rank': rank, 'train_residual': float(residual.detach().cpu()), 'eff_cond': eff_cond, 'train_time': train_time, 'max_abs_alpha': float(torch.max(torch.abs(alpha)).detach().cpu()) if alpha.numel() else 0.0}

class LGNNModel2D:

    def __init__(self, domain, q, K, alpha, use_a0=True, image_meta=None, alpha_mode='global'):
        self.domain = domain
        self.q = int(q)
        self.K = int(K)
        self.alpha = tpack(alpha).reshape(-1)
        self.use_a0 = bool(use_a0)
        self.image_meta = image_meta
        self.alpha_mode = str(alpha_mode)
        self.n_img = count_images_qK(self.q, self.K, domain=self.domain)
        self.n_auxiliary = int(nonconvex_complement_cells(self.domain, self.q).shape[0])
        if self.alpha_mode == 'global':
            expected = self.n_img + (1 if self.use_a0 else 0)
            if self.alpha.numel() != expected:
                raise ValueError(f'Global alpha has {self.alpha.numel()} entries; expected {expected}.')
            self._image_alpha_cell = None
        elif self.alpha_mode == 'cellwise':
            expected = self.q * self.q * self.n_img + (1 if self.use_a0 else 0)
            if self.alpha.numel() != expected:
                raise ValueError(f'Cellwise alpha has {self.alpha.numel()} entries; expected {expected}.')
            offset = 1 if self.use_a0 else 0
            self._image_alpha_cell = self.alpha[offset:].reshape(self.q, self.q, self.n_img)
        else:
            raise ValueError(f'Unknown alpha_mode: {self.alpha_mode}')

    @property
    def a0(self):
        return self.alpha[0] if self.use_a0 else torch.zeros((), device=self.alpha.device, dtype=self.alpha.dtype)

    @property
    def image_alpha(self):
        if self.alpha_mode != 'global':
            raise AttributeError('Cellwise models do not have one global image-alpha vector.')
        return self.alpha[1:] if self.use_a0 else self.alpha

    @property
    def n_columns(self):
        return int(self.alpha.numel())

    def cell_index_from_source_hat(self, source_hat):
        r = np.floor(self.q * np.asarray(source_hat, dtype=np.float64)).astype(np.int64)
        return np.clip(r, 0, self.q - 1)

    def image_alpha_for_cell(self, rx, ry):
        if self.alpha_mode == 'global':
            return self.image_alpha
        return self._image_alpha_cell[int(ry), int(rx), :]

    def green_eval(self, eval_points, source, batch_size=65536):
        eval_hat = self.domain.normalize(npack(eval_points))
        src_hat = self.domain.normalize(np.asarray(source).reshape(1, 2))[0]
        images_hat, _ = partitioned_cell_images_hat(src_hat, self.q, self.K, domain=self.domain)
        pts = tpack(eval_hat)
        src = tpack(src_hat).view(1, 2)
        imgs = tpack(images_hat)
        r_cell = self.cell_index_from_source_hat(src_hat)
        alpha_img = self.image_alpha_for_cell(r_cell[0], r_cell[1])
        Ldiag = tpack(self.domain.L).view(1, 2)
        out = torch.empty(pts.shape[0], device=pts.device, dtype=pts.dtype)
        with torch.no_grad():
            for i0 in range(0, pts.shape[0], batch_size):
                i1 = min(i0 + batch_size, pts.shape[0])
                p = pts[i0:i1]
                r0 = torch.linalg.norm((p - src) * Ldiag, dim=1)
                val = phi_laplace_torch(r0) + self.a0
                val = val + pairwise_phi_torch(p, imgs, self.domain) @ alpha_img
                out[i0:i1] = val
        return out

def train_lgnn(domain, q, K, solver_spec, n_sources=1, n_boundary=BOUNDARY_POINTS, seed=SEED, use_a0=True, sources=None):
    if sources is None:
        C = build_collocation(domain, n_boundary=n_boundary, n_sources=n_sources, seed=seed)
    else:
        xb, normals, btypes = domain.sample_boundary(n_boundary)
        xs = np.asarray(sources, dtype=np.float64).reshape(-1, 2)
        C = {'xb': xb, 'xb_hat': domain.normalize(xb), 'normals': normals, 'btypes': btypes, 'xs': xs, 'xs_hat': domain.normalize(xs), 'domain_name': domain.name}
    A, rhs, metas = build_A_b(domain, C, q=q, K=K, use_a0=use_a0)
    sol = solve_coefficients(A, rhs, solver_spec, domain=domain, boundary=C['xb'])
    model = LGNNModel2D(domain, q=q, K=K, alpha=sol['alpha'], use_a0=use_a0, image_meta=metas[0])
    sol.update({'N_qK': A.shape[1] - (1 if use_a0 else 0), 'n_columns': A.shape[1], 'C_omega': C, 'image_meta': metas[0], 'model': model})
    return sol

def train_lgnn_cellwise_gpu(domain, q, K, n_sources=N_SOURCE_MULTI_FALLBACK, n_boundary=BOUNDARY_POINTS, seed=SEED, sources_per_cell=MULTI_SOURCES_PER_CELL, val_sources_per_cell=MULTI_VAL_SOURCES_PER_CELL, rcond=GPU_BLOCK_RCOND):
    """Cellwise training with MFS metrics kept separate from raw Section-3 rank."""
    if MULTI_SOURCE_MODE == 'stratified':
        per_cell = int(sources_per_cell)
        if per_cell <= 0:
            per_cell = max(1, int(math.ceil(float(n_sources) / float(q * q))))
        sources, counts = domain.sample_sources_stratified(q, per_cell, seed=seed)
    else:
        sources = domain.sample_sources(n_sources, seed=seed)
        counts = None
    boundary, _, _ = domain.sample_boundary(n_boundary)
    alpha, retained_modes, stable_condition, train_residual, build_time, solve_time = train_cellwise_gpu_onepass(sources, boundary, domain, q, K, rcond=rcond, image_chunk=GPU_IMAGE_CHUNK)
    model = LGNNModel2D(domain, q, K, alpha, use_a0=True, alpha_mode='cellwise')
    val_residual = np.nan
    actual_val_sources = 0
    if int(val_sources_per_cell) > 0:
        val_sources, _ = domain.sample_sources_stratified(q, int(val_sources_per_cell), seed=seed + 7919)
        actual_val_sources = int(val_sources.shape[0])
        val_residual = boundary_residual_cellwise(model, val_sources, boundary)
    occupied = int(np.count_nonzero(counts)) if counts is not None else np.nan
    total_time = build_time + solve_time
    is_mfs = S_STAR == 'box_mfs_svd_arnoldi'
    projected_raw_condition = getattr(train_cellwise_box_mfs_svd_arnoldi, 'last_projected_raw_condition', np.nan) if is_mfs else np.nan
    projection_error = getattr(train_cellwise_box_mfs_svd_arnoldi, 'last_projection_error', np.nan) if is_mfs else np.nan
    solver_backend = getattr(train_cellwise_box_mfs_svd_arnoldi, 'last_backend', 'bounding_box_mfs_svd_arnoldi') if is_mfs else getattr(train_cellwise_gpu_onepass, 'last_backend', 'hybrid_gpu_qr_svd')
    model.solver_backend = solver_backend
    model.mfs_stable_condition = float(stable_condition)
    model.mfs_projection_error = float(projection_error)
    return {'alpha': alpha, 'rank': int(retained_modes), 'mfs_retained_modes_total': int(retained_modes), 'train_residual': train_residual, 'val_residual': val_residual, 'eff_cond': float(stable_condition), 'mfs_eff_cond': float(stable_condition), 'mfs_projected_raw_eff_cond': float(projected_raw_condition), 'mfs_projection_error': float(projection_error), 'train_time': total_time, 'build_time': build_time, 'solve_time': solve_time, 'max_abs_alpha': float(torch.max(torch.abs(alpha)).detach().cpu()), 'N_qK': count_images_qK(q, K, domain=domain), 'N_auxiliary': int(model.n_auxiliary), 'n_columns': model.n_columns, 'actual_Ns': int(sources.shape[0]), 'actual_val_sources': actual_val_sources, 'occupied_source_cells': occupied, 'source_counts': counts, 'C_omega': {'xb': boundary, 'xs': sources}, 'model': model, 'solver_backend': solver_backend}

def torch_mesh_from_numpy(X, Y):
    return (tpack(X), tpack(Y))

def analytical_disk_green(domain, X, Y, source):
    X_t, Y_t = torch_mesh_from_numpy(X, Y)
    c = tpack(domain.center)
    R = float(domain.radius)
    src = tpack(source)
    dxs = src[0] - c[0]
    dys = src[1] - c[1]
    rho2 = dxs * dxs + dys * dys
    r1 = torch.sqrt((X_t - src[0]) ** 2 + (Y_t - src[1]) ** 2)
    u_free = -1.0 / (2.0 * math.pi) * torch.log(torch.clamp(r1, min=1e-15))
    if float(rho2.detach().cpu()) < 1e-24:
        rc = torch.sqrt((X_t - c[0]) ** 2 + (Y_t - c[1]) ** 2)
        return npack(-1.0 / (2.0 * math.pi) * torch.log(torch.clamp(rc / R, min=1e-15)))
    scale = R * R / rho2
    img_sx = c[0] + scale * dxs
    img_sy = c[1] + scale * dys
    r2 = torch.sqrt((X_t - img_sx) ** 2 + (Y_t - img_sy) ** 2)
    u_corr = 1.0 / (2.0 * math.pi) * torch.log(torch.clamp(torch.sqrt(rho2) / R * r2, min=1e-15))
    return npack(u_free + u_corr)

def square_fourier_green(domain, X, Y, source, terms=3000, chunk=256):
    X_t, Y_t = torch_mesh_from_numpy(X, Y)
    Lx, Ly = (float(domain.L[0]), float(domain.L[1]))
    x = X_t.reshape(-1) - float(domain.bbox_min[0])
    y = Y_t.reshape(-1) - float(domain.bbox_min[1])
    sx = float(source[0] - domain.bbox_min[0])
    sy = float(source[1] - domain.bbox_min[1])
    out = torch.zeros_like(x)
    prefactor = 4.0 / (Lx * Ly)
    for m0 in range(1, terms + 1, chunk):
        m1 = min(m0 + chunk - 1, terms)
        m = torch.arange(m0, m1 + 1, device=x.device, dtype=x.dtype)
        m_phys = m * math.pi / Lx
        sin_m_src = torch.sin(m_phys * sx)
        sin_mx = torch.sin(x[:, None] * m_phys[None, :])
        inner = torch.zeros((m.numel(), x.numel()), device=x.device, dtype=x.dtype)
        for n0 in range(1, terms + 1, chunk):
            n1 = min(n0 + chunk - 1, terms)
            n = torch.arange(n0, n1 + 1, device=x.device, dtype=x.dtype)
            n_phys = n * math.pi / Ly
            sin_n_src = torch.sin(n_phys * sy)
            lam = m_phys[:, None] ** 2 + n_phys[None, :] ** 2
            coeff = prefactor * (sin_m_src[:, None] * sin_n_src[None, :]) / lam
            sin_ny = torch.sin(n_phys[:, None] * y[None, :])
            inner = inner + coeff @ sin_ny
        out = out + torch.sum(sin_mx * inner.T, dim=1)
    return npack(out.reshape(X_t.shape))

def triangle_fourier_green(domain, X, Y, source, terms=3000, chunk=256):
    X_t, Y_t = torch_mesh_from_numpy(X, Y)
    L = float(domain.L[0])
    x = X_t.reshape(-1) - float(domain.bbox_min[0])
    y = Y_t.reshape(-1) - float(domain.bbox_min[1])
    sx = float(source[0] - domain.bbox_min[0])
    sy = float(source[1] - domain.bbox_min[1])
    out = torch.zeros_like(x)
    sources = [(sx, sy, 1.0), (L - sy, L - sx, -1.0)]
    for m0 in range(1, terms + 1, chunk):
        m1 = min(m0 + chunk - 1, terms)
        m = torch.arange(m0, m1 + 1, device=x.device, dtype=x.dtype)
        m_phys = m * math.pi / L
        phi_x = torch.sin(x[:, None] * m_phys[None, :])
        accum = torch.zeros((m.numel(), x.numel()), device=x.device, dtype=x.dtype)
        for n0 in range(1, terms + 1, chunk):
            n1 = min(n0 + chunk - 1, terms)
            n = torch.arange(n0, n1 + 1, device=x.device, dtype=x.dtype)
            n_phys = n * math.pi / L
            phi_y = torch.sin(n_phys[:, None] * y[None, :])
            lam = m_phys[:, None] ** 2 + n_phys[None, :] ** 2
            coeff_total = torch.zeros_like(lam)
            for sx_i, sy_i, charge in sources:
                sm = torch.sin(m_phys * sx_i)
                sn = torch.sin(n_phys * sy_i)
                coeff_total = coeff_total + charge * (4.0 / (L * L)) * (sm[:, None] * sn[None, :]) / lam
            accum = accum + coeff_total @ phi_y
        out = out + torch.sum(phi_x * accum.T, dim=1)
    arr = out.reshape(X_t.shape)
    inside = domain.inside(np.column_stack([X.reshape(-1), Y.reshape(-1)])).reshape(X.shape)
    arr_np = npack(arr)
    return np.where(inside, arr_np, np.nan)
_POLYGON_FDM_AMG_SYSTEM_CACHE = {}

def release_polygon_fdm_amg_cache(domain_name=None):
    """Release cached fine-grid AMG hierarchies after reference sampling."""
    if domain_name is None:
        keys = list(_POLYGON_FDM_AMG_SYSTEM_CACHE)
    else:
        keys = [key for key in _POLYGON_FDM_AMG_SYSTEM_CACHE if key[0] == str(domain_name)]
    for key in keys:
        _POLYGON_FDM_AMG_SYSTEM_CACHE.pop(key, None)
    gc.collect()

def _polygon_fdm_amg_system(domain, grid_n):
    """Vectorized cell-centered polygon FDM system, cached across sources."""
    if pyamg is None or coo_matrix is None:
        raise RuntimeError('pyamg and scipy.sparse are required for polygon FDM(AMG) references.')
    grid_n = int(grid_n)
    key = (domain.name, grid_n)
    cached = _POLYGON_FDM_AMG_SYSTEM_CACHE.get(key)
    if cached is not None:
        return cached
    Lx, Ly = map(float, domain.L)
    if abs(Lx - Ly) > 1e-12 * max(Lx, Ly):
        raise ValueError('The current polygon reference expects an isotropic bounding-box grid.')
    h = Lx / grid_n
    x = float(domain.bbox_min[0]) + (np.arange(grid_n) + 0.5) * h
    y = float(domain.bbox_min[1]) + (np.arange(grid_n) + 0.5) * h
    X, Y = np.meshgrid(x, y, indexing='xy')
    points = np.column_stack([X.reshape(-1), Y.reshape(-1)])
    inside = domain.inside(points).reshape(grid_n, grid_n)
    active_y, active_x = np.nonzero(inside)
    n_active = int(active_y.size)
    index = -np.ones((grid_n, grid_n), dtype=np.int64)
    index[active_y, active_x] = np.arange(n_active, dtype=np.int64)
    center_rows = np.arange(n_active, dtype=np.int64)
    neighbor_count = np.zeros(n_active, dtype=np.int8)
    row_blocks = []
    column_blocks = []
    value_blocks = []
    inv_h2 = 1.0 / (h * h)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        neighbor_y = active_y + dy
        neighbor_x = active_x + dx
        in_box = (neighbor_y >= 0) & (neighbor_y < grid_n) & (neighbor_x >= 0) & (neighbor_x < grid_n)
        valid = np.zeros(n_active, dtype=bool)
        positions = np.flatnonzero(in_box)
        if positions.size:
            valid[positions] = inside[neighbor_y[positions], neighbor_x[positions]]
        selected = np.flatnonzero(valid)
        if selected.size:
            row_blocks.append(center_rows[selected])
            column_blocks.append(index[neighbor_y[selected], neighbor_x[selected]])
            value_blocks.append(np.full(selected.size, -inv_h2, dtype=np.float64))
            neighbor_count[selected] += 1
    missing_faces = 4 - neighbor_count.astype(np.int64)
    diagonal = (4.0 + missing_faces.astype(np.float64)) * inv_h2
    rows = np.concatenate([center_rows] + row_blocks)
    columns = np.concatenate([center_rows] + column_blocks)
    values = np.concatenate([diagonal] + value_blocks)
    matrix = coo_matrix((values, (rows, columns)), shape=(n_active, n_active), dtype=np.float64).tocsr()
    hierarchy = pyamg.ruge_stuben_solver(matrix)
    system = {'M': grid_n, 'x': x, 'y': y, 'h': h, 'inside': inside, 'index': index, 'active_y': active_y, 'active_x': active_x, 'active_points': points[inside.reshape(-1)], 'matrix': matrix, 'hierarchy': hierarchy}
    _POLYGON_FDM_AMG_SYSTEM_CACHE[key] = system
    return system

def _sample_cell_centered_field(field, domain, X, Y):
    """Bilinear sampling with zero exterior values for a Dirichlet field."""
    field = np.asarray(field, dtype=np.float64)
    M = int(field.shape[0])
    h = float(domain.L[0]) / M
    fx = (np.asarray(X, dtype=np.float64) - float(domain.bbox_min[0])) / h - 0.5
    fy = (np.asarray(Y, dtype=np.float64) - float(domain.bbox_min[1])) / h - 0.5
    ix0 = np.floor(fx).astype(np.int64)
    iy0 = np.floor(fy).astype(np.int64)
    tx = fx - ix0
    ty = fy - iy0
    padded = np.pad(field, 1, mode='constant', constant_values=0.0)
    ix = np.clip(ix0 + 1, 0, M)
    iy = np.clip(iy0 + 1, 0, M)
    return (1.0 - tx) * (1.0 - ty) * padded[iy, ix] + tx * (1.0 - ty) * padded[iy, ix + 1] + (1.0 - tx) * ty * padded[iy + 1, ix] + tx * ty * padded[iy + 1, ix + 1]

def heptagon_fdm_pyamg_grid(domain, grid_n, source):
    """Solve a polygon point-source reference with conservative CIC deposition.

    Depositing the Dirac mass at the nearest cell center moves the physical
    source by O(h) whenever the grid changes.  The four-point cell-centered
    weights below preserve total mass and, when all four cells are active,
    the first moment (the requested physical source coordinate).
    """
    system = _polygon_fdm_amg_system(domain, int(grid_n))
    source = np.asarray(source, dtype=np.float64).reshape(2)
    h = float(system['h'])
    M = int(system['M'])
    fx = (source[0] - float(domain.bbox_min[0])) / h - 0.5
    fy = (source[1] - float(domain.bbox_min[1])) / h - 0.5
    ix0 = int(math.floor(fx))
    iy0 = int(math.floor(fy))
    tx = float(fx - ix0)
    ty = float(fy - iy0)
    candidates = ((iy0, ix0, (1.0 - tx) * (1.0 - ty)), (iy0, ix0 + 1, tx * (1.0 - ty)), (iy0 + 1, ix0, (1.0 - tx) * ty), (iy0 + 1, ix0 + 1, tx * ty))
    active = [(iy, ix, weight) for iy, ix, weight in candidates if 0 <= iy < M and 0 <= ix < M and (system['index'][iy, ix] >= 0) and (weight > 0.0)]
    rhs = np.zeros(system['matrix'].shape[0], dtype=np.float64)
    weight_sum = float(sum((weight for _, _, weight in active)))
    if weight_sum > 0.0:
        for iy, ix, weight in active:
            rhs[int(system['index'][iy, ix])] += weight / weight_sum / (h * h)
        deposition = 'four-point cell-centered bilinear'
    else:
        distances = np.linalg.norm(system['active_points'] - source[None, :], axis=1)
        rhs[int(np.argmin(distances))] = 1.0 / (h * h)
        deposition = 'nearest-active-cell fallback'
    solution = system['hierarchy'].solve(rhs, tol=1e-12, maxiter=300, accel='cg')
    field = np.zeros((M, M), dtype=np.float64)
    field[system['active_y'], system['active_x']] = solution
    X, Y = np.meshgrid(system['x'], system['y'], indexing='xy')
    heptagon_fdm_pyamg_grid.last_source_deposition = deposition
    heptagon_fdm_pyamg_grid.last_mass = float(np.sum(rhs) * h * h)
    return (X, Y, field, system['inside'], h)

def converged_polygon_fdm_amg_green(domain, X, Y, source, levels):
    """Nested-grid FDM/AMG reference with observed-order extrapolation."""
    levels = tuple(sorted({int(level) for level in levels if int(level) >= 32}))
    if len(levels) < 2:
        raise ValueError('At least two FDM levels are required for a converged reference.')
    sampled = []
    used = []
    for level in levels:
        try:
            _, _, field, _, _ = heptagon_fdm_pyamg_grid(domain, level, source)
            sampled.append(_sample_cell_centered_field(field, domain, X, Y))
            used.append(level)
        except (MemoryError, RuntimeError) as exc:
            warnings.warn(f'FDM reference level M={level} failed for {domain.name}: {exc}. Using the finest completed levels.')
            break
    if len(sampled) < 2:
        raise RuntimeError(f'Only {len(sampled)} polygon FDM levels completed for {domain.name}.')
    coarse = np.asarray(sampled[-2], dtype=np.float64)
    fine = np.asarray(sampled[-1], dtype=np.float64)
    ratio = float(used[-1]) / float(used[-2])
    observed_order = 1.0
    if len(sampled) >= 3:
        coarse2 = np.asarray(sampled[-3], dtype=np.float64)
        previous_difference = np.linalg.norm(coarse - coarse2)
        current_difference = np.linalg.norm(fine - coarse)
        if previous_difference > 0.0 and current_difference > 0.0:
            observed_order = math.log(previous_difference / current_difference) / math.log(ratio)
            observed_order = float(np.clip(observed_order, 0.5, 2.0))
    denominator = max(ratio ** observed_order - 1.0, 1e-12)
    extrapolated = fine + (fine - coarse) / denominator
    relative_increment = float(np.linalg.norm(fine - coarse) / max(np.linalg.norm(fine), 1e-300))
    relative_uncertainty = float(np.linalg.norm(extrapolated - fine) / max(np.linalg.norm(extrapolated), 1e-300))
    converged_polygon_fdm_amg_green.last_diagnostics = {'levels': tuple(used), 'observed_order': observed_order, 'relative_increment': relative_increment, 'relative_uncertainty': relative_uncertainty}
    return extrapolated

def heptagon_fdm_amg_green(domain, X, Y, source, M_ref=2048):
    M_ref = int(M_ref)
    levels = (max(64, M_ref // 4), max(128, M_ref // 2), M_ref)
    return converged_polygon_fdm_amg_green(domain, X, Y, source, levels)

def reference_green(domain, X, Y, source, rho):
    if domain.name == 'circle':
        return analytical_disk_green(domain, X, Y, source)
    if domain.name == 'square':
        return square_fourier_green(domain, X, Y, source, terms=rho.get('terms', 3000))
    if domain.name == 'triangle':
        return triangle_fourier_green(domain, X, Y, source, terms=rho.get('terms', 3000))
    if domain.name == 'heptagon':
        return heptagon_fdm_amg_green(domain, X, Y, source, M_ref=rho.get('M_ref', 1024))
    raise ValueError(domain.name)

def cell_centered_grid(domain, M):
    Lx, Ly = domain.L
    x = domain.bbox_min[0] + (np.arange(M) + 0.5) * Lx / M
    y = domain.bbox_min[1] + (np.arange(M) + 0.5) * Ly / M
    X, Y = np.meshgrid(x, y, indexing='xy')
    pts = np.column_stack([X.reshape(-1), Y.reshape(-1)])
    mask = domain.inside(pts).reshape(M, M)
    h = max(Lx, Ly) / M
    return (X, Y, pts, mask, h)

def build_virtual_source(f_map, sign, grid_mode=FFT_GRID_MODE):
    """Place f(sign*xi) on a 2M-by-2M buffer using the selected grid convention."""
    Ny, Nx = f_map.shape
    out = torch.zeros((2 * Ny, 2 * Nx), device=f_map.device, dtype=f_map.dtype)
    sx, sy = (int(sign[0]), int(sign[1]))
    if grid_mode == 'cell':
        ys = slice(0, Ny) if sy == 1 else slice(Ny, 2 * Ny)
        xs = slice(0, Nx) if sx == 1 else slice(Nx, 2 * Nx)
        block = f_map
        if sy == -1:
            block = torch.flip(block, dims=(0,))
        if sx == -1:
            block = torch.flip(block, dims=(1,))
        out[ys, xs] = block
        return out
    if grid_mode != 'node':
        raise ValueError(f'Unknown FFT grid mode: {grid_mode}')
    if sx == 1 and sy == 1:
        out[:Ny, :Nx] = f_map
    elif sx == -1 and sy == 1:
        out[:Ny, 0] = f_map[:, 0]
        if Nx > 1:
            out[:Ny, Nx + 1:] = torch.flip(f_map[:, 1:], dims=(1,))
    elif sx == 1 and sy == -1:
        out[0, :Nx] = f_map[0, :]
        if Ny > 1:
            out[Ny + 1:, :Nx] = torch.flip(f_map[1:, :], dims=(0,))
    else:
        out[0, 0] = f_map[0, 0]
        if Nx > 1:
            out[0, Nx + 1:] = torch.flip(f_map[0, 1:], dims=(0,))
        if Ny > 1:
            out[Ny + 1:, 0] = torch.flip(f_map[1:, 0], dims=(0,))
        if Nx > 1 and Ny > 1:
            out[Ny + 1:, Nx + 1:] = torch.flip(f_map[1:, 1:], dims=(0, 1))
    return out

def exterior_m_list(q, K, domain=None):
    """Actual ordered image-cell list, including safe non-convex cells."""
    metadata = lattice_metadata_qK(q, K, dim=2, device=torch.device('cpu'), domain=domain)
    return np.asarray(metadata['m'].cpu(), dtype=np.int64)

def tau_sign_from_r_m(r_cell, m_cell, q):
    r_cell = np.asarray(r_cell, dtype=int)
    m_cell = np.asarray(m_cell, dtype=int)
    diff = m_cell - r_cell
    even = diff % 2 == 0
    F = np.where(even, 1.0, -1.0)
    tau = np.where(even, (m_cell - r_cell) / q, (m_cell + r_cell + 1) / q)
    return (tau.astype(np.float64), F.astype(np.float64))

def build_partitioned_fft_kernels(model, domain, M, grid_mode=FFT_GRID_MODE):
    """Compatibility entry point: one common kernel, all mirror charges merged."""
    if grid_mode != 'cell':
        raise ValueError('The merged-image evaluator uses cell-centered quadrature.')
    return build_merged_image_fft_plan(model, domain, M, dtype=DTYPE, device=DEVICE)

class OfficialFNOBaseline:

    def __init__(self, *args, **kwargs):
        try:
            from neuralop.models import FNO
        except Exception as exc:
            raise RuntimeError('Official FNO requires the NeuralOperator library. Install from the official GitHub https://github.com/neuraloperator/neuraloperator, or adapt this wrapper to the original zongyi-li/fourier_neural_operator repository used in the FNO paper.') from exc
        self.FNO = FNO
        self.model = FNO(*args, **kwargs)

    def to(self, device):
        self.model = self.model.to(device)
        return self

    def __call__(self, x):
        return self.model(x)
_GLOBAL_SOURCE_CACHE = {}
_FFT_CELL_MASK_CACHE = {}

def partitioned_cell_images_hat_mixed_batch(sources_hat, q, K, domain=None):
    """Vectorized current-Section-3 images for arbitrary source cells.

    The returned image index m is common to all sources.  The source-cell
    index r changes image locations, but it does not create a new coefficient
    block: all sources use one global alpha_m for the selected (q,K).
    """
    sources_t = tpack(sources_hat).reshape(-1, 2)
    r = torch.clamp(torch.floor(float(q) * sources_t).to(torch.long), 0, int(q) - 1)
    theta = float(q) * sources_t - r.to(sources_t.dtype)
    m = lattice_metadata_qK(q, K, dim=2, device=sources_t.device, domain=domain)['m']
    even = torch.remainder(m.view(1, -1, 2) - r[:, None, :], 2) == 0
    y_m = torch.where(even, m.to(sources_t.dtype).view(1, -1, 2) + theta[:, None, :], m.to(sources_t.dtype).view(1, -1, 2) + 1.0 - theta[:, None, :])
    return (y_m / float(q), r, m)

def _source_off_partition_lines(points_hat, q_values, eps):
    points_hat = np.asarray(points_hat, dtype=np.float64)
    keep = np.ones(points_hat.shape[0], dtype=bool)
    for q in q_values:
        scaled = float(q) * points_hat
        distance = np.abs(scaled - np.round(scaled))
        keep &= np.all(distance > float(eps), axis=1)
    return keep

def fixed_global_source_set(domain, n_sources, seed=SEED, q_values=Q_LIST, partition_eps=GLOBAL_SOURCE_PARTITION_EPS, layout='legacy_grid'):
    """Return a deterministic source set independent of q, K, and online M.

    For the square, ``legacy_grid`` exactly recovers the old 128-grid,
    every-fourth-point source layout when n_sources=1024.  This is the
    compatibility baseline for q=1,K=4.  Other domains retain the accepted
    legacy-grid points and are deterministically completed by Sobol points.
    Validation uses an independent Sobol set.
    """
    n_sources = int(n_sources)
    key = (domain.name, n_sources, int(seed), tuple((int(q) for q in q_values)), float(partition_eps), str(layout))
    if key in _GLOBAL_SOURCE_CACHE:
        return _GLOBAL_SOURCE_CACHE[key].copy()
    accepted = []
    total = 0
    if layout == 'legacy_grid':
        base_M = 128
        axis_index = 1 + 4 * np.arange(32, dtype=np.float64)
        axis_hat = axis_index / float(base_M)
        yy, xx = np.meshgrid(axis_hat, axis_hat, indexing='ij')
        candidate_hat = np.column_stack([xx.ravel(), yy.ravel()])
        candidate = domain.denormalize(candidate_hat)
        keep = domain.inside(candidate)
        keep &= _source_off_partition_lines(candidate_hat, q_values, partition_eps)
        if np.any(keep):
            block = candidate[keep]
            if block.shape[0] >= n_sources:
                result = block[:n_sources].astype(np.float64, copy=False)
                _GLOBAL_SOURCE_CACHE[key] = result.copy()
                return result
            accepted.append(block)
            total += block.shape[0]
    elif layout != 'sobol':
        raise ValueError(f'Unknown global source layout: {layout}')
    engine = torch.quasirandom.SobolEngine(2, scramble=True, seed=int(seed))
    while total < n_sources:
        draw = max(256, 2 * (n_sources - total))
        candidate_hat = engine.draw(draw).to(torch.float64).cpu().numpy()
        candidate = domain.denormalize(candidate_hat)
        keep = domain.inside(candidate)
        keep &= _source_off_partition_lines(candidate_hat, q_values, partition_eps)
        if np.any(keep):
            block = candidate[keep]
            if accepted:
                old_hat = domain.normalize(np.vstack(accepted))
                old_keys = {tuple(row) for row in np.round(old_hat, 14)}
                block_hat = domain.normalize(block)
                unique = np.asarray([tuple(row) not in old_keys for row in np.round(block_hat, 14)], dtype=bool)
                block = block[unique]
            if block.size == 0:
                continue
            accepted.append(block)
            total += block.shape[0]
    result = np.vstack(accepted)[:n_sources].astype(np.float64, copy=False)
    _GLOBAL_SOURCE_CACHE[key] = result.copy()
    return result

def build_global_basis_rhs_chunk_torch(sources_phys, boundary_phys, domain, q, K, image_chunk=GPU_IMAGE_CHUNK):
    """Build one streamed global-alpha collocation chunk on DEVICE."""
    sources_hat = domain.normalize(sources_phys)
    boundary_hat = domain.normalize(boundary_phys)
    images_t, _, _ = partitioned_cell_images_hat_mixed_batch(sources_hat, q, K, domain=domain)
    boundary_t = tpack(boundary_hat)
    Ldiag = tpack(domain.L).view(1, 1, 1, 2)
    ns = images_t.shape[0]
    nb = boundary_t.shape[0]
    n_img = images_t.shape[1]
    A = torch.empty((ns * nb, 1 + n_img), device=DEVICE, dtype=DTYPE)
    A[:, 0] = 1.0
    rhs = -source_free_phi_torch(boundary_hat, sources_hat, domain).reshape(-1, 1)
    for j0 in range(0, n_img, int(image_chunk)):
        j1 = min(j0 + int(image_chunk), n_img)
        diff = boundary_t.view(1, nb, 1, 2) - images_t[:, None, j0:j1, :]
        rphys = torch.linalg.norm(diff * Ldiag, dim=-1)
        A[:, 1 + j0:1 + j1] = phi_laplace_torch(rphys).reshape(ns * nb, j1 - j0)
    return (A, rhs)

def _reduced_gpu_svd_solution(R_scaled, z, col_safe, rcond):
    """Rank-revealing solve from SVD(R), entirely on the active torch device."""
    U, singular, Vh = torch.linalg.svd(R_scaled, full_matrices=False)
    if singular.numel() == 0 or not bool(singular[0] > 0):
        alpha = torch.zeros(R_scaled.shape[1], device=R_scaled.device, dtype=R_scaled.dtype)
        return (alpha, 0, np.inf)
    keep = singular > float(rcond) * singular[0]
    rank = int(torch.count_nonzero(keep).detach().cpu())
    if rank == 0:
        scaled = torch.zeros(R_scaled.shape[1], device=R_scaled.device, dtype=R_scaled.dtype)
        eff_cond = np.inf
    else:
        U_r = U[:, keep]
        S_r = singular[keep]
        Vh_r = Vh[keep]
        scaled = Vh_r.transpose(0, 1) @ (U_r.transpose(0, 1) @ z / S_r)
        eff_cond = float((S_r[0] / S_r[-1]).detach().cpu())
    return (scaled / col_safe, rank, eff_cond)

def gpu_qr_svd_dense(A, rhs, rcond=GPU_BLOCK_RCOND):
    """Column-normalized GPU QR followed by rank-revealing SVD(R)."""
    A_t = tpack(A)
    rhs_t = tpack(rhs).reshape(-1, 1)
    col_norm = torch.linalg.norm(A_t, dim=0)
    col_safe = torch.where(col_norm > 0, col_norm, torch.ones_like(col_norm))
    As = A_t / col_safe
    householder, tau = torch.geqrf(As)
    ncols = As.shape[1]
    R = torch.triu(householder[:ncols, :])
    z = torch.ormqr(householder, tau, rhs_t, left=True, transpose=True)[:ncols, 0]
    alpha, rank, eff_cond = _reduced_gpu_svd_solution(R, z, col_safe, rcond)
    residual = A_t @ alpha - rhs_t[:, 0]
    return (alpha, rank, eff_cond, residual)

def solve_global_alpha_streaming(sources, boundary, domain, q, K, rcond=GPU_BLOCK_RCOND, source_chunk=GLOBAL_SOURCE_CHUNK):
    """Memory-bounded global least squares with all-GPU TSQR plus SVD(R)."""
    sources = np.asarray(sources, dtype=np.float64).reshape(-1, 2)
    ncols = 1 + count_images_qK(q, K, domain=domain)
    col_sq = torch.zeros(ncols, device=DEVICE, dtype=DTYPE)
    rhs_norm2 = torch.zeros((), device=DEVICE, dtype=DTYPE)
    stream_t0 = time.perf_counter()
    for s0 in range(0, sources.shape[0], int(source_chunk)):
        A, rhs = build_global_basis_rhs_chunk_torch(sources[s0:s0 + int(source_chunk)], boundary, domain, q, K)
        col_sq += torch.sum(A * A, dim=0)
        rhs_norm2 += torch.sum(rhs * rhs)
        del A, rhs
    col_safe = torch.sqrt(torch.clamp(col_sq, min=0.0))
    col_safe = torch.where(col_safe > 0, col_safe, torch.ones_like(col_safe))
    R_aug = None
    for s0 in range(0, sources.shape[0], int(source_chunk)):
        A, rhs = build_global_basis_rhs_chunk_torch(sources[s0:s0 + int(source_chunk)], boundary, domain, q, K)
        augmented = torch.cat([A / col_safe, rhs], dim=1)
        householder, _ = torch.geqrf(augmented)
        p = augmented.shape[1]
        R_local = torch.triu(householder[:p, :])
        if R_aug is None:
            R_aug = R_local
        else:
            reduce_input = torch.cat([R_aug, R_local], dim=0)
            reduce_householder, _ = torch.geqrf(reduce_input)
            R_aug = torch.triu(reduce_householder[:p, :])
            del reduce_input, reduce_householder
        del A, rhs, augmented, householder
    if R_aug is None:
        raise RuntimeError('The global source set is empty.')
    R_scaled = R_aug[:-1, :-1]
    z = R_aug[:-1, -1]
    orthogonal_tail = R_aug[-1, -1]
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    stream_reduce_time = time.perf_counter() - stream_t0
    solve_t0 = time.perf_counter()
    alpha, rank, eff_cond = _reduced_gpu_svd_solution(R_scaled, z, col_safe, rcond)
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    reduced_solve_time = time.perf_counter() - solve_t0
    scaled_alpha = alpha * col_safe
    reduced_residual = R_scaled @ scaled_alpha - z
    residual_norm2 = torch.sum(reduced_residual * reduced_residual) + orthogonal_tail ** 2
    train_residual = float(torch.sqrt(torch.clamp(residual_norm2, min=0.0) / torch.clamp(rhs_norm2, min=1e-300)).detach().cpu())
    return {'alpha': alpha, 'rank': int(rank), 'eff_cond': float(eff_cond), 'train_residual': train_residual, 'stream_reduce_time': float(stream_reduce_time), 'gpu_svd_R_time': float(reduced_solve_time), 'train_time': float(stream_reduce_time + reduced_solve_time)}

def global_boundary_residual(model, sources, boundary, source_chunk=GLOBAL_SOURCE_CHUNK):
    num2 = 0.0
    den2 = 0.0
    for s0 in range(0, len(sources), int(source_chunk)):
        A, rhs = build_global_basis_rhs_chunk_torch(np.asarray(sources)[s0:s0 + int(source_chunk)], boundary, model.domain, model.q, model.K)
        residual = A @ model.alpha.reshape(-1, 1) - rhs
        num2 += float(torch.sum(residual * residual).detach().cpu())
        den2 += float(torch.sum(rhs * rhs).detach().cpu())
    return math.sqrt(num2 / max(den2, 1e-300))

def train_lgnn_global_gpu(domain, q, K, n_sources=N_SOURCE_MULTI_DEFAULT, n_boundary=BOUNDARY_POINTS, seed=SEED, sources=None, validation_sources=None, rcond=GPU_BLOCK_RCOND):
    """Train exactly one global [a0, alpha_1, ..., alpha_N] vector."""
    if sources is None:
        sources = fixed_global_source_set(domain, n_sources, seed=seed)
    else:
        sources = np.asarray(sources, dtype=np.float64).reshape(-1, 2)
    if validation_sources is None:
        validation_sources = fixed_global_source_set(domain, N_SOURCE_MULTI_VALIDATION, seed=seed + 7919, layout='sobol')
    boundary, _, _ = domain.sample_boundary(n_boundary)
    solved = solve_global_alpha_streaming(sources, boundary, domain, q, K, rcond=rcond)
    model = LGNNModel2D(domain, q=q, K=K, alpha=solved['alpha'], use_a0=True, alpha_mode='global')
    val_residual = global_boundary_residual(model, validation_sources, boundary)
    n_img = count_images_qK(q, K, domain=domain)
    return {**solved, 'model': model, 'N_qK': n_img, 'n_columns': 1 + n_img, 'actual_Ns': int(len(sources)), 'actual_val_sources': int(len(validation_sources)), 'val_residual': float(val_residual), 'build_time': solved['stream_reduce_time'], 'solve_time': solved['gpu_svd_R_time'], 'solver_backend': 'gpu_tsqr_svd_R', 'alpha_mode': 'global', 'source_policy': 'fixed_nested_global_sources'}

def _fft_cell_masks(domain, q, M):
    key = (domain.name, int(q), int(M), str(DEVICE), str(DTYPE))
    if key in _FFT_CELL_MASK_CACHE:
        return _FFT_CELL_MASK_CACHE[key]
    X, Y, _, mask, _ = cell_centered_grid(domain, int(M))
    xhat = tpack((X - domain.bbox_min[0]) / domain.L[0])
    yhat = tpack((Y - domain.bbox_min[1]) / domain.L[1])
    masks = []
    cells = []
    for rx in range(int(q)):
        xm = (xhat >= rx / q) & (xhat < (rx + 1) / q)
        if rx == q - 1:
            xm = (xhat >= rx / q) & (xhat <= 1.0)
        for ry in range(int(q)):
            ym = (yhat >= ry / q) & (yhat < (ry + 1) / q)
            if ry == q - 1:
                ym = (yhat >= ry / q) & (yhat <= 1.0)
            masks.append((xm & ym).to(dtype=DTYPE))
            cells.append((rx, ry))
    result = (torch.stack(masks, dim=0), cells, tpack(mask.astype(np.float64)))
    _FFT_CELL_MASK_CACHE[key] = result
    return result

def _build_virtual_source_flat_batch(f_map, sign):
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

def apply_partitioned_fft_global_batch(model, domain, M, source_batch, kernels_hat, sample_batch=FNO_INFER_BATCH, cell_batch=FFT_CELL_BATCH):
    """Global or cellwise coefficients; one convolution per query, no parity FFTs."""
    if int(M) != int(kernels_hat['M']):
        raise ValueError('Source grid and FFT plan disagree.')
    return apply_merged_image_fft_batch(model, domain, source_batch, kernels_hat, sample_batch=sample_batch)

def evaluate_distributed_source_fft(model, domain, M, grid_mode=FFT_GRID_MODE, reference_data=None):
    if grid_mode != 'cell':
        raise ValueError('Section 4.4 uses the cell-centered quadrature grid.')
    if reference_data is None:
        X, Y, _, mask_np, h = cell_centered_grid(domain, M)
        u_exact_np, f_np = manufactured_solution(domain, X, Y)
    else:
        X = reference_data['X']
        Y = reference_data['Y']
        mask_np = reference_data['mask']
        h = float(reference_data['h'])
        u_exact_np = reference_data['u_exact']
        f_np = reference_data['f']
    kernels_hat = build_partitioned_fft_kernels(model, domain, M, grid_mode=grid_mode)
    with torch.no_grad():
        u = apply_partitioned_fft_global_batch(model, domain, M, tpack(f_np).unsqueeze(0), kernels_hat, sample_batch=1)[0]
    del kernels_hat
    return (X, Y, npack(u), u_exact_np, f_np, mask_np, h)
