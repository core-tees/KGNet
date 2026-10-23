_LATTICE_META_CACHE = {}
_NONCONVEX_COMPLEMENT_CELL_CACHE = {}

def _polygon_is_nonconvex(domain, tolerance=1e-12):
    vertices = getattr(domain, 'vertices', None)
    if vertices is None or len(vertices) < 4:
        return False
    vertices = domain.normalize(np.asarray(vertices, dtype=np.float64))
    edge_a = np.roll(vertices, -1, axis=0) - vertices
    edge_b = np.roll(vertices, -2, axis=0) - np.roll(vertices, -1, axis=0)
    cross = edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0]
    scale = max(float(np.max(np.abs(cross))), 1.0)
    positive = np.any(cross > tolerance * scale)
    negative = np.any(cross < -tolerance * scale)
    return bool(positive and negative)

def _point_on_segment(a, b, point, tolerance=1e-12):
    cross = (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])
    if abs(float(cross)) > tolerance:
        return False
    return bool(np.all(point >= np.minimum(a, b) - tolerance) and np.all(point <= np.maximum(a, b) + tolerance))

def _segments_intersect(a, b, c, d, tolerance=1e-12):

    def orientation(p0, p1, p2):
        return (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
    o1 = orientation(a, b, c)
    o2 = orientation(a, b, d)
    o3 = orientation(c, d, a)
    o4 = orientation(c, d, b)
    proper_ab = o1 > tolerance and o2 < -tolerance or (o1 < -tolerance and o2 > tolerance)
    proper_cd = o3 > tolerance and o4 < -tolerance or (o3 < -tolerance and o4 > tolerance)
    if proper_ab and proper_cd:
        return True
    return _point_on_segment(a, b, c, tolerance) or _point_on_segment(a, b, d, tolerance) or _point_on_segment(c, d, a, tolerance) or _point_on_segment(c, d, b, tolerance)

def _normalized_cell_intersects_polygon(vertices, rx, ry, q):
    lower = np.asarray([rx / q, ry / q], dtype=np.float64)
    upper = np.asarray([(rx + 1) / q, (ry + 1) / q], dtype=np.float64)
    corners = np.asarray([[lower[0], lower[1]], [upper[0], lower[1]], [upper[0], upper[1]], [lower[0], upper[1]]], dtype=np.float64)
    if np.any(points_in_polygon(corners, vertices)):
        return True
    vertex_in_cell = (vertices[:, 0] >= lower[0]) & (vertices[:, 0] <= upper[0]) & (vertices[:, 1] >= lower[1]) & (vertices[:, 1] <= upper[1])
    if np.any(vertex_in_cell):
        return True
    for edge_index in range(len(vertices)):
        a = vertices[edge_index]
        b = vertices[(edge_index + 1) % len(vertices)]
        for side_index in range(4):
            c = corners[side_index]
            d = corners[(side_index + 1) % 4]
            if _segments_intersect(a, b, c, d):
                return True
    return False

def nonconvex_complement_cells(domain, q):
    """Interior q-cells whose closures are disjoint from a non-convex domain."""
    if not globals().get('NONCONVEX_AUXILIARY_IMAGES', False) or domain is None or int(q) <= 1 or (not _polygon_is_nonconvex(domain)):
        return np.empty((0, 2), dtype=np.int64)
    key = (str(domain.name), int(q))
    cached = _NONCONVEX_COMPLEMENT_CELL_CACHE.get(key)
    if cached is not None:
        return cached
    vertices = domain.normalize(np.asarray(domain.vertices, dtype=np.float64))
    cells = []
    for rx in range(int(q)):
        for ry in range(int(q)):
            if not _normalized_cell_intersects_polygon(vertices, rx, ry, int(q)):
                cells.append((rx, ry))
    result = np.asarray(cells, dtype=np.int64).reshape(-1, 2)
    _NONCONVEX_COMPLEMENT_CELL_CACHE[key] = result
    return result

def lattice_metadata_qK(q, K, dim=2, device=None, domain=None):
    """GPU cache for bounding-box images plus safe non-convex complement cells."""
    device = torch_device() if device is None else torch.device(device)
    domain_key = None if domain is None else str(domain.name)
    key = (int(q), int(K), int(dim), str(device), domain_key, bool(globals().get('NONCONVEX_AUXILIARY_IMAGES', False)))
    if key in _LATTICE_META_CACHE:
        return _LATTICE_META_CACHE[key]
    axes = [torch.arange(-int(K), int(q) + int(K), device=device, dtype=torch.long) for _ in range(int(dim))]
    grids = torch.meshgrid(*axes, indexing='ij')
    m_all = torch.stack([grid.reshape(-1) for grid in grids], dim=1)
    interior = torch.all((m_all >= 0) & (m_all <= int(q) - 1), dim=1)
    exterior_m = m_all[~interior]
    auxiliary_np = nonconvex_complement_cells(domain, q) if int(dim) == 2 else np.empty((0, int(dim)), dtype=np.int64)
    auxiliary_m = torch.as_tensor(auxiliary_np, device=device, dtype=torch.long)
    m = torch.cat([exterior_m, auxiliary_m], dim=0)
    is_auxiliary = torch.cat([torch.zeros(exterior_m.shape[0], device=device, dtype=torch.bool), torch.ones(auxiliary_m.shape[0], device=device, dtype=torch.bool)], dim=0)
    left_distance = torch.clamp(-m, min=0)
    right_distance = torch.clamp(m - (int(q) - 1), min=0)
    layer = torch.maximum(left_distance, right_distance).amax(dim=1)
    result = {'q': int(q), 'K': int(K), 'dim': int(dim), 'm': m, 'layer': layer, 'is_auxiliary': is_auxiliary, 'N_qK_base': int(exterior_m.shape[0]), 'N_auxiliary': int(auxiliary_m.shape[0]), 'N_qK': int(m.shape[0])}
    _LATTICE_META_CACHE[key] = result
    return result

def partitioned_cell_images_hat(source_hat, q, K, dim=2, return_metadata=True, domain=None):
    source_hat_t = tpack(source_hat).reshape(dim)
    y = float(q) * source_hat_t
    r = torch.clamp(torch.floor(y).to(torch.long), 0, int(q) - 1)
    theta = y - r.to(source_hat_t.dtype)
    lattice = lattice_metadata_qK(q, K, dim=dim, device=source_hat_t.device, domain=domain)
    m = lattice['m']
    parity = torch.remainder(m - r.view(1, dim), 2).to(torch.long)
    even = parity == 0
    y_m = torch.where(even, m.to(source_hat_t.dtype) + theta.view(1, dim), m.to(source_hat_t.dtype) + 1.0 - theta.view(1, dim))
    images = y_m / float(q)
    signs = torch.where(even, torch.ones_like(images), -torch.ones_like(images))
    taus = images - signs * source_hat_t.view(1, dim)
    weights = (2 ** torch.arange(dim, device=source_hat_t.device, dtype=torch.long)).view(1, dim)
    parity_ids = torch.sum(parity * weights, dim=1)
    meta = {'source_hat': source_hat_t, 'q': int(q), 'K': int(K), 'r': r, 'theta': theta, 'm': m, 'layer': lattice['layer'], 'is_auxiliary': lattice['is_auxiliary'], 'N_auxiliary': lattice['N_auxiliary'], 'tau': taus, 'sign': signs, 'parity_id': parity_ids, 'N_qK': int(images.shape[0])}
    return (images, meta) if return_metadata else images

def partitioned_cell_images_hat_batch(sources_hat, q, K, r_cell, domain=None):
    """Vectorized image coordinates for sources belonging to one q-cell."""
    sources_t = tpack(sources_hat).reshape(-1, 2)
    r_t = torch.as_tensor(r_cell, device=sources_t.device, dtype=torch.long).reshape(1, 2)
    source_r = torch.clamp(torch.floor(float(q) * sources_t).to(torch.long), 0, int(q) - 1)
    if not bool(torch.all(source_r == r_t)):
        raise RuntimeError('A cellwise image batch contains sources from different q-cells.')
    m = lattice_metadata_qK(q, K, dim=2, device=sources_t.device, domain=domain)['m']
    theta = float(q) * sources_t - r_t.to(sources_t.dtype)
    even = torch.remainder(m - r_t, 2) == 0
    y_m = torch.where(even.view(1, -1, 2), m.to(sources_t.dtype).view(1, -1, 2) + theta.view(-1, 1, 2), m.to(sources_t.dtype).view(1, -1, 2) + 1.0 - theta.view(-1, 1, 2))
    return (y_m / float(q), m)

def partitioned_cell_images_hat_mixed_batch(sources_hat, q, K, domain=None):
    """Images for an arbitrary batch; source-cell r is computed per source."""
    sources_t = tpack(sources_hat).reshape(-1, 2)
    r = torch.clamp(torch.floor(float(q) * sources_t).to(torch.long), 0, int(q) - 1)
    theta = float(q) * sources_t - r.to(sources_t.dtype)
    m = lattice_metadata_qK(q, K, dim=2, device=sources_t.device, domain=domain)['m']
    even = torch.remainder(m.view(1, -1, 2) - r[:, None, :], 2) == 0
    y_m = torch.where(even, m.to(sources_t.dtype).view(1, -1, 2) + theta[:, None, :], m.to(sources_t.dtype).view(1, -1, 2) + 1.0 - theta[:, None, :])
    return (y_m / float(q), r, m)

def count_images_qK(q, K, dim=2, domain=None):
    base = int((q + 2 * K) ** dim - q ** dim)
    if int(dim) == 2:
        base += int(nonconvex_complement_cells(domain, q).shape[0])
    return base

def check_exterior_images(domain, source, q, K):
    source_hat = domain.normalize(np.asarray(source).reshape(1, 2))[0]
    images_hat, _ = partitioned_cell_images_hat(source_hat, q=q, K=K, dim=2, domain=domain)
    images_phys = domain.denormalize(npack(images_hat))
    return not bool(np.any(domain.inside(images_phys)))
_tmp_source = np.array([0.38, 0.38])
