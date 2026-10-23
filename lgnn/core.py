"""LGNN numerical definitions mechanically extracted from the accepted frozen runtime."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ.setdefault(_key,'8')
import gc

import time

from dataclasses import dataclass

import math

import numpy as np

import torch

SEED = 2026

DTYPE = torch.float64

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def torch_device():
    return DEVICE

def tpack(x, device=None, dtype=torch.float64):
    device = DEVICE if device is None else device
    if torch.is_tensor(x):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(x, device=device, dtype=dtype)

def npack(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)

BOUNDARY_POINTS = 2000

N_SOURCE_MULTI_DEFAULT = 1024

N_SOURCE_MULTI_FALLBACK = N_SOURCE_MULTI_DEFAULT

MULTI_SOURCE_MODE = 'stratified'

MULTI_SOURCES_PER_CELL = 16

MULTI_VAL_SOURCES_PER_CELL = 4

GPU_BLOCK_RCOND = 1e-10

BOX_MFS_RCOND = 1e-12

BOX_MFS_ARNOLDI_MIN_ORDER = 128

BOX_MFS_ARNOLDI_MAX_ORDER = 768

BOX_MFS_ARNOLDI_OVERSAMPLE = 8

GPU_IMAGE_CHUNK = 128

GPU_CELL_BATCH_MAX = 4

GPU_DENSE_WORKSPACE_FRACTION = 0.12

GPU_DENSE_WORKSPACE_FACTOR = 6.0

GPU_STREAM_SOURCE_CHUNK_MAX = 16

GPU_STREAM_BOUNDARY_CHUNK = 1024

GPU_STREAM_MEMORY_FRACTION = 0.08

SECTION44_SOLVER = 'box_mfs_svd_arnoldi'

S_STAR = SECTION44_SOLVER

SECTION44_SOURCE_MEAN_RMS_MIN = 0.0001

LGNN_NUMPY_DTYPE = np.float64

@dataclass
class Domain2D:
    name: str
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    source_default: np.ndarray
    vertices: np.ndarray = None
    center: np.ndarray = None
    radius: float = None

    @property
    def L(self):
        return self.bbox_max - self.bbox_min

    def normalize(self, pts):
        pts = np.asarray(pts, dtype=np.float64)
        return (pts - self.bbox_min) / self.L

    def denormalize(self, pts_hat):
        pts_hat = np.asarray(pts_hat, dtype=np.float64)
        return self.bbox_min + pts_hat * self.L

    def inside(self, pts):
        pts = np.asarray(pts, dtype=np.float64)
        if self.name == 'circle':
            return np.sum((pts - self.center) ** 2, axis=-1) <= self.radius ** 2
        if self.name == 'square':
            return (pts[..., 0] >= self.bbox_min[0]) & (pts[..., 0] <= self.bbox_max[0]) & (pts[..., 1] >= self.bbox_min[1]) & (pts[..., 1] <= self.bbox_max[1])
        return points_in_polygon(pts, self.vertices)

    def sample_boundary(self, n):
        if self.name == 'circle':
            theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
            pts = np.column_stack([self.center[0] + self.radius * np.cos(theta), self.center[1] + self.radius * np.sin(theta)])
            normals = (pts - self.center) / self.radius
            return (pts, normals, np.array(['D'] * len(pts)))
        if self.name == 'square':
            verts = np.array([[self.bbox_min[0], self.bbox_min[1]], [self.bbox_max[0], self.bbox_min[1]], [self.bbox_max[0], self.bbox_max[1]], [self.bbox_min[0], self.bbox_max[1]]], dtype=np.float64)
        else:
            verts = self.vertices
        return sample_polygon_boundary(verts, n)

    def sample_sources(self, n, min_dist=15.0, seed=SEED):
        if n == 1:
            return self.source_default.reshape(1, 2).astype(np.float64)
        rng = np.random.default_rng(seed + hash(self.name) % 997)
        pts = []
        lower, upper = (self.bbox_min, self.bbox_max)
        attempts = 0
        while len(pts) < n and attempts < 500000:
            attempts += 1
            p = lower + rng.random(2) * (upper - lower)
            if self.inside(p.reshape(1, 2))[0]:
                if self.name == 'circle':
                    if self.radius - np.linalg.norm(p - self.center) < min_dist:
                        continue
                pts.append(p)
        if len(pts) < n:
            raise RuntimeError(f'Could not sample {n} sources in {self.name}.')
        return np.asarray(pts)

    def sample_sources_stratified(self, q, sources_per_cell, seed=SEED, cell_eps=1e-06, max_batches=2000):
        """Sample an equal number of sources in each occupied normalized q-cell."""
        stable_offset = sum(((i + 1) * ord(ch) for i, ch in enumerate(self.name))) % 997
        rng = np.random.default_rng(seed + stable_offset)
        per_cell = int(sources_per_cell)
        if per_cell <= 0:
            raise ValueError('sources_per_cell must be positive.')
        blocks = []
        counts = np.zeros((q, q), dtype=np.int64)
        for ry in range(q):
            for rx in range(q):
                lo = np.array([rx / q, ry / q], dtype=np.float64) + cell_eps
                hi = np.array([(rx + 1) / q, (ry + 1) / q], dtype=np.float64) - cell_eps
                if np.any(hi <= lo):
                    continue
                accepted = []
                batch = max(64, 4 * per_cell)
                for _ in range(max_batches):
                    cand_hat = rng.uniform(lo, hi, size=(batch, 2))
                    cand = self.denormalize(cand_hat)
                    inside = self.inside(cand)
                    if np.any(inside):
                        accepted.extend(cand[inside].tolist())
                    if len(accepted) >= per_cell:
                        break
                if accepted:
                    take = np.asarray(accepted[:per_cell], dtype=np.float64)
                    blocks.append(take)
                    counts[ry, rx] = take.shape[0]
        if not blocks:
            raise RuntimeError(f'No stratified source samples were generated in {self.name}.')
        return (np.vstack(blocks), counts)

    def grid(self, M):
        x = np.linspace(self.bbox_min[0], self.bbox_max[0], M)
        y = np.linspace(self.bbox_min[1], self.bbox_max[1], M)
        X, Y = np.meshgrid(x, y, indexing='xy')
        pts = np.column_stack([X.ravel(), Y.ravel()])
        mask = self.inside(pts).reshape(M, M)
        h = max(self.L) / (M - 1)
        return (X, Y, pts, mask, h)

def points_in_polygon(points, vertices):
    points = np.asarray(points, dtype=np.float64)
    x = points[..., 0]
    y = points[..., 1]
    verts = np.asarray(vertices, dtype=np.float64)
    inside = np.zeros(points.shape[:-1], dtype=bool)
    j = len(verts) - 1
    for i in range(len(verts)):
        xi, yi = verts[i]
        xj, yj = verts[j]
        intersect = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-300) + xi)
        inside ^= intersect
        j = i
    return inside

def sample_polygon_boundary(vertices, n):
    verts = np.asarray(vertices, dtype=np.float64)
    edges = np.roll(verts, -1, axis=0) - verts
    lens = np.linalg.norm(edges, axis=1)
    total = lens.sum()
    counts = np.maximum(1, np.floor(n * lens / total).astype(int))
    while counts.sum() < n:
        counts[np.argmax(lens / counts)] += 1
    while counts.sum() > n:
        idx = np.argmax(counts)
        if counts[idx] > 1:
            counts[idx] -= 1
        else:
            break
    pts = []
    normals = []
    types = []
    area = 0.5 * np.sum(verts[:, 0] * np.roll(verts[:, 1], -1) - verts[:, 1] * np.roll(verts[:, 0], -1))
    ccw = area > 0
    for i, c in enumerate(counts):
        p0 = verts[i]
        e = edges[i]
        for t in np.linspace(0.0, 1.0, c, endpoint=False):
            pts.append(p0 + t * e)
            if ccw:
                nrm = np.array([e[1], -e[0]]) / np.linalg.norm(e)
            else:
                nrm = np.array([-e[1], e[0]]) / np.linalg.norm(e)
            normals.append(nrm)
            types.append('D')
    return (np.asarray(pts), np.asarray(normals), np.asarray(types))

def make_domains():
    bbox_min = np.array([0.0, 0.0])
    bbox_max = np.array([500.0, 500.0])
    square = Domain2D(name='square', bbox_min=bbox_min, bbox_max=bbox_max, source_default=np.array([380.0, 280.0]))
    circle = Domain2D(name='circle', bbox_min=bbox_min, bbox_max=bbox_max, center=np.array([250.0, 250.0]), radius=250.0, source_default=np.array([380.0, 280.0]))
    triangle = Domain2D(name='triangle', bbox_min=bbox_min, bbox_max=bbox_max, vertices=np.array([[0.0, 0.0], [500.0, 0.0], [0.0, 500.0]], dtype=np.float64), source_default=np.array([43.0, 167.0]))
    heptagon = Domain2D(name='heptagon', bbox_min=bbox_min, bbox_max=bbox_max, vertices=np.array([[250.0, 50.0], [400.0, 100.0], [480.0, 300.0], [400.0, 480.0], [200.0, 450.0], [50.0, 350.0], [80.0, 150.0]], dtype=np.float64), source_default=np.array([303.0, 247.0]))
    engine_bracket = Domain2D(name='engine_bracket', bbox_min=bbox_min, bbox_max=bbox_max, vertices=np.array([[40.0, 110.0], [80.0, 55.0], [170.0, 30.0], [350.0, 40.0], [440.0, 100.0], [475.0, 175.0], [475.0, 235.0], [360.0, 235.0], [335.0, 175.0], [280.0, 135.0], [200.0, 120.0], [145.0, 145.0], [115.0, 205.0], [115.0, 300.0], [150.0, 365.0], [220.0, 395.0], [300.0, 385.0], [350.0, 345.0], [365.0, 285.0], [475.0, 285.0], [475.0, 350.0], [435.0, 425.0], [340.0, 475.0], [170.0, 480.0], [75.0, 430.0], [30.0, 340.0]], dtype=np.float64), source_default=np.array([72.0, 255.0]))
    return {d.name: d for d in [circle, square, triangle, heptagon, engine_bracket]}

DOMAINS = make_domains()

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

def count_images_qK(q, K, dim=2, domain=None):
    base = int((q + 2 * K) ** dim - q ** dim)
    if int(dim) == 2:
        base += int(nonconvex_complement_cells(domain, q).shape[0])
    return base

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

def source_cell_indices(domain, sources_phys, q):
    sources_hat = domain.normalize(sources_phys)
    cells = np.floor(float(q) * sources_hat).astype(np.int64)
    return np.clip(cells, 0, int(q) - 1)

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

def cell_centered_grid(domain, M):
    Lx, Ly = domain.L
    x = domain.bbox_min[0] + (np.arange(M) + 0.5) * Lx / M
    y = domain.bbox_min[1] + (np.arange(M) + 0.5) * Ly / M
    X, Y = np.meshgrid(x, y, indexing='xy')
    pts = np.column_stack([X.reshape(-1), Y.reshape(-1)])
    mask = domain.inside(pts).reshape(M, M)
    h = max(Lx, Ly) / M
    return (X, Y, pts, mask, h)

def exterior_m_list(q, K, domain=None):
    """Actual ordered image-cell list, including safe non-convex cells."""
    metadata = lattice_metadata_qK(q, K, dim=2, device=torch.device('cpu'), domain=domain)
    return np.asarray(metadata['m'].cpu(), dtype=np.int64)

SECTION45_GAUSSIAN_MAX = 5

SECTION45_GAUSSIAN_SIGMA_RANGE = (0.04, 0.14)

SECTION45_GAUSSIAN_AMPLITUDE_RANGE = (0.5, 2.0)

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

BOUNDARY_POINTS = 2000
S_STAR = 'box_mfs_svd_arnoldi'
torch.set_default_dtype(torch.float64)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
