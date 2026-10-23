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
