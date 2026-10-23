"""Checkpoint 6: shared definitions (geometry, coefficient families, loads, sources, seeds).

Every script of checkpoint 6 (KGNet-V, references, learned baselines, scoring) imports this
file so that all methods see bit-identical domains, coefficients, loads and sources.

Coordinates are those of Sun et al., J. Comput. Phys. 559 (2026) 114894, Eq. (43):
    Omega = {(r cos t, r sin t) : 0 <= r < 0.8 + 0.15 cos(5 t)}.
Box R (KGNet bounding box, evaluation grids, Geo-FNO grid): [-1, 1]^2 unless the pilot (G0 of
checkpoint 6) selects the tight box, in which case set BOX = TIGHT_BOX below and record it.

Variable-coefficient operator: L_a u = -div(a grad u), u = 0 on dOmega.
Liouville data: s = sqrt(a), q = Lap(s)/s, so that -div(a grad(v/s)) = s(-Lap v + q v).
"""
import math
import numpy as np

# ----------------------------------------------------------------------------- seeds
SEED_TEST_LOADS = 20261015       # 50 test loads
SEED_TEST_SOURCES = 20261016     # 1000 test point sources
SEED_H4_TEST = 20261017          # H4 test realizations (4 per (sigma, ell))
SEED_TUNING = 20261018           # tuning load, tuning sources, tuning H4 realization
SEED_TRAIN = 20261019            # learned-baseline training sets
SEED_VAL = 20261020              # learned-baseline validation sets
SEED_GEOFNO_EXTRA = (20261021, 20261022)  # two extra Geo-FNO seeds (as in the paper)

# ----------------------------------------------------------------------------- geometry
R0, R1, NPET = 0.8, 0.15, 5


def R_of_t(t):
    return R0 + R1 * np.cos(NPET * t)


def dR_of_t(t):
    return -R1 * NPET * np.sin(NPET * t)


def inside(x):
    x = np.asarray(x, float)
    r = np.hypot(x[..., 0], x[..., 1])
    t = np.arctan2(x[..., 1], x[..., 0])
    return r < R_of_t(t)


def _arclength_table(nf=400000):
    t = np.linspace(0.0, 2 * np.pi, nf + 1)
    ds = np.hypot(R_of_t(t), dR_of_t(t))
    s = np.concatenate([[0.0], np.cumsum(0.5 * (ds[1:] + ds[:-1]) * np.diff(t))])
    return t, s


_T_TAB, _S_TAB = _arclength_table()
PERIMETER = float(_S_TAB[-1])


def boundary_points(n, shift=0.5):
    """n points uniform in arclength on dOmega and outward unit normals."""
    s = (np.arange(n) + shift) * PERIMETER / n
    t = np.interp(s, _S_TAB, _T_TAB)
    R, Rp = R_of_t(t), dR_of_t(t)
    x = np.stack([R * np.cos(t), R * np.sin(t)], -1)
    tang = np.stack([Rp * np.cos(t) - R * np.sin(t), Rp * np.sin(t) + R * np.cos(t)], -1)
    tang /= np.linalg.norm(tang, axis=1)[:, None]
    return x, np.stack([tang[:, 1], -tang[:, 0]], -1)


def distance_to_boundary(x, n_fine=200000):
    from scipy.spatial import cKDTree
    tree = cKDTree(boundary_points(n_fine)[0])
    return tree.query(np.atleast_2d(x))[0]


_bp = boundary_points(200000)[0]
TIGHT_BOX = (float(_bp[:, 0].min()), float(_bp[:, 0].max()), float(_bp[:, 1].min()), float(_bp[:, 1].max()))
DEFAULT_BOX = (-1.0, 1.0, -1.0, 1.0)
BOX = DEFAULT_BOX   # (xmin, xmax, ymin, ymax); change only through the G0 decision
LAMBDA1 = 10.605    # first Dirichlet eigenvalue of -Lap on Omega (SW M=512: 10.6048; MFS/FFT: 10.6052)


def cell_grid(M, box=None):
    """Cell-centred M x M grid on the box: (points (M*M,2) row-major [iy, ix], in-domain mask (M,M), h)."""
    xmin, xmax, ymin, ymax = BOX if box is None else box
    hx, hy = (xmax - xmin) / M, (ymax - ymin) / M
    cx = xmin + (np.arange(M) + 0.5) * hx
    cy = ymin + (np.arange(M) + 0.5) * hy
    X, Y = np.meshgrid(cx, cy)
    pts = np.stack([X.ravel(), Y.ravel()], -1)
    return pts, inside(pts).reshape(M, M), (hx, hy)


def sample_interior(n, rng, min_dist=0.0):
    """Uniform rejection sampling in Omega, optionally at distance > min_dist from dOmega."""
    out = []
    while sum(len(o) for o in out) < n:
        p = rng.uniform(-0.96, 0.96, size=(4 * n, 2))
        p = p[inside(p)]
        if min_dist > 0:
            p = p[distance_to_boundary(p) > min_dist]
        out.append(p)
    return np.concatenate(out)[:n]


# ----------------------------------------------------------------------------- coefficient families
class Coefficient:
    """a(x), s(x) = sqrt(a), q(x) = Lap(s)/s, all closed form.  x: (..., 2) array."""

    def __init__(self, name, a, s, q, meta):
        self.name, self._a, self._s, self._q, self.meta = name, a, s, q, meta

    def a(self, x):
        return self._a(np.asarray(x, float))

    def s(self, x):
        return self._s(np.asarray(x, float))

    def q(self, x):
        return self._q(np.asarray(x, float))


def H_poly(theta):
    """H1 (theta = 1, JCP Eq. 43) and H2 (theta in {4, 16, 64}): a = 1 + theta x1^2."""
    th = float(theta)
    a = lambda x: 1.0 + th * x[..., 0] ** 2
    s = lambda x: np.sqrt(1.0 + th * x[..., 0] ** 2)
    q = lambda x: th / (1.0 + th * x[..., 0] ** 2) ** 2
    name = "H1" if th == 1.0 else f"H2_theta{th:g}"
    return Coefficient(name, a, s, q, dict(family="H1" if th == 1.0 else "H2", theta=th))


def H_osc(beta):
    """H3: s = 1 + beta sin(2 x1 + 1) cos(3 x2), a = s^2; q = -13 beta phi / s changes sign."""
    b = float(beta)
    phi = lambda x: np.sin(2 * x[..., 0] + 1) * np.cos(3 * x[..., 1])
    s = lambda x: 1.0 + b * phi(x)
    a = lambda x: s(x) ** 2
    q = lambda x: -13.0 * b * phi(x) / s(x)
    return Coefficient(f"H3_beta{b:g}", a, s, q, dict(family="H3", beta=b))


def H_random(sigma, ell, seed, n_features=256):
    """H4: smooth log-normal field a = exp(Z), Z = sigma sqrt(2/N) sum_j cos(w_j.x + p_j),
    w_j ~ N(0, ell^-2 I), p_j ~ U(0, 2 pi)  (random Fourier features of the squared-exponential
    covariance sigma^2 exp(-|d|^2 / (2 ell^2))).  s = exp(Z/2), q = Lap(Z)/2 + |grad Z|^2/4.
    C-infinity, so the Liouville transform is exact; contrast grows like exp(c sigma)."""
    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, 1.0 / ell, size=(n_features, 2))
    P = rng.uniform(0.0, 2 * np.pi, size=n_features)
    c = sigma * math.sqrt(2.0 / n_features)
    W2 = (W ** 2).sum(1)

    def Z(x):
        return c * np.cos(x @ W.T + P).sum(-1)

    def gradZ(x):
        return -c * np.sin(x @ W.T + P) @ W

    def lapZ(x):
        return -c * (np.cos(x @ W.T + P) * W2).sum(-1)

    a = lambda x: np.exp(Z(x))
    s = lambda x: np.exp(0.5 * Z(x))
    q = lambda x: 0.5 * lapZ(x) + 0.25 * (gradZ(x) ** 2).sum(-1)
    return Coefficient(f"H4_s{sigma:g}_l{ell:g}_seed{seed}", a, s, q,
                       dict(family="H4", sigma=sigma, ell=ell, seed=seed, n_features=n_features))


H4_SIGMAS = (0.5, 1.0, 2.0)
H4_ELLS = (0.25, 0.1)
H4_REALIZATIONS = 4


def h4_test_fields():
    out = []
    for i, (sg, ll) in enumerate([(s, l) for s in H4_SIGMAS for l in H4_ELLS]):
        for r in range(H4_REALIZATIONS):
            out.append(H_random(sg, ll, SEED_H4_TEST * 100 + 10 * i + r))
    return out


def all_test_coefficients():
    return ([H_poly(1.0)] + [H_poly(t) for t in (4.0, 16.0, 64.0)]
            + [H_osc(b) for b in (0.3, 0.6)] + h4_test_fields())


# ----------------------------------------------------------------------------- loads
SIDE = 2.0  # box side used to scale the load family (paper Appendix B.1 uses L_min of the box)


def load_family(n, seed):
    """Smooth loads f_s = beta_s + sum_l A_l exp(-(x-c)^2/(2 sx^2) - (y-c)^2/(2 sy^2)),
    1 <= n_s <= 5, beta ~ U(0.5,1.5), A ~ U(0.5,2.0), sigma ~ U(0.04, 0.14) * SIDE, centres uniform in
    Omega (paper Appendix B.1, Eq. (28), used here as the body force itself)."""
    rng = np.random.default_rng(seed)
    loads = []
    for _ in range(n):
        ns = int(rng.integers(1, 6))
        beta = rng.uniform(0.5, 1.5)
        A = rng.uniform(0.5, 2.0, ns)
        sx = rng.uniform(0.04, 0.14, ns) * SIDE
        sy = rng.uniform(0.04, 0.14, ns) * SIDE
        C = sample_interior(ns, rng)
        loads.append(dict(beta=beta, A=A, sx=sx, sy=sy, C=C))
    return loads


def eval_load(L, x):
    x = np.asarray(x, float)
    v = np.full(x.shape[:-1], L["beta"])
    for A, sx, sy, c in zip(L["A"], L["sx"], L["sy"], L["C"]):
        v = v + A * np.exp(-(x[..., 0] - c[0]) ** 2 / (2 * sx ** 2) - (x[..., 1] - c[1]) ** 2 / (2 * sy ** 2))
    return v


def jcp_load(x):
    """The load of Sun et al. Fig. 20: f = 1 + x1 + x2."""
    x = np.asarray(x, float)
    return 1.0 + x[..., 0] + x[..., 1]


def test_loads():
    return load_family(50, SEED_TEST_LOADS)


# ----------------------------------------------------------------------------- point sources
JCP_SOURCES = np.array([[0.0, 0.0], [-0.3, 0.3], [0.7, 0.2]])   # Sun et al. Fig. 19
NEAR_DISTANCE = 0.06            # 3% of the box side, the paper's "near" rule (15 on 500)
MASK_RADIUS = 3 * 2.0 / 128     # three cells of the M = 128 grid (paper: 11.72 on 500)
BANDS = (0.0, 0.008, 0.02, 0.06, 0.24, 1.0)  # paper bands (0,2],(2,5],(5,15],(15,60],(60,250] x 2/500


def test_sources():
    rng = np.random.default_rng(SEED_TEST_SOURCES)
    return sample_interior(1000, rng)


def phi(x, xi):
    """Free-space Laplace fundamental solution -ln|x - xi| / (2 pi); x (..., 2), xi (2,)."""
    d = np.asarray(x, float) - np.asarray(xi, float)
    return -np.log(np.hypot(d[..., 0], d[..., 1])) / (2 * np.pi)


CELL_LOG_C0 = math.pi / 4.0 - 1.5 - 0.5 * math.log(2.0)   # mean of ln r over the unit square


def phi_cell_average(h):
    """Average of Phi over a square cell of side h centred at the source (self value)."""
    return -(math.log(h) + CELL_LOG_C0) / (2 * np.pi)


def _F_log(x, y):
    """Antiderivative of ln(x^2 + y^2) in x and y (continuous, F(0,y)=F(x,0) limits handled)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    r2 = x * x + y * y
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(r2 > 0, x * y * np.log(np.where(r2 > 0, r2, 1.0)), 0.0)
        t2 = np.where(x != 0, x * x * np.arctan(y / np.where(x != 0, x, 1.0)), 0.0)
        t3 = np.where(y != 0, y * y * np.arctan(x / np.where(y != 0, y, 1.0)), 0.0)
    return t1 - 3 * x * y + t2 + t3


def phi_cell_mean(center, hx, hy, xi):
    """Exact mean of Phi(y - xi) over the cell [cx +- hx/2] x [cy +- hy/2] (xi may lie inside).
    Used for the cell that contains a point source, in KGNet-V and in the reference alike."""
    center = np.atleast_2d(center); xi = np.asarray(xi, float)
    x0 = center[:, 0] - hx / 2 - xi[0]; x1 = center[:, 0] + hx / 2 - xi[0]
    y0 = center[:, 1] - hy / 2 - xi[1]; y1 = center[:, 1] + hy / 2 - xi[1]
    I = _F_log(x1, y1) - _F_log(x0, y1) - _F_log(x1, y0) + _F_log(x0, y0)
    return -I / (4 * np.pi * hx * hy)


if __name__ == "__main__":
    # self-test: q against finite differences of s, contrasts, box, counts
    pts, mask, _ = cell_grid(256)
    x = pts[mask.ravel()]
    print("perimeter", round(PERIMETER, 6), "tight box", [round(v, 6) for v in TIGHT_BOX])
    for C in [H_poly(1), H_poly(64), H_osc(0.6), H_random(2.0, 0.1, 1), H_random(1.0, 0.25, 2)]:
        hh = 1e-4
        s0 = C.s(x)
        lap = sum(C.s(x + hh * e) + C.s(x - hh * e) - 2 * s0 for e in np.eye(2)) / hh ** 2
        err = np.max(np.abs(lap / s0 - C.q(x))) / np.max(np.abs(C.q(x)))
        a = C.a(x)
        print(f"{C.name:28s} q-check {err:.1e}  a in [{a.min():.3g}, {a.max():.3g}] contrast {a.max()/a.min():.3g}"
              f"  q in [{C.q(x).min():.3g}, {C.q(x).max():.3g}]  |a - s^2| {np.abs(a - s0**2).max():.1e}")
    src = test_sources()
    d = distance_to_boundary(src)
    print("sources", len(src), "near fraction", round(float((d < NEAR_DISTANCE).mean()), 3))
    print("test loads", len(test_loads()), "H4 test fields", len(h4_test_fields()))
