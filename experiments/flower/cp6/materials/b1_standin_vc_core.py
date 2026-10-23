"""Decision experiment core: variable-coefficient Dirichlet problem on the JCP flower domain.

    -div(a grad u) = f in Omega,  u = g on dOmega,
    Omega = {r < 0.8 + 0.15 cos(5 theta)}  (Sun et al., JCP 559 (2026) 114894, Eq. (43)).

Methods
  B1-V : Liouville transform v = s u, s = sqrt(a), q = Lap(s)/s, then the second-kind equation
         (I + S0 q) v = S0(f/s) + H[s g], with S0 supplied by B1 (FFT Newton potential + MFS correction).
         S0 is built once per geometry and reused for every coefficient field.
  B2   : Shortley-Weller (cell centred) discretisation of -div(a grad u), new sparse LU for every a.
  B2-L : same Liouville equation, but S0 replaced by the Shortley-Weller Laplace LU (built once per
         geometry): (I + L_h^{-1} Q) v = L_h^{-1} F.  Classical reuse baseline.

Conventions follow checkpoint-2 B1/B2 code (section472_wp2.py): midpoint Newton potential with
square-cell self term, 4x4 Lagrange trace with two ghost cells, MFS pseudo-inverse with SVD cut 1e-12,
4*Ns collocation points, Shortley-Weller with SuperLU(COLAMD).
"""
import math
import time
import numpy as np
import scipy.fft as sfft
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import splu, LinearOperator, gmres

CELL_LOG_C0 = math.pi / 4.0 - 1.5 - 0.5 * math.log(2.0)
FFT_WORKERS = 1
SVD_TOL = 1e-12

# ----------------------------------------------------------------------------- geometry
R0, R1, NPET = 0.8, 0.15, 5


def Rfun(t):
    return R0 + R1 * np.cos(NPET * t)


def dRfun(t):
    return -R1 * NPET * np.sin(NPET * t)


def inside(x):
    x = np.asarray(x)
    r = np.hypot(x[..., 0], x[..., 1])
    t = np.arctan2(x[..., 1], x[..., 0])
    return r < Rfun(t)


def _arclength_table(nf=400000):
    t = np.linspace(0.0, 2 * np.pi, nf + 1)
    ds = np.hypot(Rfun(t), dRfun(t))
    s = np.concatenate([[0.0], np.cumsum(0.5 * (ds[1:] + ds[:-1]) * np.diff(t))])
    return t, s


T_TAB, S_TAB = _arclength_table()
PERIM = float(S_TAB[-1])


def curve(n, shift=0.5):
    """n points uniform in arclength, outward unit normals."""
    s = (np.arange(n) + shift) * PERIM / n
    t = np.interp(s, S_TAB, T_TAB)
    R, Rp = Rfun(t), dRfun(t)
    x = np.stack([R * np.cos(t), R * np.sin(t)], -1)
    tang = np.stack([Rp * np.cos(t) - R * np.sin(t), Rp * np.sin(t) + R * np.cos(t)], -1)
    tang /= np.linalg.norm(tang, axis=1)[:, None]
    nrm = np.stack([tang[:, 1], -tang[:, 0]], -1)
    return x, nrm


FINE_BOUNDARY, _ = curve(20000)


def phi(x, z):
    d = x[:, None, :] - z[None, :, :]
    return -np.log(np.sqrt((d ** 2).sum(-1))) / (2 * np.pi)


# ----------------------------------------------------------------------------- grid
class Grid:
    def __init__(self, M, xmin=-1.0, L=2.0):
        self.M, self.xmin, self.L = int(M), float(xmin), float(L)
        self.h = L / M
        c = xmin + (np.arange(M) + 0.5) * self.h
        X, Y = np.meshgrid(c, c)  # [iy, ix]
        self.pts = np.stack([X.ravel(), Y.ravel()], -1)
        self.mask = inside(self.pts).reshape(M, M)
        self.active = np.flatnonzero(self.mask.ravel())
        self.xa = self.pts[self.active]
        self.n = len(self.active)


# ----------------------------------------------------------------------------- B1 operator S0
FAST_PAD = True  # pad to an FFT-friendly length >= 2P (checkpoint B1 used exactly 2P)


def pad_len(grid):
    P = grid.M + 4
    return sfft.next_fast_len(2 * P, real=True) if FAST_PAD else 2 * P


def lag_kernel_hat(grid):
    P = grid.M + 4
    Lp = pad_len(grid)
    idx = np.arange(Lp)
    lag = np.where(idx <= Lp // 2, idx, idx - Lp).astype(float)
    r = grid.h * np.sqrt(lag[:, None] ** 2 + lag[None, :] ** 2)
    with np.errstate(divide="ignore"):
        K = -np.log(r) / (2 * np.pi)
    K[0, 0] = -(math.log(grid.h) + CELL_LOG_C0) / (2 * np.pi)
    return sfft.rfft2(K, workers=FFT_WORKERS)


def trace_matrix(grid, xb):
    """4x4 tensor Lagrange interpolation from the extended (M+4)^2 cell grid to points xb."""
    P = grid.M + 4
    axes = []
    for axis in range(2):
        pos = (xb[:, axis] - grid.xmin) / grid.h - 0.5 + 2
        left = np.clip(np.floor(pos).astype(int) - 1, 0, P - 4)
        nodes = left[:, None] + np.arange(4)[None]
        w = np.ones((len(xb), 4))
        for j in range(4):
            for k in range(4):
                if j != k:
                    w[:, j] *= (pos - nodes[:, k]) / (j - k)
        axes.append((nodes, w))
    (nx, wx), (ny, wy) = axes
    rows, cols, vals = [], [], []
    for iy in range(4):
        for ix in range(4):
            rows.append(np.arange(len(xb)))
            cols.append(ny[:, iy] * P + nx[:, ix])
            vals.append(wy[:, iy] * wx[:, ix])
    return coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(len(xb), P * P)).tocsr()


def mfs_exterior(Ns, eta):
    base, nrm = curve(Ns, shift=0.0)
    off = eta * PERIM / Ns
    z = base + off * nrm
    if np.any(inside(z)):
        return None
    dmin = np.sqrt(((z[:, None, :] - FINE_BOUNDARY[None, ::4, :]) ** 2).sum(-1)).min(1)
    if np.any(dmin < 0.5 * off):  # fold-over in concave petals
        return None
    return z


def mfs_factor(Ns, eta):
    z = mfs_exterior(Ns, eta)
    if z is None:
        return None
    xb, _ = curve(4 * Ns, shift=0.5)
    A = np.concatenate([phi(xb, z), np.ones((len(xb), 1))], 1)
    scales = np.linalg.norm(A, axis=0)
    U, s, Vh = np.linalg.svd(A / scales[None], full_matrices=False)
    keep = s / s[0] > SVD_TOL
    Pinv = ((Vh[keep].T / s[keep][None]) / scales[:, None]) @ U[:, keep].T
    return dict(Ns=Ns, eta=eta, z=z, xb=xb, P=Pinv, rank=int(keep.sum()), cond=float(s[0] / s[-1]))


class B1Operator:
    """S0 g = N g + H[-(N g)|dOmega] on active cells;  H[phi_b] from data at collocation points."""

    def __init__(self, grid, Ns, eta):
        t0 = time.perf_counter()
        self.grid = grid
        self.fac = mfs_factor(Ns, eta)
        if self.fac is None:
            raise ValueError("invalid MFS source layout")
        self.khat = lag_kernel_hat(grid)
        self.T = trace_matrix(grid, self.fac["xb"])
        Ns = len(self.fac["z"])
        self.B = np.empty((grid.n, Ns + 1))
        for i0 in range(0, grid.n, 8192):
            self.B[i0:i0 + 8192, :-1] = phi(grid.xa[i0:i0 + 8192], self.fac["z"])
        self.B[:, -1] = 1.0
        self.setup_s = time.perf_counter() - t0
        self.napply = 0

    def newton(self, g):
        """g: (n,) or (n,k) on active cells -> extended potential (k, P, P)."""
        G = self.grid
        M, P = G.M, G.M + 4
        g2 = g.reshape(G.n, -1)
        k = g2.shape[1]
        Lp = pad_len(G)
        pad = np.zeros((k, Lp, Lp))
        full = np.zeros((k, M * M))
        full[:, G.active] = g2.T
        pad[:, 2:2 + M, 2:2 + M] = full.reshape(k, M, M)
        out = sfft.irfft2(sfft.rfft2(pad, workers=FFT_WORKERS) * self.khat[None], s=(Lp, Lp),
                          workers=FFT_WORKERS)[:, :P, :P]
        return out * G.h ** 2

    def S0(self, g):
        G = self.grid
        M = G.M
        shape = g.shape
        p = self.newton(g)  # (k,P,P)
        k = p.shape[0]
        trace = self.T @ p.reshape(k, -1).T  # (nb,k)
        alpha = -(self.fac["P"] @ trace)  # (Ns+1,k)
        pin = p[:, 2:2 + M, 2:2 + M].reshape(k, -1)[:, G.active].T  # (n,k)
        self.napply += k
        return (pin + self.B @ alpha).reshape(shape)

    def H(self, phib):
        return self.B @ (self.fac["P"] @ phib)


# ----------------------------------------------------------------------------- Shortley-Weller
DIRS = np.array([(1, 0), (-1, 0), (0, 1), (0, -1)])


class SWGeometry:
    """Neighbour indices / arms / boundary intersection points; coefficient independent."""

    def __init__(self, grid):
        t0 = time.perf_counter()
        M, h = grid.M, grid.h
        iy, ix = np.divmod(grid.active, M)
        lookup = -np.ones(M * M, dtype=np.int64)
        lookup[grid.active] = np.arange(grid.n)
        n = grid.n
        self.nbr = np.empty((n, 4), dtype=np.int64)
        self.arm = np.full((n, 4), h)
        self.bpt = np.full((n, 4, 2), np.nan)
        for k, (dx, dy) in enumerate(DIRS):
            nx, ny = ix + dx, iy + dy
            ok = (nx >= 0) & (nx < M) & (ny >= 0) & (ny < M)
            j = np.full(n, -1, dtype=np.int64)
            j[ok] = lookup[ny[ok] * M + nx[ok]]
            self.nbr[:, k] = j
            cut = np.flatnonzero(j < 0)
            P = grid.xa[cut]
            d = np.array([dx, dy], float)
            lo, hi = np.zeros(len(cut)), np.ones(len(cut))
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                ins = inside(P + (mid * h)[:, None] * d)
                lo = np.where(ins, mid, lo)
                hi = np.where(ins, hi, mid)
            tt = 0.5 * (lo + hi)
            self.arm[cut, k] = tt * h
            self.bpt[cut, k] = P + (tt * h)[:, None] * d
        self.collapsed = self.arm.min(1) < 1e-8 * h
        self.grid = grid
        self.setup_s = time.perf_counter() - t0

    def assemble(self, afun, gfun, rhs, diag_extra=None):
        """-div(a grad u) (+ diag_extra u) = rhs ; u = gfun on dOmega.  Returns CSR matrix, rhs."""
        G = self.grid
        n = G.n
        rows, cols, vals = [], [], []
        diag = np.zeros(n)
        b = rhs.copy()
        for kR, kL in ((0, 1), (2, 3)):
            hR, hL = self.arm[:, kR], self.arm[:, kL]
            den = 2.0 / (hR + hL)
            for k, hk in ((kR, hR), (kL, hL)):
                mid = G.xa + (0.5 * hk)[:, None] * DIRS[k]
                c = den * afun(mid) / hk
                diag += c
                inn = self.nbr[:, k] >= 0
                rows.append(np.flatnonzero(inn))
                cols.append(self.nbr[inn, k])
                vals.append(-c[inn])
                bd = np.flatnonzero(~inn)
                if len(bd):
                    b[bd] += c[bd] * gfun(self.bpt[bd, k])
        if diag_extra is not None:
            diag = diag + diag_extra
        rows.append(np.arange(n))
        cols.append(np.arange(n))
        vals.append(diag)
        r, c, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
        if self.collapsed.any():
            bad = self.collapsed
            keep = ~bad[r]
            r, c, v = r[keep], c[keep], v[keep]
            ids = np.flatnonzero(bad)
            r = np.concatenate([r, ids]); c = np.concatenate([c, ids]); v = np.concatenate([v, np.ones(len(ids))])
            b[ids] = gfun(G.xa[ids])
        A = coo_matrix((v, (r, c)), shape=(n, n)).tocsc()
        return A, b


def lu(A):
    return splu(A, permc_spec="COLAMD")


# ----------------------------------------------------------------------------- Krylov helper
def run_gmres(matvec, b, rtol, restart=200, maxcycles=5):
    n = len(b)
    count = [0]

    def mv(x):
        count[0] += 1
        return matvec(x)

    op = LinearOperator((n, n), matvec=mv, dtype=float)
    hist = []
    x, info = gmres(op, b, rtol=rtol, atol=0.0, restart=restart, maxiter=maxcycles,
                    callback=lambda r: hist.append(float(r)), callback_type="pr_norm")
    return x, info, count[0], hist
