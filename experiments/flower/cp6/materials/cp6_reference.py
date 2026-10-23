"""Checkpoint 6: reference solutions (CPU, scipy).  Not a baseline; used only to score methods.

Discretisation: cell-centred Shortley-Weller finite differences of -div(a grad u) on the box,
with a evaluated at arm midpoints and boundary values at the exact arm/boundary intersections,
solved by SuperLU (COLAMD).  The reference grid is an ODD multiple r of the evaluation grid M,
so every evaluation cell centre is a reference cell centre (no interpolation):
    M = 64  -> r = 15 (M_ref = 960),   check grid r = 13 (832)
    M = 128 -> r = 9  (M_ref = 1152),  check grid r = 7  (896)
The resolution of a reference is the max difference between the r and the check grid on the
evaluation points; method errors below it are reported as "below reference resolution".

Distributed load:   -div(a grad u) = f,  u = 0 on dOmega.
Point source xi:    corrector C_a := G_a - Phi(x - xi)/(s(x) s(xi)) solves
                    -div(a grad C_a) = -s(x) q(x) Phi(x - xi)/s(xi)   in Omega,
                    C_a = -Phi(x - xi)/(s(x) s(xi))                     on dOmega,
                    with the exact cell mean of Phi in the cell containing xi.
"""
import time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
import cp6_definitions as D

DIRS = np.array([(1, 0), (-1, 0), (0, 1), (0, -1)])
REF_FACTOR = {64: (15, 13), 128: (9, 7)}


class SWReference:
    def __init__(self, M):
        t0 = time.perf_counter()
        self.M = M
        self.pts, self.mask, (self.hx, self.hy) = D.cell_grid(M)
        self.active = np.flatnonzero(self.mask.ravel())
        self.xa = self.pts[self.active]
        n = len(self.active)
        iy, ix = np.divmod(self.active, M)
        lookup = -np.ones(M * M, dtype=np.int64)
        lookup[self.active] = np.arange(n)
        hstep = np.array([self.hx, self.hx, self.hy, self.hy])
        self.nbr = np.empty((n, 4), dtype=np.int64)
        self.arm = np.tile(hstep, (n, 1))
        self.bpt = np.full((n, 4, 2), np.nan)
        for k, (dx, dy) in enumerate(DIRS):
            nx, ny = ix + dx, iy + dy
            ok = (nx >= 0) & (nx < M) & (ny >= 0) & (ny < M)
            j = np.full(n, -1, dtype=np.int64)
            j[ok] = lookup[ny[ok] * M + nx[ok]]
            self.nbr[:, k] = j
            cut = np.flatnonzero(j < 0)
            P = self.xa[cut]
            step = hstep[k] * np.array([dx, dy], float)
            lo, hi = np.zeros(len(cut)), np.ones(len(cut))
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                ins = D.inside(P + mid[:, None] * step)
                lo = np.where(ins, mid, lo)
                hi = np.where(ins, hi, mid)
            tt = 0.5 * (lo + hi)
            self.arm[cut, k] = tt * hstep[k]
            self.bpt[cut, k] = P + tt[:, None] * step
        self.collapsed = self.arm.min(1) < 1e-8 * min(self.hx, self.hy)
        self.setup_s = time.perf_counter() - t0
        self.lu, self.coef_name = None, None

    def factor(self, coef):
        """Assemble -div(a grad .) for this coefficient and factorise (once per coefficient)."""
        t0 = time.perf_counter()
        n = len(self.active)
        rows, cols, vals = [], [], []
        diag = np.zeros(n)
        self._bcoef = []   # (rows, k, c) for boundary contributions
        for kR, kL in ((0, 1), (2, 3)):
            hR, hL = self.arm[:, kR], self.arm[:, kL]
            den = 2.0 / (hR + hL)
            for k, hk in ((kR, hR), (kL, hL)):
                mid = self.xa + (0.5 * hk)[:, None] * DIRS[k]
                c = den * coef.a(mid) / hk
                diag += c
                inn = self.nbr[:, k] >= 0
                rows.append(np.flatnonzero(inn)); cols.append(self.nbr[inn, k]); vals.append(-c[inn])
                bd = np.flatnonzero(~inn)
                self._bcoef.append((bd, k, c[bd]))
        rows.append(np.arange(n)); cols.append(np.arange(n)); vals.append(diag)
        r, c, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
        if self.collapsed.any():
            keep = ~self.collapsed[r]
            ids = np.flatnonzero(self.collapsed)
            r = np.concatenate([r[keep], ids]); c = np.concatenate([c[keep], ids]); v = np.concatenate([v[keep], np.ones(len(ids))])
        A = coo_matrix((v, (r, c)), shape=(n, n)).tocsc()
        self.lu = splu(A, permc_spec="COLAMD")
        self.coef, self.coef_name = coef, coef.name
        self.factor_s = time.perf_counter() - t0
        return self

    def _rhs(self, f_cells, g):
        b = np.array(f_cells, float, copy=True)
        for bd, k, c in self._bcoef:
            if len(bd):
                b[bd] += c * g(self.bpt[bd, k])
        if self.collapsed.any():
            ids = np.flatnonzero(self.collapsed)
            b[ids] = g(self.xa[ids])
        return b

    def solve_load(self, f):
        """f: callable on points.  Returns u on the active cells (u = 0 on dOmega)."""
        return self.lu.solve(self._rhs(f(self.xa), lambda x: np.zeros(len(x))))

    def solve_corrector(self, xi):
        """Variable-coefficient corrector C_a(., xi) on the active cells."""
        coef = self.coef
        s_xi = float(coef.s(np.asarray(xi)[None])[0])
        Phi = D.phi(self.xa, xi)
        icell = self.cell_of(xi)
        if icell >= 0:
            Phi[icell] = D.phi_cell_mean(self.xa[icell], self.hx, self.hy, xi)[0]
        f = -coef.s(self.xa) * coef.q(self.xa) * Phi / s_xi
        g = lambda x: -D.phi(x, xi) / (coef.s(x) * s_xi)
        return self.lu.solve(self._rhs(f, g))

    def cell_of(self, xi):
        xmin, _, ymin, _ = D.BOX
        ix = int((xi[0] - xmin) // self.hx); iy = int((xi[1] - ymin) // self.hy)
        flat = iy * self.M + ix
        pos = np.searchsorted(self.active, flat)
        return int(pos) if pos < len(self.active) and self.active[pos] == flat else -1

    def restrict(self, values, M_eval):
        """Values on this grid's active cells -> values at the active cells of the M_eval grid
        (exact: odd refinement factor, coincident centres)."""
        r = self.M // M_eval
        assert r * M_eval == self.M and r % 2 == 1, "reference grid must be an odd multiple"
        full = np.full(self.M * self.M, np.nan); full[self.active] = values
        full = full.reshape(self.M, self.M)[r // 2::r, r // 2::r]
        _, mask_e, _ = D.cell_grid(M_eval)
        out = full.ravel()[mask_e.ravel()]
        if np.isnan(out).any():
            raise RuntimeError("an evaluation cell centre is outside the reference domain")
        return out


if __name__ == "__main__":
    # smoke test at a small odd factor: H1, JCP load and the three JCP sources, M_eval = 64
    import sys
    Me = 64
    for r in (5, 7):
        ref = SWReference(r * Me).factor(D.H_poly(1.0))
        u = ref.restrict(ref.solve_load(D.jcp_load), Me)
        C = [ref.restrict(ref.solve_corrector(xi), Me) for xi in D.JCP_SOURCES]
        if r == 5:
            u5, C5 = u, C
        print(f"r={r} M_ref={r*Me} n={len(ref.active)} setup {ref.setup_s:.2f}s factor {ref.factor_s:.2f}s")
    print("load: max|u7-u5|/max|u| =", np.abs(u - u5).max() / np.abs(u).max())
    for k in range(3):
        print("source", D.JCP_SOURCES[k], "corrector diff/max:", np.abs(C[k] - C5[k]).max() / np.abs(C[k]).max())
