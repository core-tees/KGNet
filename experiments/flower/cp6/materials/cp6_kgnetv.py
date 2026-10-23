"""Checkpoint 6: KGNet-V, the variable-coefficient layer on top of a fitted (constant-coefficient)
KGNet Laplace model.  PyTorch, runs on the GPU if the tensors are on the GPU.

The KGNet model is NOT refitted.  You supply two callables from your kgnet package:

    S0_apply(g)            g: (B, n) tensor on the in-domain cells of the M x M grid (row-major
                           [iy, ix] order of cp6_definitions.cell_grid).  Returns the volume term of
                           Algorithm 2 (single convolution, including alpha_0 * integral), i.e. the
                           KGNet approximation of the Dirichlet solution operator S0 applied to g.
    corrector0(xi, X)      xi: (S, 2) sources, X: (n, 2) receivers.  Returns the KGNet corrector
                           C0_hat(X, xi) = alpha_0 + sum_m alpha_{r,m} Phi(X - xi^m)   (no Phi(X - xi)),
                           shape (S, n), from Eq. (11).

With s = sqrt(a), q = Lap(s)/s (closed form, cp6_definitions), KGNet-V solves

    distributed load:  (I + S0 q) v = S0(f / s),          u = v / s                       (g = 0)
    point source xi:   G0 = Phi(. - xi) + C0_hat(., xi)   (Phi replaced by its exact cell mean
                                                            in the cell containing xi)
                       (I + S0 q) Dv = -S0(q G0)
                       G_a = (G0 + Dv) / (s(x) s(xi)),   C_a = (C0_hat + Dv) / (s(x) s(xi))

by restarted GMRES, batched over loads or sources.  Nothing is trained per coefficient field.
"""
import time
import numpy as np
import torch
import cp6_definitions as D


# ----------------------------------------------------------------------------- batched GMRES
@torch.no_grad()
def gmres_batched(matvec, b, rtol=1e-8, restart=50, max_iter=400):
    """Solve A x = b for every column of b (shape (B, n)); A x given by matvec on (B, n).
    Returns x, iterations per column (first iteration at which the GMRES residual met rtol;
    -1 if not met), and the final relative residual per column (recomputed explicitly)."""
    B, n = b.shape
    dt = b.dtype
    x = torch.zeros_like(b)
    bnorm = torch.linalg.vector_norm(b, dim=1).clamp_min(1e-300)
    iters = torch.full((B,), -1, dtype=torch.long, device=b.device)
    total = 0
    while total < max_iter:
        r = b - matvec(x)
        beta = torch.linalg.vector_norm(r, dim=1)
        if bool((beta / bnorm <= rtol).all()):
            iters = torch.where(iters < 0, torch.full_like(iters, total), iters)
            break
        m = min(restart, max_iter - total)
        V = torch.zeros(B, m + 1, n, dtype=dt, device=b.device)
        H = torch.zeros(B, m + 1, m, dtype=dt, device=b.device)
        V[:, 0] = r / beta.clamp_min(1e-300)[:, None]
        e1 = torch.zeros(B, m + 1, dtype=dt, device=b.device); e1[:, 0] = beta
        y = None
        for k in range(m):
            w = matvec(V[:, k].clone())
            for j in range(k + 1):                       # modified Gram-Schmidt
                hj = (w * V[:, j]).sum(1)
                H[:, j, k] = hj
                w = w - hj[:, None] * V[:, j]
            hk = torch.linalg.vector_norm(w, dim=1)
            H[:, k + 1, k] = hk
            V[:, k + 1] = w / hk.clamp_min(1e-300)[:, None]
            Hk = H[:, :k + 2, :k + 1]
            y = torch.linalg.lstsq(Hk, e1[:, :k + 2, None]).solution          # (B, k+1, 1)
            res = torch.linalg.vector_norm(e1[:, :k + 2, None] - Hk @ y, dim=(1, 2)) / bnorm
            newly = (res <= rtol) & (iters < 0)
            iters = torch.where(newly, torch.full_like(iters, total + k + 1), iters)
            if bool((res <= rtol).all()):
                break
        x = x + torch.einsum("bk,bkn->bn", y[:, :, 0], V[:, :y.shape[1]])
        total += y.shape[1]
        if bool((iters >= 0).all()):
            break
    relres = torch.linalg.vector_norm(b - matvec(x), dim=1) / bnorm
    return x, iters, relres


# ----------------------------------------------------------------------------- KGNet-V
class KGNetV:
    def __init__(self, M, S0_apply, corrector0, device="cpu", dtype=torch.float64,
                 rtol=1e-8, restart=50, max_iter=400):
        self.M = M
        pts, mask, (self.hx, self.hy) = D.cell_grid(M)
        self.active = np.flatnonzero(mask.ravel())
        self.X = pts[self.active]
        self.S0_apply, self.corrector0 = S0_apply, corrector0
        self.dev, self.dt = device, dtype
        self.rtol, self.restart, self.max_iter = rtol, restart, max_iter
        self.coef = None

    def t(self, a):
        return torch.as_tensor(np.asarray(a), dtype=self.dt, device=self.dev)

    def set_coefficient(self, coef):
        """Per coefficient field: two closed-form evaluations on the grid.  No fit, no training."""
        t0 = time.perf_counter()
        self.coef = coef
        self.s = self.t(coef.s(self.X))
        self.q = self.t(coef.q(self.X))
        self.coef_setup_s = time.perf_counter() - t0
        return self

    def _matvec(self, v):
        return v + self.S0_apply(self.q[None] * v)

    def solve_loads(self, F):
        """F: (B, n) loads on the in-domain cells.  Returns u (B, n), iterations, residuals."""
        F = self.t(F)
        b = self.S0_apply(F / self.s[None])
        v, it, rr = gmres_batched(self._matvec, b, self.rtol, self.restart, self.max_iter)
        return v / self.s[None], it, rr

    def solve_sources(self, XI, batch=100):
        """XI: (S, 2).  Returns corrector C_a (S, n) at the receivers, iterations, residuals."""
        out, its, rrs = [], [], []
        for i0 in range(0, len(XI), batch):
            xi = np.asarray(XI[i0:i0 + batch], float)
            C0 = self.t(self.corrector0(xi, self.X))                            # (S, n)
            Phi = np.stack([D.phi(self.X, p) for p in xi])                       # (S, n)
            for j, p in enumerate(xi):                                           # exact cell mean
                c = self._cell_of(p)
                if c >= 0:
                    Phi[j, c] = D.phi_cell_mean(self.X[c], self.hx, self.hy, p)[0]
            G0 = C0 + self.t(Phi)
            rhs = -self.S0_apply(self.q[None] * G0)
            Dv, it, rr = gmres_batched(self._matvec, rhs, self.rtol, self.restart, self.max_iter)
            s_xi = self.t(self.coef.s(xi))
            out.append((C0 + Dv) / (self.s[None] * s_xi[:, None]))
            its.append(it); rrs.append(rr)
        return torch.cat(out), torch.cat(its), torch.cat(rrs)

    def _cell_of(self, xi):
        xmin, _, ymin, _ = D.BOX
        ix = int((xi[0] - xmin) // self.hx); iy = int((xi[1] - ymin) // self.hy)
        flat = iy * self.M + ix
        pos = np.searchsorted(self.active, flat)
        return int(pos) if pos < len(self.active) and self.active[pos] == flat else -1


# ----------------------------------------------------------------------------- scoring (paper Eq. 20)
def rel_l2(u, ref):
    u, ref = np.asarray(u), np.asarray(ref)
    return np.linalg.norm(u - ref, axis=-1) / np.linalg.norm(ref, axis=-1)


def masked_green_error(C_hat, C_ref, X, xi, s, s_xi, radius=D.MASK_RADIUS):
    """||G_hat - G|| / ||G|| over receivers farther than `radius` from xi (G = C + Phi/(s s_xi))."""
    far = np.hypot(X[:, 0] - xi[0], X[:, 1] - xi[1]) > radius
    sing = D.phi(X[far], xi) / (s[far] * s_xi)
    G = C_ref[far] + sing
    return float(np.linalg.norm(C_hat[far] - C_ref[far]) / np.linalg.norm(G))
