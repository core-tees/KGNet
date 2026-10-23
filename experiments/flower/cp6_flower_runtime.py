"""Adapt the frozen Paper1 KGNet solver/merged FFT to the exact CP6 flower."""
from __future__ import annotations

import ast
import contextlib
import gc
import io
import math
from pathlib import Path
import sys
import types

import numpy as np
import torch

from cp6_driver import ROOT, MATERIALS

sys.path.insert(0, str(MATERIALS))
import cp6_definitions as D

_RUNTIME = None
_SOURCE_CACHE = {}
_POCKET_CACHE = {}


def _radial_level(point):
    return float(np.hypot(*point)-D.R_of_t(np.arctan2(point[1], point[0])))


def certify_outside_rectangle(lower, upper, depth=0, max_depth=12):
    """Conservative certificate F=r-R(theta)>0 over the entire closed rectangle."""
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    centre = .5*(lower+upper)
    corners = np.array([[lower[0], lower[1]], [lower[0], upper[1]],
                        [upper[0], lower[1]], [upper[0], upper[1]]])
    if any(_radial_level(point) <= 1e-13 for point in np.vstack([corners, centre])):
        return False
    nearest = np.maximum(np.maximum(lower, 0), -upper)
    rmin = float(np.linalg.norm(nearest))
    if rmin > D.R0+abs(D.R1):
        return True
    if rmin > 0:
        lipschitz = math.sqrt(1+(abs(D.R1)*D.NPET/rmin)**2)
        if _radial_level(centre)-lipschitz*np.linalg.norm(.5*(upper-lower)) > 1e-13:
            return True
    if depth >= max_depth:
        return False
    return all(certify_outside_rectangle(
        np.array([lower[0] if ix == 0 else centre[0], lower[1] if iy == 0 else centre[1]]),
        np.array([centre[0] if ix == 0 else upper[0], centre[1] if iy == 0 else upper[1]]),
        depth+1, max_depth) for iy in range(2) for ix in range(2))


def pocket_cells(box, q):
    key = (tuple(map(float, box)), int(q))
    if key not in _POCKET_CACHE:
        xmin, xmax, ymin, ymax = box
        origin = np.array([xmin, ymin]); length = np.array([xmax-xmin, ymax-ymin])
        cells = [(rx, ry) for rx in range(q) for ry in range(q)
                 if certify_outside_rectangle(origin+length*np.array([rx, ry])/q,
                                              origin+length*np.array([rx+1, ry+1])/q)]
        _POCKET_CACHE[key] = np.asarray(cells, dtype=np.int64).reshape(-1, 2)
    return _POCKET_CACHE[key]


def load_runtime():
    global _RUNTIME
    if _RUNTIME is not None:
        return _RUNTIME
    module = types.ModuleType("cp6_frozen_numerics")
    sys.modules[module.__name__] = module
    ns = module.__dict__
    ns.update(RUN_SECTION45=False)
    with contextlib.redirect_stdout(io.StringIO()):
        for index in range(5):
            file = ROOT/"runtime"/f"definitions_{index:02d}.py"
            tree = ast.parse(file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id.startswith("RUN_SECTION") for t in node.targets):
                    node.value = ast.Constant(False)
            exec(compile(ast.fix_missing_locations(tree), str(file), "exec"), ns)
    ns.update(S_STAR="box_mfs_svd_arnoldi", DTYPE=torch.float64, BOUNDARY_POINTS=2000,
              BOX_MFS_RCOND=1e-12, GPU_BLOCK_RCOND=1e-12, MULTI_SOURCE_MODE="stratified")
    if ns["DEVICE"].type != "cuda":
        raise RuntimeError("CP6 G0 requires the specified GPU; no CPU benchmark substitution")
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parent = ns["Domain2D"]

    class FlowerDomain(parent):
        def __init__(self, box_name, enrichment=False):
            self.box = tuple(D.DEFAULT_BOX if box_name == "default" else D.TIGHT_BOX)
            self.enrichment = bool(enrichment)
            self.box_name = box_name
            xmin, xmax, ymin, ymax = self.box
            super().__init__(name="flower_"+box_name, bbox_min=np.array([xmin, ymin]),
                             bbox_max=np.array([xmax, ymax]), source_default=np.array([0., 0.]))

        def inside(self, points):
            return D.inside(points)

        def sample_boundary(self, n):
            points, normals = D.boundary_points(n)
            return points, normals, np.full(n, "D")

        def sample_sources_stratified(self, q, sources_per_cell, seed=2026, cell_eps=1e-6, max_batches=2000):
            key = (self.box, q, int(sources_per_cell), int(seed))
            if key in _SOURCE_CACHE:
                points, counts = _SOURCE_CACHE[key]
                return points.copy(), counts.copy()
            stable = sum((i+1)*ord(c) for i, c in enumerate(self.name)) % 997
            rng = np.random.default_rng(seed+stable)
            outside = set(map(tuple, pocket_cells(self.box, q)))
            groups, counts = [], np.zeros((q, q), dtype=np.int64)
            n = int(sources_per_cell)
            for ry in range(q):
                for rx in range(q):
                    if (rx, ry) in outside:
                        continue
                    lower = np.array([rx/q, ry/q])+cell_eps
                    upper = np.array([(rx+1)/q, (ry+1)/q])-cell_eps
                    accepted = []
                    for _ in range(max_batches):
                        candidates = self.denormalize(rng.uniform(lower, upper, (max(64, 4*n), 2)))
                        accepted.extend(candidates[D.inside(candidates)].tolist())
                        if len(accepted) >= n:
                            break
                    if accepted:
                        if len(accepted) < n:
                            raise RuntimeError(f"Insufficient samples in occupied cell {(rx,ry)}")
                        groups.append(np.asarray(accepted[:n], dtype=np.float64))
                        counts[ry, rx] = n
            if not groups:
                raise RuntimeError("No occupied flower source cells")
            result = np.vstack(groups)
            _SOURCE_CACHE[key] = (result.copy(), counts.copy())
            return result, counts

    original_complements = ns["nonconvex_complement_cells"]

    def complements(domain, q):
        if isinstance(domain, FlowerDomain):
            if not domain.enrichment or not ns["NONCONVEX_AUXILIARY_IMAGES"] or int(q) <= 1:
                return np.empty((0, 2), dtype=np.int64)
            return pocket_cells(domain.box, int(q))
        return original_complements(domain, q)

    ns["nonconvex_complement_cells"] = complements
    ns["FlowerDomain"] = FlowerDomain
    _RUNTIME = ns
    return ns


def configure(spec):
    ns = load_runtime()
    D.BOX = tuple(D.DEFAULT_BOX if spec["box"] == "default" else D.TIGHT_BOX)
    ns["NONCONVEX_AUXILIARY_IMAGES"] = bool(spec["enrichment"])
    domain = ns["FlowerDomain"](spec["box"], spec["enrichment"])
    return ns, domain


def cleanup():
    if _RUNTIME is not None:
        for name in ("_BOX_TRACE_BASIS_CACHE", "_LATTICE_META_CACHE"):
            if name in _RUNTIME:
                _RUNTIME[name].clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class FlowerAdapter:
    def __init__(self, model, domain, M):
        self.ns, self.model, self.domain, self.M = load_runtime(), model, domain, int(M)
        self.device = self.ns["DEVICE"]
        D.BOX = domain.box
        points, mask, (hx, hy) = D.cell_grid(self.M)
        self.mask = mask
        self.active = np.flatnonzero(mask.ravel())
        self.X = points[self.active]
        self.active_gpu = torch.as_tensor(self.active, device=self.device)
        self.hx, self.hy = hx, hy
        square = math.isclose(hx, hy, rel_tol=1e-12)
        self.plan = self.ns["build_merged_image_fft_plan"](
            model, domain, self.M, dtype=torch.float64, device=self.device,
            self_scheme="square" if square else "disk")
        if not square:
            exact = float(D.phi_cell_mean(np.zeros((1, 2)), hx, hy, np.zeros(2))[0])
            # Only the zero-lag coefficient changes: FFT(delta_0) is identically one.
            self.plan["kernel_hat"].add_(exact-self.plan["self_value"])
            self.plan["self_value"] = exact
            self.plan["freespace_self_scheme"] = "analytic-rectangle-cell"
        if not np.array_equal(mask, self.plan["domain_mask"].cpu().numpy().astype(bool)):
            raise ValueError("KGNet and CP6 masks differ")

    @torch.no_grad()
    def S0_apply(self, g):
        g = torch.as_tensor(g, device=self.device, dtype=torch.float64)
        if g.ndim != 2 or g.shape[1] != len(self.active):
            raise ValueError("S0_apply requires (batch, in-domain cell count)")
        full = torch.zeros((len(g), self.M*self.M), device=self.device, dtype=torch.float64)
        full[:, self.active_gpu] = g
        values = self.ns["apply_merged_image_fft_batch"](
            self.model, self.domain, full.reshape(-1, self.M, self.M), self.plan)
        return values.reshape(len(g), -1)[:, self.active_gpu]

    @torch.no_grad()
    def corrector0(self, xi, X, source_batch=8, target_batch=1024):
        xi, X = np.asarray(xi, dtype=np.float64), np.asarray(X, dtype=np.float64)
        source_hat = self.domain.normalize(xi)
        points = torch.as_tensor(X, device=self.device, dtype=torch.float64)
        result = np.empty((len(xi), len(X)), dtype=np.float64)
        length = torch.as_tensor(self.domain.L, device=self.device)
        lower = torch.as_tensor(self.domain.bbox_min, device=self.device)
        for first in range(0, len(xi), source_batch):
            last = min(first+source_batch, len(xi))
            images, r, _ = self.ns["partitioned_cell_images_hat_mixed_batch"](
                source_hat[first:last], self.model.q, self.model.K, domain=self.domain)
            images = lower+length*images
            weights = self.model._image_alpha_cell[r[:, 1], r[:, 0]]
            for start in range(0, len(X), target_batch):
                stop = min(start+target_batch, len(X))
                difference = points[None, start:stop, None, :]-images[:, None, :, :]
                radius2 = torch.sum(difference*difference, dim=-1).clamp_min(1e-28)
                phi = -torch.log(radius2)/(4*math.pi)
                correction = torch.einsum("btj,bj->bt", phi, weights)+self.model.a0
                result[first:last, start:stop] = correction.cpu().numpy()
        return result

    @torch.no_grad()
    def sparse_direct_diagnostic(self):
        indices = np.linspace(0, len(self.X)-1, 3, dtype=int)
        xi = self.X[indices]
        weights = np.array([.7, -1.2, .4])
        density = np.zeros((1, len(self.X)))
        density[0, indices] = weights
        correction = self.corrector0(xi, self.X)
        with np.errstate(divide="ignore"):
            phi = np.stack([D.phi(self.X, source) for source in xi])
        for i, source in enumerate(xi):
            phi[i, indices[i]] = D.phi_cell_mean(source[None], self.hx, self.hy, source)[0]
        direct = weights @ (phi+correction)*self.hx*self.hy
        fft = self.S0_apply(density).cpu().numpy()[0]
        absolute_terms = np.zeros(len(self.X))
        for i, source in enumerate(xi):
            image_hat, _ = self.ns["partitioned_cell_images_hat"](
                self.domain.normalize(source[None])[0], self.model.q, self.model.K, domain=self.domain)
            images = self.domain.denormalize(image_hat.cpu().numpy())
            rx, ry = self.model.cell_index_from_source_hat(self.domain.normalize(source[None])[0])
            alpha = self.model.image_alpha_for_cell(rx, ry).cpu().numpy()
            for first in range(0,len(self.X),1024):
                last = min(first+1024,len(self.X))
                delta = self.X[first:last,None,:]-images[None]
                traces = -np.log(np.sum(delta*delta,axis=-1))/(4*np.pi)
                absolute_terms[first:last] += abs(weights[i]) * (
                    np.abs(traces) @ np.abs(alpha) + abs(float(self.model.a0)) + np.abs(phi[i,first:last]))
        absolute_terms *= self.hx*self.hy
        difference = np.linalg.norm(fft-direct)
        output_norm = np.linalg.norm(direct)
        term_norm = np.linalg.norm(absolute_terms)
        return dict(relative_difference=float(difference/output_norm),
                    term_scaled_difference=float(difference/term_norm),
                    cancellation_indicator=float(term_norm/output_norm),
                    max_abs_coefficient=float(self.model.alpha.abs().max()))

    def sparse_direct_check(self):
        return self.sparse_direct_diagnostic()["relative_difference"]
