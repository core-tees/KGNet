"""CPU Shortley-Weller point-load baselines for the checkpoint-3 addendum."""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "8"

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import threading
import time

import numpy as np
import psutil
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


@dataclass
class Geometry:
    name: str
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    vertices: np.ndarray | None = None
    center: np.ndarray | None = None
    radius: float | None = None

    @property
    def L(self):
        return self.bbox_max - self.bbox_min

    def inside(self, points):
        points = np.asarray(points, dtype=np.float64)
        if self.name == "circle":
            return np.sum((points - self.center) ** 2, axis=-1) <= self.radius ** 2
        if self.name == "square":
            return np.all((points >= self.bbox_min) & (points <= self.bbox_max), axis=-1)
        x, y = points[..., 0], points[..., 1]
        inside = np.zeros(points.shape[:-1], dtype=bool)
        previous = len(self.vertices) - 1
        for i, (xi, yi) in enumerate(self.vertices):
            xj, yj = self.vertices[previous]
            intersect = ((yi > y) != (yj > y)) & (
                x < (xj - xi) * (y - yi) / (yj - yi + 1e-300) + xi
            )
            inside ^= intersect
            previous = i
        return inside

    def polygon(self):
        if self.name == "square":
            a, b = self.bbox_min, self.bbox_max
            return np.array([[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]])
        return self.vertices

    def serial(self):
        return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(self).items()}

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        for key in ("bbox_min", "bbox_max", "vertices", "center"):
            if values.get(key) is not None:
                values[key] = np.asarray(values[key], dtype=np.float64)
        return cls(**values)

    @classmethod
    def from_domain(cls, domain):
        return cls.from_dict({k: getattr(domain, k, None) for k in cls.__dataclass_fields__})


class PeakRSS:
    def __init__(self):
        self.process = psutil.Process()
        self.start_bytes = self.process.memory_info().rss
        self.peak_bytes = self.start_bytes
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop.wait(0.02):
            self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)
        self.stop.set()
        self.thread.join()


def free_field(target, sources):
    target, sources = np.asarray(target), np.asarray(sources)
    distance = np.linalg.norm(target[None] - sources[:, None], axis=-1)
    return -np.log(np.maximum(distance, 1e-30)) / (2 * math.pi)


def grid(geometry, M):
    axes = [geometry.bbox_min[k] + (np.arange(M) + 0.5) * geometry.L[k] / M for k in (0, 1)]
    X, Y = np.meshgrid(*axes, indexing="xy")
    points = np.column_stack((X.ravel(), Y.ravel()))
    mask = geometry.inside(points).reshape(M, M)
    return points, mask, float(max(geometry.L) / M)


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def cut_distance(geometry, points, direction, h):
    """First physical boundary intersection along an axial arm of length h."""
    if not len(points):
        return np.empty(0)
    direction = np.asarray(direction, dtype=np.float64)
    if geometry.name == "circle":
        shifted = points - geometry.center
        b = shifted @ direction
        discriminant = np.maximum(b * b + geometry.radius ** 2 - np.sum(shifted ** 2, axis=1), 0)
        return np.clip(-b + np.sqrt(discriminant), 0, h)
    vertices = geometry.polygon()
    lengths = np.full(len(points), np.inf)
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        edge = b - a
        denominator = cross(direction, edge)
        if abs(denominator) < 1e-14:
            continue
        diff = a - points
        t = cross(diff, edge) / denominator
        s = cross(diff, direction) / denominator
        valid = (t >= -1e-10 * h) & (t <= (1 + 1e-10) * h) & (s >= -1e-10) & (s <= 1 + 1e-10)
        lengths = np.where(valid, np.minimum(lengths, np.maximum(t, 0)), lengths)
    if np.any(~np.isfinite(lengths)):
        raise RuntimeError(f"Missing physical cut intersection in {geometry.name}")
    return np.clip(lengths, 0, h)


def sparse_bytes(matrix):
    return matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes


def build_system(geometry, M):
    start = time.perf_counter()
    points, mask, h = grid(geometry, int(M))
    active = np.flatnonzero(mask.ravel())
    lookup = np.full(M * M, -1, dtype=np.int64)
    lookup[active] = np.arange(len(active))
    P = points[active]
    iy, ix = np.divmod(active, M)
    directions = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    neighbours = np.full((len(active), 4), -1, dtype=np.int64)
    arms = np.full((len(active), 4), h)
    for side, (dx, dy) in enumerate(directions):
        nx, ny = ix + dx, iy + dy
        in_grid = (nx >= 0) & (nx < M) & (ny >= 0) & (ny < M)
        neighbours[in_grid, side] = lookup[ny[in_grid] * M + nx[in_grid]]
        missing = neighbours[:, side] < 0
        arms[missing, side] = cut_distance(geometry, P[missing], (dx, dy), h)
    collapsed = np.min(arms, axis=1) < 1e-8 * h
    safe = np.where(collapsed[:, None], h, arms)
    weights = np.empty_like(safe)
    for a, b in ((0, 1), (2, 3)):
        denominator = safe[:, a] + safe[:, b]
        weights[:, a] = 2 / (safe[:, a] * denominator)
        weights[:, b] = 2 / (safe[:, b] * denominator)
    diagonal = np.sum(weights, axis=1)
    diagonal[collapsed] = 1
    rows, cols, vals = [np.arange(len(active))], [np.arange(len(active))], [diagonal]
    cut_rows, cut_points, cut_weights = [], [], []
    for side in range(4):
        internal = (neighbours[:, side] >= 0) & ~collapsed
        rows.append(np.flatnonzero(internal))
        cols.append(neighbours[internal, side])
        vals.append(-weights[internal, side])
        boundary = (neighbours[:, side] < 0) & ~collapsed
        cut_rows.append(np.flatnonzero(boundary))
        cut_points.append(P[boundary] + arms[boundary, side, None] * directions[side])
        cut_weights.append(weights[boundary, side])
    # A row that is physically on Gamma is a Dirichlet identity, not a zero datum.
    cut_rows.append(np.flatnonzero(collapsed))
    cut_points.append(P[collapsed])
    cut_weights.append(np.ones(np.sum(collapsed)))
    cut_points = np.concatenate(cut_points)
    cut_rows = np.concatenate(cut_rows)
    cut_weights = np.concatenate(cut_weights)
    boundary_map = coo_matrix((cut_weights, (cut_rows, np.arange(len(cut_rows)))),
                             shape=(len(active), len(cut_rows))).tocsr()
    matrix = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                        shape=(len(active), len(active))).tocsr()
    assembly = time.perf_counter() - start
    start = time.perf_counter()
    lu = splu(matrix.tocsc(), permc_spec="COLAMD")
    factor_time = time.perf_counter() - start
    storage = sum(sparse_bytes(value) for value in (matrix, boundary_map, lu.L, lu.U))
    storage += sum(v.nbytes for v in (mask, active, lookup, P, cut_points, collapsed, lu.perm_r, lu.perm_c))
    return dict(geometry=geometry, M=M, h=h, points=P, mask=mask, active=active,
                lookup=lookup, matrix=matrix, lu=lu, boundary_map=boundary_map,
                cut_points=cut_points, collapsed=collapsed, storage_bytes=int(storage),
                assembly_time_s=assembly, factor_time_s=factor_time,
                offline_s=assembly + factor_time, collapsed_rows=int(np.sum(collapsed)))


def corrector_nodes(system, sources, chunk=4):
    sources = np.asarray(sources, dtype=np.float64)
    result = np.empty((len(sources), len(system["active"])))
    for start in range(0, len(sources), chunk):
        subset = sources[start:start + chunk]
        boundary = -free_field(system["cut_points"], subset)
        rhs = system["boundary_map"] @ boundary.T
        result[start:start + chunk] = system["lu"].solve(np.asfortranarray(rhs)).T
    return result


def delta_rhs(system, sources):
    """Four-centre bilinear mass spreading, renormalised over active unknowns."""
    sources = np.asarray(sources, dtype=np.float64)
    M, h, geometry = system["M"], system["h"], system["geometry"]
    fractional = (sources - geometry.bbox_min) / h - 0.5
    lower = np.floor(fractional).astype(int)
    theta = fractional - lower
    ids, weights = [], []
    for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
        ij = lower + np.array([dx, dy])
        in_grid = np.all((ij >= 0) & (ij < M), axis=1)
        row = np.full(len(sources), -1, dtype=np.int64)
        row[in_grid] = system["lookup"][ij[in_grid, 1] * M + ij[in_grid, 0]]
        valid = row >= 0
        valid[valid] &= ~system["collapsed"][row[valid]]
        weight = np.where(valid, (theta[:, 0] if dx else 1 - theta[:, 0]) *
                          (theta[:, 1] if dy else 1 - theta[:, 1]), 0)
        ids.append(row)
        weights.append(weight)
    ids, weights = np.stack(ids, axis=1), np.stack(weights, axis=1)
    mass = weights.sum(axis=1)
    fallback = mass <= 1e-30
    if np.any(fallback):
        from scipy.spatial import cKDTree
        allowed = np.flatnonzero(~system["collapsed"])
        _, nearest = cKDTree(system["points"][allowed]).query(sources[fallback])
        ids[fallback, 0] = allowed[nearest]
        weights[fallback, 0] = 1
        mass[fallback] = 1
    weights /= mass[:, None]
    effective = np.sum(system["points"][np.maximum(ids, 0)] * weights[..., None], axis=1)
    metadata = dict(delta_fallback=fallback, delta_mass=np.sum(weights, axis=1),
                    delta_centroid_x=effective[:, 0], delta_centroid_y=effective[:, 1],
                    delta_centroid_shift=np.linalg.norm(effective - sources, axis=1),
                    delta_retained_centres=np.sum(weights > 0, axis=1))
    return ids, weights / h ** 2, metadata


def delta_nodes(system, sources, chunk=4):
    ids, weights, metadata = delta_rhs(system, sources)
    result = np.empty((len(sources), len(system["active"])))
    for start in range(0, len(sources), chunk):
        stop = min(start + chunk, len(sources))
        rhs = np.zeros((len(system["active"]), stop - start), order="F")
        for side in range(4):
            good = weights[start:stop, side] > 0
            rhs[ids[start:stop, side][good], np.arange(stop - start)[good]] += weights[start:stop, side][good]
        result[start:stop] = system["lu"].solve(rhs).T
    return result, metadata


def interpolation_plan(system, targets):
    """Bilinear interpolation with SW cut-boundary extrapolated ghost values."""
    targets = np.asarray(targets, dtype=np.float64)
    P = system["points"]
    if len(P) == len(targets) and np.array_equal(P, targets):
        return dict(identity=True)
    h, M, geometry = system["h"], system["M"], system["geometry"]
    fractional = (targets - geometry.bbox_min) / h - 0.5
    lower = np.floor(fractional).astype(int)
    theta = fractional - lower
    rows, cols, vals = [], [], []
    brows, bpts, bvals = [], [], []
    directions = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
        ij = lower + [dx, dy]
        weight = (theta[:, 0] if dx else 1 - theta[:, 0]) * (theta[:, 1] if dy else 1 - theta[:, 1])
        nonzero = weight > 1e-15
        in_grid = np.all((ij >= 0) & (ij < M), axis=1)
        node = np.full(len(targets), -1, dtype=np.int64)
        node[in_grid] = system["lookup"][ij[in_grid, 1] * M + ij[in_grid, 0]]
        internal = (node >= 0) & nonzero
        rows.extend(np.flatnonzero(internal)); cols.extend(node[internal]); vals.extend(weight[internal])
        missing = np.flatnonzero((node < 0) & nonzero)
        if not len(missing):
            continue
        Q = geometry.bbox_min + (ij[missing] + 0.5) * h
        best_t = np.full(len(missing), -np.inf)
        best_node = np.full(len(missing), -1, dtype=int)
        best_boundary = np.zeros((len(missing), 2))
        for direction in directions:
            neighbour_ij = ij[missing] + direction
            valid = np.all((neighbour_ij >= 0) & (neighbour_ij < M), axis=1)
            near = np.full(len(missing), -1, dtype=int)
            near[valid] = system["lookup"][neighbour_ij[valid, 1] * M + neighbour_ij[valid, 0]]
            valid &= near >= 0
            if not np.any(valid):
                continue
            index = np.flatnonzero(valid)
            inside_P = P[near[index]]
            arm = cut_distance(geometry, inside_P, -direction, h)
            t = arm / h
            improve = t > best_t[index]
            index = index[improve]
            best_t[index] = t[improve]
            best_node[index] = near[index]
            best_boundary[index] = inside_P[improve] - arm[improve, None] * direction
        if np.any(best_node < 0):
            raise RuntimeError("Bilinear interpolation needs a ghost without an adjacent physical unknown")
        # Avoid a tiny-cut extrapolation by using its boundary value alone;
        # this exceptional first-order extension is disclosed and counted.
        stable = best_t > 1e-8
        inverse_t = np.where(stable, 1 / np.maximum(best_t, 1e-8), 1)
        rows.extend(missing); cols.extend(best_node); vals.extend(weight[missing] * (1 - inverse_t))
        brows.extend(missing); bpts.extend(best_boundary); bvals.extend(weight[missing] * inverse_t)
    matrix = coo_matrix((vals, (rows, cols)), shape=(len(targets), len(P))).tocsr()
    bpts = np.asarray(bpts, dtype=float).reshape(-1, 2)
    boundary_map = coo_matrix((bvals, (brows, np.arange(len(brows)))),
                             shape=(len(targets), len(brows))).tocsr()
    return dict(identity=False, matrix=matrix, boundary_map=boundary_map, cut_points=bpts,
                ghost_terms=len(bpts), note="bilinear; axial SW-cut extrapolated ghosts")


def interpolate(plan, values, sources, boundary_corrector=True):
    if plan["identity"]:
        return values
    result = (plan["matrix"] @ values.T).T
    if boundary_corrector and len(plan["cut_points"]):
        result += (plan["boundary_map"] @ (-free_field(plan["cut_points"], sources)).T).T
    return result


def predict(system, sources, target, route="corrector", chunk=4):
    plan = interpolation_plan(system, target)
    if route == "corrector":
        result = np.empty((len(sources), len(target)))
        # Do not retain an n_query x n_fine_grid array for fine references.
        for start in range(0, len(sources), chunk):
            subset = sources[start:start + chunk]
            C = corrector_nodes(system, subset, chunk=chunk)
            result[start:start + chunk] = interpolate(plan, C, subset) + free_field(target, subset)
        return result
    nodes, metadata = delta_nodes(system, sources, chunk=chunk)
    return interpolate(plan, nodes, sources, boundary_corrector=False), metadata


def cold_worker(args):
    geometry = Geometry.from_dict(json.loads(Path(args.geometry).read_text(encoding="utf-8")))
    with PeakRSS() as memory:
        system = build_system(geometry, args.M)
    result = {k: system[k] for k in ("assembly_time_s", "factor_time_s", "offline_s", "storage_bytes", "collapsed_rows")}
    result.update(pid=os.getpid(), cpu_threads=8, M=args.M, domain=geometry.name,
                  peak_rss_gib=memory.peak_bytes / 2 ** 30, start_rss_gib=memory.start_bytes / 2 ** 30,
                  grid_unknowns=len(system["active"]), protocol="SW-COLAMD-LU-cold-v1")
    Path(args.destination).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry", required=True)
    parser.add_argument("--M", type=int, required=True)
    parser.add_argument("--destination", required=True)
    cold_worker(parser.parse_args())
