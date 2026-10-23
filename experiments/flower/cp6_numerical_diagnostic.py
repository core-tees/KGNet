"""Separate SVD/backend sensitivity audit. Never changes the CP6 pass/fail gate."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.linalg import svd
from threadpoolctl import threadpool_limits
import torch

from cp6_driver import MATERIALS, prepare_run, refresh_manifest, write_json


def run_diagnostic(directory):
    directory = Path(directory)
    sys.path.insert(0, str(MATERIALS))
    import b1_standin_vc_core as V
    import cp6_definitions as D
    torch.set_num_threads(2)
    grid = V.Grid(64)
    z = V.mfs_exterior(256, 2.0)
    boundary, _ = V.curve(1024, shift=0.5)
    A = np.column_stack([V.phi(boundary, z), np.ones(len(boundary))])
    scale = np.linalg.norm(A, axis=0)
    normalized = A/scale[None]
    B = np.column_stack([V.phi(grid.xa, z), np.ones(grid.n)])
    traces = -V.phi(boundary, D.JCP_SOURCES)
    solutions, rows = {}, []
    backends = [("numpy_gesdd_default_threads", lambda: np.linalg.svd(normalized, full_matrices=False), None),
                ("numpy_gesdd_one_thread", lambda: np.linalg.svd(normalized, full_matrices=False), 1),
                ("scipy_gesdd_one_thread", lambda: svd(normalized, full_matrices=False, lapack_driver="gesdd"), 1),
                ("scipy_gesvd_one_thread", lambda: svd(normalized, full_matrices=False, lapack_driver="gesvd"), 1),
                ("torch_cpu_mkl", lambda: tuple(value.numpy() for value in torch.linalg.svd(torch.from_numpy(normalized), full_matrices=False)), None)]
    for label, factor, threads in backends:
        if threads is None:
            U, singular, Vh = factor()
        else:
            with threadpool_limits(limits=threads):
                U, singular, Vh = factor()
        keep = singular/singular[0] > V.SVD_TOL
        pinv = ((Vh[keep].T/singular[keep][None])/scale[:, None]) @ U[:, keep].T
        correction = B @ (pinv @ traces)
        solutions[label] = correction
        reference = solutions["numpy_gesdd_default_threads"]
        error = np.linalg.norm(correction-reference, axis=0)/np.linalg.norm(reference, axis=0)
        cancellation = np.linalg.norm(np.abs(B) @ (np.abs(pinv) @ np.abs(traces)), axis=0)/np.linalg.norm(correction, axis=0)
        for source_id, source in enumerate(D.JCP_SOURCES):
            rows.append(dict(backend=label, source_id=source_id, x=source[0], y=source[1],
                             retained_rank=int(keep.sum()), raw_condition=float(singular[0]/singular[-1]),
                             retained_condition=float(singular[0]/singular[keep][-1]),
                             relative_corrector_change=float(error[source_id]),
                             absolute_corrector_change=float(np.max(np.abs(correction[:, source_id]-reference[:, source_id]))),
                             componentwise_cancellation_bound=float(cancellation[source_id]),
                             SVD_TOL=V.SVD_TOL))
    result = pd.DataFrame(rows)
    result.to_csv(directory/"diagnostics"/"svd_backend_sensitivity.csv", index=False)
    np.savez_compressed(directory/"diagnostics"/"standin_svd_probe.npz", matrix=normalized,
                        receivers=grid.xa, boundary=boundary, source_centers=z, traces=traces,
                        **solutions)
    write_json(directory/"diagnostics"/"diagnostic_scope.json", dict(
        official_gate_changed=False, original_modules_modified=False,
        purpose="Compare mathematically identical SVD factorizations of the supplied test-double matrix",
        not_a_baseline=True, not_KGNet=True, no_G0_training=True,
        note="Sensitivity is evidence for follow-up, not proof of the platform that generated the expected JSON; no backend is selected to force agreement"))
    print(result.to_string(index=False), flush=True)
    refresh_manifest(directory)
    return result


if __name__ == "__main__":
    run_diagnostic(prepare_run())
