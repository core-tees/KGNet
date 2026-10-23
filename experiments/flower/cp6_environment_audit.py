"""Strict CP6 reproduction/environment audit; never relaxes or bypasses the gate."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import numpy as np
import pandas as pd

from cp6_driver import (MATERIALS, ROOT, numeric_comparison, prepare_run, read_json,
                        refresh_manifest, sha256, snapshot_code, write_json)


def evidence(directory):
    directory = Path(directory)
    output = directory / "diagnostics" / "environment_audit"
    output.mkdir(parents=True, exist_ok=True)
    local = read_json(directory / "environment.json")
    rows = []
    for name, value, stated in (
        ("Python", local["python"], "not supplied"),
        ("Operating system", local["platform"], "not supplied"),
        ("CPU", local["processor"], "workstation required; generation machine not recorded"),
        ("NumPy", local["numpy"], "not supplied"),
        ("SciPy", local["scipy"], "not supplied"),
        ("PyTorch", local["torch"], "2.8 required; exact generator build not supplied"),
        ("CUDA runtime", local["cuda_runtime"], "12.6 required; test executes on CPU"),
        ("NumPy BLAS/LAPACK", "OpenBLAS 0.3.30 ILP64", "not supplied"),
        ("PyTorch CPU LAPACK", "Intel MKL 2025.2", "not supplied"),
        ("Torch threads in conformance", "2 (set by original script)", "2 in supplied script"),
        ("BLAS/OpenMP thread settings", json.dumps(local["blas"]), "not supplied"),
        ("Exact source revision", sha256(MATERIALS/"cp6_conformance_test.py"),
         "archive source supplied; generation revision not recorded"),
    ):
        rows.append(dict(item=name, local_observed=value, expected_generator_evidence=stated,
                         matched="script instruction" if name == "Torch threads in conformance" else
                         "required major version only" if name == "PyTorch" else
                         "required runtime only" if name == "CUDA runtime" else "cannot verify"))
    pd.DataFrame(rows).to_csv(output/"environment_comparison.csv", index=False)
    tracked = []
    for row in read_json(directory/"input_hashes.json"):
        current = ROOT/row["file"]
        tracked.append(dict(file=row["file"], original_sha256=row["sha256"],
                            current_sha256=sha256(current), unchanged=sha256(current)==row["sha256"]))
    assert all(row["unchanged"] for row in tracked)
    pd.DataFrame(tracked).to_csv(output/"input_integrity.csv", index=False)
    write_json(output/"known_missing_environment.json", dict(
        original_expected_generation_environment_provided=False,
        script_and_expected_files_unchanged=True,
        gate_rtol=1e-8, gate_atol=0.0,
        GPU_does_not_execute_conformance_math=True,
        do_not_infer_generation_OS_from_archive_metadata=True,
        no_packages_installed_or_replaced=True,
        required_from_generator=["OS and architecture", "Python exact version", "NumPy exact version and show_config",
                                 "SciPy exact version and show_config", "PyTorch exact version and config",
                                 "BLAS/LAPACK implementation and versions", "threadpoolctl.threadpool_info",
                                 "OMP/MKL/OPENBLAS environment variables", "exact scientific source hashes",
                                 "input matrix/field/solution snapshots if versions alone do not resolve differences"]))
    decision = directory/"conformance_decision.json"
    if not decision.exists():
        write_json(decision, dict(recorded=datetime.now().isoformat(),
                                  user_decision="Retain strict relative gate; verify expected-generation environment first",
                                  rtol=1e-8, atol=0.0, absolute_tolerance_override_authorized=False,
                                  G0_authorized_to_start=False, baseline_training_authorized_to_start=False))
    return output


def repeat_unmodified(directory, label="repeat_02"):
    directory = Path(directory)
    output = evidence(directory)
    repeat = output/label
    repeat.mkdir(exist_ok=True)
    result_file = repeat/"cp6_conformance_M64.json"
    if not result_file.is_file():
        command = [sys.executable, "-X", "utf8", str(MATERIALS/"cp6_conformance_test.py"), "64"]
        environment = os.environ.copy()
        environment["PYTHONIOENCODING"] = "utf-8"
        recorded = {key: environment.get(key) for key in
                    ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "MKL_CBWR",
                     "MKL_DYNAMIC", "OMP_DYNAMIC", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")}
        started = time.perf_counter()
        write_json(repeat/"execution.json", dict(command=command, state="running", parent_pid=os.getpid(),
                                               started=datetime.now().isoformat(), environment=recorded,
                                               script_sha256=sha256(MATERIALS/"cp6_conformance_test.py")))
        with (repeat/"stdout.txt").open("w", encoding="utf-8") as stream:
            process = subprocess.run(command, cwd=repeat, env=environment,
                                     stdout=stream, stderr=subprocess.STDOUT)
        write_json(repeat/"execution.json", dict(command=command, state="complete", returncode=process.returncode,
                                               elapsed_s=time.perf_counter()-started, environment=recorded,
                                               script_sha256=sha256(MATERIALS/"cp6_conformance_test.py")))
        if process.returncode:
            raise RuntimeError(f"Independent repeat failed; see {repeat/'stdout.txt'}")
    result = read_json(result_file)
    expected = read_json(directory/"inputs/cp6_conformance_expected.json")
    initial = read_json(directory/"cp6_conformance_M64.json")
    to_expected = numeric_comparison(result, expected)
    to_initial = numeric_comparison(result, initial)
    to_expected.to_csv(repeat/"comparison_to_expected.csv", index=False)
    to_initial.to_csv(repeat/"comparison_to_initial.csv", index=False)
    scores = to_initial[to_initial.metric.isin(["err_load", "err_corr", "masked"])]
    reference = to_initial[to_initial.metric.isin(["ref_res_load", "ref_res_corr"])]
    result = dict(label=label, expected_gate_passed=bool(to_expected.passed.all()),
                  expected_matched=int(to_expected.passed.sum()), expected_total=len(to_expected),
                  strict_initial_repeat_agreement=bool(to_initial.passed.all()),
                  initial_matched=int(to_initial.passed.sum()),
                  all_iteration_counts_match=bool(to_initial[to_initial.integer_exact].passed.all()),
                  field_score_max_absolute_change=float(scores.absolute_difference.max()),
                  field_score_max_relative_change=float(scores.relative_difference.max()),
                  reference_score_max_absolute_change=float(reference.absolute_difference.max()),
                  reference_score_max_relative_change=float(reference.relative_difference.max()),
                  all_scientific_inputs_unchanged=True, atol=0.0, rtol=1e-8)
    write_json(repeat/"summary.json", result)
    print(json.dumps(result, indent=2), flush=True)
    snapshot_code(directory)
    refresh_manifest(directory)
    return result


def same_input_probe(directory, repeats=12):
    """Repeat GMRES on bit-identical b and the same test-double S0; no PDE reference solves."""
    directory = Path(directory)
    output = evidence(directory)
    sys.path.insert(0, str(MATERIALS))
    import torch
    import b1_standin_vc_core as V
    import cp6_definitions as D
    from cp6_kgnetv import KGNetV, gmres_batched
    torch.set_num_threads(2)
    op = V.B1Operator(V.Grid(64), 256, 2.0)
    apply = lambda g: torch.as_tensor(op.S0(g.cpu().numpy().T).T.copy())
    corrector = lambda xi, X: np.stack([op.H(-V.phi(op.fac["xb"], p[None])[:, 0]) for p in xi])
    kv = KGNetV(64, apply, corrector)
    kv.set_coefficient(D.H_poly(1.0))
    loads = [D.jcp_load]+[lambda x, load=load: D.eval_load(load, x) for load in D.test_loads()[:4]]
    F = torch.as_tensor(np.stack([f(kv.X) for f in loads]), dtype=torch.float64)
    b = apply(F/kv.s[None]).clone()
    first = None
    rows = []
    first_tensor_hash = hashlib.sha256(b.numpy().tobytes()).hexdigest()
    for repeat in range(repeats):
        v, iterations, residual = gmres_batched(kv._matvec, b.clone(), 1e-8, 50, 400)
        current = v.numpy().copy()
        if first is None:
            first = current
        for i in range(len(F)):
            change = current[i]-first[i]
            rows.append(dict(repeat=repeat, load=i, iterations=int(iterations[i]), final_residual=float(residual[i]),
                             solution_relative_change=float(np.linalg.norm(change)/np.linalg.norm(first[i])),
                             solution_max_absolute_change=float(np.max(np.abs(change))),
                             b_sha256=first_tensor_hash))
    frame = pd.DataFrame(rows)
    frame.to_csv(output/"same_input_gmres_repeats.csv", index=False)
    np.savez_compressed(output/"same_input_probe.npz", b=b.numpy(), first_solution=first,
                        final_solution=current, receivers=kv.X)
    summary = dict(repeats=repeats, loads=len(F), bit_identical_rhs=True,
                   b_sha256=first_tensor_hash,
                   max_solution_relative_change=float(frame.solution_relative_change.max()),
                   max_solution_absolute_change=float(frame.solution_max_absolute_change.max()),
                   minimum_reported_residual=float(frame.final_residual.min()),
                   maximum_reported_residual=float(frame.final_residual.max()),
                   max_residual_spread_for_same_load=float(frame.groupby("load").final_residual.agg(lambda x: x.max()-x.min()).max()),
                   test_device="cpu", torch_threads=torch.get_num_threads(),
                   provided_gmres_implementation_unchanged=True,
                   official_gate_changed=False)
    write_json(output/"same_input_probe_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    refresh_manifest(directory)
    return frame


def write_report(directory):
    directory = Path(directory)
    output = evidence(directory)
    repeat = read_json(output/"repeat_02/summary.json") if (output/"repeat_02/summary.json").is_file() else None
    probe = read_json(output/"same_input_probe_summary.json") if (output/"same_input_probe_summary.json").is_file() else None
    lines = ["# CP6 environment and strict-reproduction follow-up", "",
             "Decision: retain the specified relative gate (rtol=1e-8, atol=0). No G0 fitting or E-stage training has started.", "",
             "## What the archive establishes", "",
             "The checkpoint requires PyTorch 2.8 and CUDA 12.6, which match the local major/runtime versions.",
             "It does not identify the environment that generated cp6_conformance_expected.json: no Python/NumPy/SciPy versions, OS, BLAS/LAPACK build, lockfile, container, or environment snapshot are provided.",
             "The conformance arithmetic executes on CPU. A GPU/TF32 explanation is not established by this test.", "",
             "## Local environment", "",
             "Windows 11; CPython 3.13.3; NumPy 2.3.3; SciPy 1.16.3; PyTorch 2.8.0+cu126.",
             "NumPy uses OpenBLAS 0.3.30 (ILP64). PyTorch CPU linear algebra is built with Intel MKL 2025.2.",
             "The original script fixes torch.set_num_threads(2); it does not fix NumPy/SciPy BLAS threads or a torch.linalg.lstsq driver.", ""]
    if repeat:
        lines += ["## Independent unmodified cold-process repeat", "",
                  f"Strict match to supplied expectation: {repeat['expected_matched']}/{repeat['expected_total']} values.",
                  f"Strict match to the initial local run: {repeat['initial_matched']}/{repeat['expected_total']} values.",
                  f"All iteration counts agree: {repeat['all_iteration_counts_match']}.",
                  f"Maximum absolute/relative change in field-error scores across the two local runs: {repeat['field_score_max_absolute_change']:.9e} / {repeat['field_score_max_relative_change']:.9e}.",
                  f"Maximum absolute change in reference-resolution scores: {repeat['reference_score_max_absolute_change']:.9e}.", ""]
        if repeat["strict_initial_repeat_agreement"]:
            lines += ["The independent local run passes the same strict comparison against the first local run (88/88), while still failing against the supplied expected file. Local run-to-run variability alone does not explain the observed mismatch to that file.", ""]
    if probe:
        lines += ["## Repeated GMRES with bit-identical inputs", "",
                  f"Repeated the provided GMRES {probe['repeats']} times on the same five right-hand sides and the same fixed S0 operator, on CPU with two Torch threads.",
                  f"Maximum relative/absolute solution change: {probe['max_solution_relative_change']:.9e} / {probe['max_solution_absolute_change']:.9e}.",
                  f"Reported residual range over loads and repetitions: {probe['minimum_reported_residual']:.9e} to {probe['maximum_reported_residual']:.9e}.",
                  f"Largest residual spread for one fixed load across repetitions: {probe['max_residual_spread_for_same_load']:.9e}.",
                  "This probe does not alter the original conformance script, algorithm settings, or official gate.", ""]
    lines += ["## What remains unresolved", "",
              "Backend sensitivity and any observed same-environment variability do not identify the original generator environment.",
              "A different generator library/backend or scientific source revision remains possible; none has been established from the supplied archive.",
              "A successful script exit and matching iteration counts do not close the strict numerical gate.",
              "The next required external input is the expected-value generator's environment report and source hashes, or a frozen reproducible environment; a small matrix/solution snapshot would let us isolate the first arithmetic divergence.",
              "No package downgrade, solver replacement, rounding of target values, or tolerance relaxation has been used."]
    (directory/"ENVIRONMENT_AUDIT_EN.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    request = """# Information needed to reproduce the CP6 expected values

The unmodified conformance test has completed on the specified workstation. We are
retaining the requested rtol=1e-8 gate with no additional absolute tolerance.
The attached files report the local values and the exact source hashes.

Could you provide the environment used to generate cp6_conformance_expected.json?

- OS/architecture and exact Python, NumPy, SciPy and PyTorch versions.
- NumPy/SciPy show_config(), PyTorch __config__.show(), and threadpoolctl.threadpool_info().
- OMP_NUM_THREADS, MKL_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_CBWR settings.
- The original scientific source hashes; requirements/conda lockfile or a container if available.
- If possible, a small snapshot of the normalized MFS matrix/pseudoinverse, the H1 reference
  fields, and one GMRES right-hand side and solution, so we can locate the first difference.

The current archive specifies the benchmark's requested workstation and PyTorch/CUDA
versions, but not this expected-value generation environment. No KGNet fitting or
neural baseline training has been launched before resolving conformance.
"""
    (directory/"EXPECTED_ENVIRONMENT_REQUEST_EN.md").write_text(request, encoding="utf-8")
    package_query(directory)
    refresh_manifest(directory)
    return output


def package_query(directory):
    directory = Path(directory)
    output = directory/"diagnostics/environment_audit"
    archive_path = ROOT/"CP6_Strict_Conformance_Environment_Query.zip"
    paths = [(directory/"ENVIRONMENT_AUDIT_EN.md", "ENVIRONMENT_AUDIT_EN.md"),
             (directory/"EXPECTED_ENVIRONMENT_REQUEST_EN.md", "EXPECTED_ENVIRONMENT_REQUEST_EN.md"),
             (directory/"environment.json", "local/environment.json"),
             (directory/"g0_conformance_comparison.csv", "local/first_comparison_to_expected.csv"),
             (directory/"cp6_conformance_M64.json", "local/first_actual.json"),
             (output/"environment_comparison.csv", "local/environment_comparison.csv"),
             (output/"repeat_02/cp6_conformance_M64.json", "local/repeat_actual.json"),
             (output/"repeat_02/comparison_to_initial.csv", "local/repeat_vs_first.csv"),
             (output/"repeat_02/summary.json", "local/repeat_summary.json"),
             (ROOT/"cp6_collect_generation_environment.py", "cp6_collect_generation_environment.py")]
    paths += [(file, "cp6/materials/"+file.name) for file in MATERIALS.iterdir()
              if file.is_file() and file.name != "cp6_conformance_M64.json"]
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, name in paths:
            if path.is_file():
                archive.write(path, name)
    return archive_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("repeat", "probe", "report", "evidence"))
    args = parser.parse_args()
    directory = prepare_run()
    if args.action == "repeat":
        repeat_unmodified(directory)
    elif args.action == "probe":
        same_input_probe(directory)
    elif args.action == "evidence":
        evidence(directory)
    else:
        write_report(directory)


if __name__ == "__main__":
    main()
