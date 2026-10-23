"""Checkpoint 6 execution audit. Original scientific materials remain unchanged."""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(globals().get("CP6_PROJECT", Path(__file__).resolve().parent
                        if "__file__" in globals() else Path.cwd()))
MATERIALS = ROOT / "cp6" / "materials"
PROTOCOL = "review-v8-paper1-cp6-20261015"
RTOL = 1.0e-8
ATOL = 0.0
CLOCK_FIELDS = {"t_ref_s", "t_loads_s"}
WORK_ORDER = ["G0", "E4_training", "E1", "E2", "E3", "E4_evaluation", "E5", "E6", "E7", "E8"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False,
                                   default=lambda x: x.item() if isinstance(x, np.generic) else str(x)),
                         encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_run(directory=None):
    if directory is None and (ROOT / "latest.json").is_file():
        return Path(read_json(ROOT / "latest.json")["directory"])
    directory = Path(directory or ROOT / "results" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("inputs", "logs", "diagnostics", "figures", "models", "code", "timings"):
        (directory / name).mkdir(exist_ok=True)
    frozen = []
    for file in sorted(MATERIALS.iterdir()):
        if file.is_file() and file.name != "cp6_conformance_M64.json":
            destination = directory / "inputs" / file.name
            shutil.copy2(file, destination)
            frozen.append(dict(file=file.relative_to(ROOT).as_posix(), sha256=sha256(file),
                               copy_sha256=sha256(destination)))
    instructions = ROOT / "cp6" / "checkpoint6_instructions_paper1.md"
    shutil.copy2(instructions, directory / "inputs" / instructions.name)
    write_json(directory / "input_hashes.json", frozen)
    config = dict(protocol=PROTOCOL, created=datetime.now().isoformat(),
                  instructions_sha256=sha256(instructions),
                  materials=str(MATERIALS), conformance_M=64, conformance_rtol=RTOL,
                  conformance_atol=ATOL, conformance_clock_fields_excluded=sorted(CLOCK_FIELDS),
                  work_order=WORK_ORDER, discontinuous_coefficients=False,
                  kgnetv="Provided Liouville transform and second-kind GMRES; not a new A_h preconditioner",
                  G0=dict(q=[1, 2, 4, 8, 16], K=[2, 3, 5], boxes=["default", "tight"],
                          enrichment="also test only where existing implementation supports it safely",
                          collocation_points=2000, svd_rcond=1e-12,
                          train_per_cell="max(16,ceil(1024/q**2))",
                          validation_per_cell="max(4,ceil(256/q**2))",
                          accurate="minimum tuning load error at M=128",
                          cheap="minimum cost within factor 10 of accurate tuning error",
                          gate_pass=2e-3, gate_proceed_with_note=1e-2),
                  gmres=dict(rtol=1e-8, restart=50, max_iter=400),
                  offline_repeats=3, warmups=3, online_repeats=20,
                  test_data_used_for_selection=False, E9="not_run: requires Rami decision")
    write_json(directory / "config.json", config)
    (directory / "config.yaml").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_json(directory / "protocol.json", dict(
        protocol=PROTOCOL, original_materials_modified=False, expected_values_modified=False,
        clock_values="Not numerical conformance targets; retain measured timings",
        numeric_tolerance=dict(rtol=RTOL, atol=ATOL),
        cpu_threads=8, conformance_torch_threads=2,
        conformance_thread_exception="Unmodified supplied script explicitly sets torch threads to 2",
        requested_hardware="RTX 3070 Laptop 8 GiB; Ryzen 7 5800H; eight CPU threads",
        precision="KGNet/GMRES/Sun float64; Geo-FNO float32", tf32=False,
        no_test_selection=True, no_gpu_timings_during_training=True,
        offline="Three cold-process fits; Geo-FNO median of three independent seeds, one fit per seed; Sun one fit",
        online="Host-to-host; three warmups, twenty timed batches; cuda synchronization",
        E9="Optional; not authorized by this instruction"))
    record_environment(directory)
    update_status(directory, "not_run", "Conformance must pass before any G0 fit")
    write_json(ROOT / "latest.json", dict(directory=str(directory)))
    snapshot_code(directory)
    refresh_manifest(directory)
    return directory


def snapshot_code(directory):
    directory = Path(directory)
    for file in ROOT.glob("*.py"):
        shutil.copy2(file, directory / "code" / file.name)
    for file in ROOT.glob("*.ipynb"):
        shutil.copy2(file, directory / "code" / file.name)
    for name in ("runtime", "cp6"):
        source = ROOT/name
        target = directory/"code"/name
        shutil.copytree(source,target,dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def record_environment(directory):
    import scipy
    import torch
    from threadpoolctl import threadpool_info
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        np.show_config()
    environment = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                       processor=platform.processor(), numpy=np.__version__, scipy=scipy.__version__,
                       torch=torch.__version__, cuda_runtime=torch.version.cuda,
                       cuda_available=torch.cuda.is_available(), blas=threadpool_info(),
                       numpy_config=captured.getvalue(), torch_config=torch.__config__.show(),
                       gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    write_json(directory / "environment.json", environment)
    for command, name in (([sys.executable, "-m", "pip", "freeze"], "pip_freeze.txt"),
                          (["nvidia-smi"], "nvidia_smi.txt")):
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
        (directory / name).write_text(result.stdout + result.stderr, encoding="utf-8")


def numeric_comparison(actual, expected, rtol=RTOL, atol=ATOL):
    rows = []
    if set(actual) != set(expected):
        raise ValueError("Conformance field names differ from the supplied expectation")
    for field, reference in expected.items():
        if actual[field].get("coef") != reference["coef"]:
            raise ValueError(f"Incorrect coefficient name: {field}")
        for metric, value in reference.items():
            if metric in CLOCK_FIELDS or metric == "coef":
                continue
            target = np.asarray(value)
            observed = np.asarray(actual[field][metric])
            if observed.shape != target.shape:
                raise ValueError(f"Shape mismatch for {field}/{metric}")
            for index in np.ndindex(target.shape) if target.ndim else [()]:
                e, a = float(target[index]), float(observed[index])
                absolute = abs(a-e)
                relative = absolute / abs(e) if e else (0.0 if absolute == 0 else float("inf"))
                integer = np.issubdtype(target.dtype, np.integer)
                passed = bool(a == e) if integer else bool(np.isfinite(a) and absolute <= atol+rtol*abs(e))
                rows.append(dict(field=field, metric=metric,
                                 element="scalar" if not index else ",".join(map(str, index)),
                                 expected=e, actual=a, absolute_difference=absolute,
                                 relative_difference=relative, rtol=rtol, atol=atol,
                                 integer_exact=integer, passed=passed))
    return pd.DataFrame(rows)


def audit_conformance(directory, result_file=None):
    directory = Path(directory)
    active = directory / "g0_conformance.json"
    if active.is_file() and read_json(active).get("criterion") == "checkpoint6_amendment_1":
        from cp6_amendment1 import apply_amendment1
        return apply_amendment1(directory)
    result_file = Path(result_file or directory / "cp6_conformance_M64.json")
    expected = read_json(directory / "inputs" / "cp6_conformance_expected.json")
    actual = read_json(result_file)
    (directory / "timings").mkdir(exist_ok=True)
    np.save(directory / "timings" / "conformance_case_times_s.npy",
            np.array([[actual[field]["t_ref_s"], actual[field]["t_loads_s"]]
                      for field in expected]))
    frame = numeric_comparison(actual, expected)
    frame.to_csv(directory / "g0_conformance_comparison.csv", index=False)
    failed = frame[~frame.passed]
    metrics = frame[frame.metric.isin(["err_load", "err_corr", "masked"])]
    reference = frame[frame.metric.isin(["ref_res_load", "ref_res_corr"])]
    summary = dict(protocol=PROTOCOL, passed=bool(frame.passed.all()),
                   compared_numeric_values=len(frame), matched_values=int(frame.passed.sum()),
                   failed_values=len(failed), rtol=RTOL, atol=ATOL,
                   max_relative_difference=float(frame.relative_difference.max()),
                   max_field_error_relative_difference=float(metrics.relative_difference.max()),
                   max_field_error_absolute_difference=float(metrics.absolute_difference.max()),
                   max_reference_resolution_relative_difference=float(reference.relative_difference.max()),
                   all_iteration_counts_match=bool(frame[frame.integer_exact].passed.all()),
                   timing_fields_excluded=sorted(CLOCK_FIELDS),
                   expected_sha256=sha256(directory / "inputs" / "cp6_conformance_expected.json"),
                   actual_sha256=sha256(result_file),
                   script_sha256=sha256(directory / "inputs" / "cp6_conformance_test.py"),
                   test_double="Supplied B1 FFT+MFS; not KGNet and not a CP6 baseline",
                   next_action="G0 may proceed" if len(failed) == 0 else
                   "STOP: preserve strict conformance failure; do not start G0 or neural training")
    write_json(directory / "g0_conformance.json", summary)
    update_status(directory, "partial", summary["next_action"])
    failures = []
    if len(failed):
        failures = [dict(stage="G0.conformance", kind="numerical_mismatch",
                         details=f"{len(failed)}/{len(frame)} quantities exceed rtol={RTOL}, atol={ATOL}",
                         scientific_materials_changed=False, expected_values_changed=False)]
    pd.DataFrame(failures, columns=["stage", "kind", "details", "scientific_materials_changed",
                                   "expected_values_changed"]).to_csv(directory / "failures.csv", index=False)
    lines = ["# Checkpoint 6: initial conformance report", "",
             f"Protocol: `{PROTOCOL}`.", "",
             "The supplied test has been run before any KGNet flower fit or baseline training.",
             "The scientific inputs and expected JSON were not edited.", "",
             f"Strict numerical gate: **{'PASS' if summary['passed'] else 'FAIL'}**.",
             f"Compared {len(frame)} numerical values; {len(failed)} failed `rtol=1e-8, atol=0`.",
             "The recorded wall-clock times are not compared with another machine's times.",
             f"All iteration counts match: {summary['all_iteration_counts_match']}.",
             f"Maximum relative difference in the reported reference-grid resolutions: {summary['max_reference_resolution_relative_difference']:.8e}.",
             f"Maximum relative difference in the reported field-error scores: {summary['max_field_error_relative_difference']:.8e}.",
             f"Maximum absolute difference in those field-error scores: {summary['max_field_error_absolute_difference']:.8e}.",
             "", "## Meaning", "",
             "This is a conformance failure of the supplied classical test double, not a KGNet result or a failed G0 accuracy gate.",
             "The small absolute differences do not authorize silently relaxing the specified relative tolerance.",
             "A platform/linear-algebra sensitivity diagnosis is separate from the official gate.",
             "G0 and E1-E8 have not started. E9 remains optional and not authorized.",
             "", "## Largest error-score discrepancy", ""]
    worst = metrics.sort_values("relative_difference", ascending=False).iloc[0]
    lines.append(f"`{worst.field}/{worst.metric}[{worst.element}]`: expected {worst.expected:.17g}, "
                 f"observed {worst.actual:.17g}, relative difference {worst.relative_difference:.8e}.")
    (directory / "CONFORMANCE_NOTE_EN.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    refresh_manifest(directory)
    print(json.dumps(summary, indent=2), flush=True)
    print("\nNumerical mismatches:", flush=True)
    print(failed.to_string(index=False), flush=True)
    return frame, summary


def run_conformance(directory, adopt_existing=None):
    directory = Path(directory)
    output = directory / "cp6_conformance_M64.json"
    record = directory / "conformance_execution.json"
    if adopt_existing is not None:
        source = Path(adopt_existing).resolve()
        if source == output.resolve():
            raise ValueError("An adopted source must differ from the archived result")
        shutil.copy2(source, output)
        write_json(record, dict(mode="adopt_original_unmodified_script_result", source=str(source),
                                source_mtime=datetime.fromtimestamp(source.stat().st_mtime).isoformat(),
                                source_sha256=sha256(source), full_process_elapsed_s=None,
                                note="First execution was launched directly by Codex; per-case timings are in the original output JSON"))
    elif not output.exists():
        command = [sys.executable, "-X", "utf8", str(directory / "inputs" / "cp6_conformance_test.py"), "64"]
        started = time.perf_counter()
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        with (directory / "logs" / "conformance_stdout.txt").open("w", encoding="utf-8") as stdout:
            result = subprocess.run(command, cwd=directory, stdout=stdout, stderr=subprocess.STDOUT, env=env)
        write_json(record, dict(mode="original_script_subprocess", command=command,
                                returncode=result.returncode, elapsed_s=time.perf_counter()-started))
        if result.returncode:
            raise RuntimeError(f"Conformance script failed; see {directory/'logs/conformance_stdout.txt'}")
    return audit_conformance(directory, output)


def require_conformance(directory):
    path = Path(directory) / "g0_conformance.json"
    if not path.is_file() or not read_json(path)["passed"]:
        raise RuntimeError("Strict CP6 conformance has not passed. G0 and all E stages are locked; expected values and tolerance are unchanged.")
    conformance = read_json(path)
    if conformance.get("criterion") == "checkpoint6_amendment_1":
        if sha256(ROOT/"cp6/checkpoint6_amendment_1.md") != conformance["amendment_sha256"]:
            raise RuntimeError("The active amendment differs from its recorded source")
    for row in read_json(Path(directory) / "input_hashes.json"):
        if sha256(ROOT / row["file"]) != row["sha256"]:
            raise RuntimeError(f"Original CP6 material was edited after the audit: {row['file']}")


def update_status(directory, state, reason):
    items = ["G0", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "F8", "F9", "F2_addition"]
    rows = [dict(item=item, status=state if item == "G0" else "not_run",
                 reason=reason if item == "G0" else
                 "Optional; requires Rami decision" if item == "E9" else
                 "Not started: conformance and G0 prerequisites not satisfied") for item in items]
    pd.DataFrame(rows).to_csv(Path(directory) / "delivery_status.csv", index=False)


def refresh_manifest(directory):
    directory = Path(directory)
    rows = [dict(file=file.relative_to(directory).as_posix(), bytes=file.stat().st_size,
                 sha256=sha256(file)) for file in sorted(directory.rglob("*"))
            if file.is_file() and file.name not in ("file_manifest.csv",)
            and "__pycache__" not in file.parts]
    pd.DataFrame(rows).to_csv(directory / "file_manifest.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "conformance", "audit", "status"))
    parser.add_argument("--directory")
    parser.add_argument("--adopt-existing")
    args = parser.parse_args()
    directory = prepare_run(args.directory) if args.directory is None else Path(args.directory)
    if args.action == "conformance":
        run_conformance(directory, args.adopt_existing)
    elif args.action == "audit":
        audit_conformance(directory)
    elif args.action == "status":
        print(pd.read_csv(directory / "delivery_status.csv").to_string(index=False))
    else:
        print(directory)


if __name__ == "__main__" and not globals().get("CP6_NOTEBOOK_MODE", False):
    main()
