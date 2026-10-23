"""CP6 G0 steps 2-5 only. No neural training/E4 entry point is included."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from datetime import datetime
import gc
import math
from pathlib import Path
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd
import psutil
import torch
from threadpoolctl import threadpool_limits

from cp6_driver import (ROOT, prepare_run, read_json, write_json, sha256,
                        require_conformance, refresh_manifest, snapshot_code)
from cp6_amendment1 import apply_amendment1
from cp6_flower_runtime import D, load_runtime, configure, cleanup, FlowerAdapter, pocket_cells
from cp6_reference import SWReference, REF_FACTOR
from cp6_kgnetv import KGNetV, rel_l2, masked_green_error


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class _Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, value):
        self.stream.write(value)
        self.log.write(value)
        self.log.flush()
        return len(value)

    def flush(self):
        self.stream.flush()
        self.log.flush()


@contextmanager
def exclusive_run(directory):
    """Prevent a notebook and a command-line run from sharing the GPU/results."""
    lock = Path(directory)/"g0.lock"
    if lock.exists():
        previous = read_json(lock)
        pid = int(previous["pid"])
        if psutil.pid_exists(pid):
            process = psutil.Process(pid)
            if abs(process.create_time()-previous["process_created"]) < 1:
                raise RuntimeError(f"G0 is already active in process {pid}; use the status cell, not a second run.")
        write_json(Path(directory)/"g0_history"/f"stale_lock_{time.time_ns()}.json", previous)
        lock.unlink()
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(descriptor)
    write_json(lock, dict(pid=os.getpid(), process_created=psutil.Process().create_time()))
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def case_id(spec):
    return f"{spec['box']}_q{spec['q']}_K{spec['K']}_e{int(spec['enrichment'])}"


def specifications():
    return [dict(box=box, q=q, K=K, enrichment=enrich)
            for box in ("default", "tight") for q in (1, 2, 4, 8, 16)
            for K in (2, 3, 5) for enrich in (False, True)]


def prepare_g0(directory):
    directory = Path(directory)
    require_conformance(directory)
    for name in ("g0_cases", "g0_references", "g0_history"):
        (directory/name).mkdir(exist_ok=True)
    protocol = directory/"g0_protocol.json"
    if not protocol.exists():
        write_json(protocol, dict(created=datetime.now().isoformat(), selection_grid=128,
                                  training_seed=2026, tuning_seed=D.SEED_TUNING,
                                  tuning_loads=1, tuning_sources=200, q=[1,2,4,8,16], K=[2,3,5],
                                  boxes=["default","tight"], enrichment=[False,True],
                                  reference_M=1152, reference_check_M=896,
                                  accurate_rule="lowest tuning-load E over all configurations",
                                  common_box_rule="accurate model selects the single box; cheap restricted to the same box",
                                  cheap_rule="minimum measured fit_s + plan_s with E_tune <= 10*E_star",
                                  identical_image_rule="duplicate no-op enrichments reuse the same fitted model and measurements, explicitly marked",
                                  source_cell_rule="equal train/validation source counts in each sampled occupied cell; no test data",
                                  sampler="seeded stratified rejection sampling; only certified wholly exterior cells skipped",
                                  pocket_rule="positive radial-level certificate on entire closed cell, recursively bounded by gradient Lipschitz norm",
                                  self_term="analytic square or exact rectangular cell mean",
                                  integration_rule="H1/JCP-load E at each M divided by same-model, same-M Laplace tuning E; required factor [1/3,3]",
                                  source_integration_rule="report both errors and matched-source Laplace controls; load factor is the stated primary wiring gate",
                                  E4_authorized=False, test_data_used_for_selection=False,
                                  definitions_sha256=sha256(ROOT/"cp6/materials/cp6_definitions.py"),
                                  runtime_hashes={p.name:sha256(p) for p in sorted((ROOT/"runtime").glob("*.py"))}))
    return directory


def progress(directory, phase, **values):
    write_json(Path(directory)/"g0_progress.json", dict(phase=phase, pid=os.getpid(),
                                                      updated=datetime.now().isoformat(), E4_started=False, **values))


def reference_box(directory, box_name):
    directory = prepare_g0(directory)
    file = directory/"g0_references"/f"laplace_tuning_{box_name}_M128.npz"
    D.BOX = tuple(D.DEFAULT_BOX if box_name == "default" else D.TIGHT_BOX)
    if file.is_file():
        with np.load(file, allow_pickle=False) as data:
            return {key:data[key] for key in data.files}
    progress(directory, "Laplace tuning reference", box=box_name)
    print(f"[G0/reference] {box_name}: M_eval=128, M_ref=1152, tuning sources=200", flush=True)
    pts, mask, _ = D.cell_grid(128)
    X = pts[mask.ravel()]
    tuning_load = D.load_family(1, D.SEED_TUNING)[0]
    xi = D.sample_interior(200, np.random.default_rng(D.SEED_TUNING))
    np.save(directory/"g0_references"/"tuning_sources.npy", xi)
    load = lambda x: D.eval_load(tuning_load, x)
    started = time.perf_counter()
    with threadpool_limits(limits=8):
        reference = SWReference(1152).factor(D.H_poly(0))
        u = reference.restrict(reference.solve_load(load), 128)
        C = []
        for index, source in enumerate(xi):
            C.append(reference.restrict(reference.solve_corrector(source), 128))
            if (index+1) % 25 == 0:
                print(f"[G0/reference] {box_name}: {index+1}/200 correctors", flush=True)
                progress(directory, "Laplace tuning reference", box=box_name, source=index+1)
        factor_s = reference.factor_s
        del reference
        gc.collect()
        check = SWReference(896).factor(D.H_poly(0))
        u_check = check.restrict(check.solve_load(load), 128)
        del check
    result = dict(X=X, mask=mask, xi=xi, u=u, C=np.asarray(C), f=load(X),
                  box=np.asarray(D.BOX), M_ref=np.array(1152), M_check=np.array(896),
                  load_reference_resolution=np.array(rel_l2(u_check, u)),
                  generation_s=np.array(time.perf_counter()-started), factor_s=np.array(factor_s))
    np.savez_compressed(file, **result)
    return result


def load_model(directory, spec):
    ns, domain = configure(spec)
    file = Path(directory)/"models"/(case_id(spec)+".pt")
    stored = torch.load(file, map_location="cpu", weights_only=False)
    if stored["spec"] != spec:
        raise ValueError("Saved KGNet specification differs")
    model = ns["LGNNModel2D"](domain, spec["q"], spec["K"], stored["alpha"],
                              use_a0=True, alpha_mode="cellwise")
    model.solver_backend = stored["solver_backend"]
    return ns, domain, model, stored


def _fit(directory, spec):
    ns, domain = configure(spec)
    q, K = spec["q"], spec["K"]
    original = ns["_box_cell_projected_solve"]
    counts = [0]

    def observed(*args, **kwargs):
        result = original(*args, **kwargs)
        counts[0] += 1
        if counts[0] == 1 or counts[0] % 10 == 0:
            print(f"[G0/fit] {case_id(spec)}: solved source cells={counts[0]}", flush=True)
            progress(directory, "GPU MFS-SVD fit", current_case=case_id(spec), solved_cells=counts[0])
        return result

    ns["_box_cell_projected_solve"] = observed
    sync(); started = time.perf_counter()
    try:
        trained = ns["train_lgnn_cellwise_gpu"](
            domain, q=q, K=K, n_sources=1024, n_boundary=2000, seed=2026,
            sources_per_cell=max(16, math.ceil(1024/q**2)),
            val_sources_per_cell=max(4, math.ceil(256/q**2)), rcond=1e-12)
    finally:
        ns["_box_cell_projected_solve"] = original
    sync()
    metadata = {key:value for key,value in trained.items()
                if key not in ("model", "alpha", "C_omega") and not isinstance(value, torch.Tensor)}
    metadata["fit_wall_s"] = time.perf_counter()-started
    stored = dict(spec=spec, alpha=trained["model"].alpha.cpu(), metadata=metadata,
                  solver_backend=trained["solver_backend"],
                  training_sources=trained["C_omega"]["xs"], boundary=trained["C_omega"]["xb"])
    torch.save(stored, directory/"models"/(case_id(spec)+".pt"))
    return trained["model"], domain, metadata


def run_case(directory, spec, retry_failed=False):
    directory = prepare_g0(directory)
    result_file = directory/"g0_cases"/(case_id(spec)+".json")
    if result_file.exists():
        previous = read_json(result_file)
        if previous.get("status") == "ok" or not retry_failed:
            return previous
        write_json(directory/"g0_history"/(case_id(spec)+"_"+datetime.now().strftime("%H%M%S")+".json"), previous)
    ns, domain = configure(spec)
    if spec["enrichment"] and len(pocket_cells(domain.box, spec["q"])) == 0:
        base_spec = dict(spec, enrichment=False)
        base = run_case(directory, base_spec, retry_failed)
        if base["status"] == "ok":
            original = directory/"models"/(case_id(base_spec)+".pt")
            stored = torch.load(original, map_location="cpu", weights_only=False)
            stored["spec"] = spec
            torch.save(stored, directory/"models"/(case_id(spec)+".pt"))
        result = dict(base, **spec, case_id=case_id(spec), shared_measurement_with=case_id(base_spec),
                      identical_image_set=True)
        write_json(result_file, result)
        return result
    print(f"[G0/case] {case_id(spec)}", flush=True)
    progress(directory, "GPU MFS-SVD fit", current_case=case_id(spec), solved_cells=0)
    adapter = model = None
    try:
        reference = reference_box(directory, spec["box"])
        ns, domain = configure(spec)
        torch.cuda.reset_peak_memory_stats()
        model_file = directory/"models"/(case_id(spec)+".pt")
        if model_file.exists():
            ns, domain, model, stored = load_model(directory, spec)
            metadata = stored["metadata"]
        else:
            model, domain, metadata = _fit(directory, spec)
        sync(); started = time.perf_counter()
        adapter = FlowerAdapter(model, domain, 128)
        sync(); plan_s = time.perf_counter()-started
        if not np.array_equal(adapter.X, reference["X"]):
            raise ValueError("Tuning receivers differ from reference receivers")
        prediction = adapter.S0_apply(reference["f"][None]).cpu().numpy()[0]
        C = adapter.corrector0(reference["xi"], reference["X"])
        errors = rel_l2(C, reference["C"])
        direct_check = adapter.sparse_direct_diagnostic()
        sparse_error = direct_check["relative_difference"]
        if direct_check["term_scaled_difference"] > 1e-12:
            raise RuntimeError(f"Merged FFT/direct difference exceeds numerical term scale: {direct_check}")
        E = float(rel_l2(prediction, reference["u"]))
        result = dict(spec, case_id=case_id(spec), status="ok", M=128,
                      n_cell=int(metadata["occupied_source_cells"]), N_qK=model.n_img,
                      N_auxiliary=model.n_auxiliary, P=model.n_columns,
                      P_active=1+int(metadata["occupied_source_cells"])*model.n_img,
                      retained_rank=int(metadata["rank"]), cond=float(metadata["eff_cond"]),
                      projected_raw_condition=float(metadata["mfs_projected_raw_eff_cond"]),
                      projection_error=float(metadata["mfs_projection_error"]),
                      fit_s=float(metadata["fit_wall_s"]), fit_solver_s=float(metadata["train_time"]),
                      plan_s=plan_s, selection_cost_s=float(metadata["fit_wall_s"])+plan_s,
                      E_tune=E, corrector_median_tune=float(np.median(errors)),
                      corrector_p95_tune=float(np.quantile(errors,.95)),
                      train_residual=float(metadata["train_residual"]),
                      validation_residual=float(metadata["val_residual"]),
                      actual_training_sources=int(metadata["actual_Ns"]),
                      actual_validation_sources=int(metadata["actual_val_sources"]),
                      self_scheme=adapter.plan["freespace_self_scheme"],
                      sparse_direct_relative_difference=sparse_error,
                      sparse_direct_term_scaled_difference=direct_check["term_scaled_difference"],
                      sparse_direct_cancellation_indicator=direct_check["cancellation_indicator"],
                      max_abs_coefficient=direct_check["max_abs_coefficient"],
                      cancellation_limited_diagnostic=bool(sparse_error > 1e-8),
                      reference_load_resolution=float(reference["load_reference_resolution"]),
                      peak_gpu_mib=torch.cuda.max_memory_allocated()/1024**2,
                      shared_measurement_with="", identical_image_set=False,
                      source_sha256=sha256(ROOT/"cp6_g0.py"), E4_started=False)
        np.savez_compressed(directory/"g0_cases"/(case_id(spec)+"_tuning_scores.npz"),
                            corrector_errors=errors, prediction=prediction, reference=reference["u"])
        print(f"[G0/result] {case_id(spec)} E_tune={E:.8e}, C_median={np.median(errors):.6e}, fit={result['fit_s']:.2f}s", flush=True)
        if sparse_error > 1e-8:
            print(f"[G0/roundoff] relative={sparse_error:.3e}, term-scaled={direct_check['term_scaled_difference']:.3e}, cancellation={direct_check['cancellation_indicator']:.3e}",flush=True)
    except Exception as error:
        result = dict(spec, case_id=case_id(spec), status="failed", E_tune=None,
                      reason=repr(error), traceback=traceback.format_exc(), E4_started=False)
        print(result["traceback"], flush=True)
    finally:
        del adapter, model
        cleanup()
    write_json(result_file, result)
    return result


def summarize(directory):
    directory = Path(directory)
    rows = [read_json(file) for file in sorted((directory/"g0_cases").glob("*.json"))]
    table = pd.DataFrame(rows)
    if len(table):
        leading = ["box","q","K","enrichment","n_cell","N_qK","P","retained_rank","cond","fit_s","plan_s","E_tune","corrector_median_tune","corrector_p95_tune"]
        table = table.reindex(columns=[name for name in leading if name in table]+[name for name in table if name not in leading])
    table.to_csv(directory/"g0_kgnet_flower_sweep.csv", index=False)
    failures_file = directory/"failures.csv"
    failures = pd.read_csv(failures_file) if failures_file.exists() else pd.DataFrame()
    if "item" in failures:
        failures = failures[~failures.item.astype(str).str.startswith("G0/fit/")]
    if len(table) and "status" in table:
        failed = table[table.status.eq("failed")]
        records = [dict(item="G0/fit/"+row.case_id, reason=row.reason,
                        original_materials_modified=False, expected_values_changed=False)
                   for row in failed.itertuples()]
        failures = pd.concat([failures,pd.DataFrame(records)], ignore_index=True)
    failures.to_csv(failures_file,index=False)
    return table


def select_configurations(directory):
    directory = Path(directory)
    table = summarize(directory)
    if len(table) != len(specifications()):
        raise RuntimeError("Full G0 sweep must finish before selecting models")
    good = table[table.status.eq("ok") & np.isfinite(pd.to_numeric(table.E_tune))].copy()
    if good.empty:
        raise RuntimeError("All G0 configurations failed; no selected model")
    accurate = good.sort_values(["E_tune", "selection_cost_s"]).iloc[0]
    candidates = good[good.box.eq(accurate.box) & good.E_tune.le(10*accurate.E_tune)]
    cheap = candidates.sort_values(["selection_cost_s", "E_tune"]).iloc[0]
    def compact(row):
        return dict(spec=dict(box=row.box, q=int(row.q), K=int(row.K), enrichment=bool(row.enrichment)),
                    case_id=row.case_id, E_tune=float(row.E_tune), selection_cost_s=float(row.selection_cost_s),
                    corrector_median_tune=float(row.corrector_median_tune), corrector_p95_tune=float(row.corrector_p95_tune))
    E = float(accurate.E_tune)
    decision = "PASS" if E <= 2e-3 else "PROCEED_WITH_BRACKET_NOTE" if E <= 1e-2 else "STOP"
    selected = dict(box=accurate.box, accurate=compact(accurate), cheap=compact(cheap), E_star=E,
                    gate_decision=decision, complete_sweep_rows=len(table),
                    failed_configurations=int(table.status.eq("failed").sum()),
                    cost_definition="fit_s + plan_s; no test-load error or timing used in selection",
                    E4_started=False, E4_requires_new_user_decision=True)
    write_json(directory/"g0_selected.json", selected)
    return selected


def _integration_reference(directory, box, M):
    file = Path(directory)/"g0_references"/f"integration_{box}_M{M}.npz"
    D.BOX = tuple(D.DEFAULT_BOX if box == "default" else D.TIGHT_BOX)
    if file.exists():
        with np.load(file,allow_pickle=False) as data:
            return {key:data[key] for key in data.files}
    mf = M*REF_FACTOR[M][0]
    pts, mask, _ = D.cell_grid(M)
    X = pts[mask.ravel()]
    load = D.load_family(1,D.SEED_TUNING)[0]
    with threadpool_limits(limits=8):
        laplace = SWReference(mf).factor(D.H_poly(0))
        laplace_tune = laplace.restrict(laplace.solve_load(lambda x:D.eval_load(load,x)),M)
        laplace_jcp = laplace.restrict(laplace.solve_load(D.jcp_load),M)
        laplace_C = np.stack([laplace.restrict(laplace.solve_corrector(xi),M) for xi in D.JCP_SOURCES])
        del laplace
        gc.collect()
        ref = SWReference(mf).factor(D.H_poly(1))
        u = ref.restrict(ref.solve_load(D.jcp_load),M)
        C = np.stack([ref.restrict(ref.solve_corrector(xi),M) for xi in D.JCP_SOURCES])
    result = dict(X=X,u=u,C=C,laplace_tune=laplace_tune,laplace_jcp=laplace_jcp,laplace_C=laplace_C)
    np.savez_compressed(file,**result)
    return result


def integration_check(directory, selected):
    directory = Path(directory)
    spec = selected["accurate"]["spec"]
    rows, source_rows = [], []
    for M in (64,128):
        progress(directory,"H1 integration check",M=M, current_case=case_id(spec))
        reference = _integration_reference(directory,spec["box"],M)
        ns,domain,model,_ = load_model(directory,spec)
        adapter = FlowerAdapter(model,domain,M)
        coef = D.H_poly(1)
        solver = KGNetV(M,adapter.S0_apply,adapter.corrector0,device=ns["DEVICE"],
                        dtype=torch.float64,rtol=1e-8,restart=50,max_iter=400).set_coefficient(coef)
        prediction,iterations,residual = solver.solve_loads(D.jcp_load(adapter.X)[None])
        corrector,itc,rrc = solver.solve_sources(D.JCP_SOURCES)
        predicted = prediction.cpu().numpy()[0]
        C = corrector.cpu().numpy()
        tune = D.load_family(1,D.SEED_TUNING)[0]
        laplace = adapter.S0_apply(D.eval_load(tune,adapter.X)[None]).cpu().numpy()[0]
        baseline_E = float(rel_l2(laplace,reference["laplace_tune"]))
        error = float(rel_l2(predicted,reference["u"]))
        ratio = error/baseline_E
        converged = bool((iterations >= 0).all() and (itc >= 0).all() and
                         float(residual.max()) <= 1e-8 and float(rrc.max()) <= 1e-8)
        C0 = adapter.corrector0(D.JCP_SOURCES,adapter.X)
        C0_errors = rel_l2(C0,reference["laplace_C"])
        errors = rel_l2(C,reference["C"])
        for i,xi in enumerate(D.JCP_SOURCES):
            source_rows.append(dict(M=M,source_id=i,x=float(xi[0]),y=float(xi[1]),
                                    corrector_error=float(errors[i]),laplace_corrector_error=float(C0_errors[i]),
                                    masked_error=masked_green_error(C[i],reference["C"][i],adapter.X,xi,
                                                                    coef.s(adapter.X),float(coef.s(xi[None])[0])),
                                    iterations=int(itc[i]),final_residual=float(rrc[i])))
        rows.append(dict(M=M,laplace_tuning_error=baseline_E,H1_JCP_load_error=error,
                         H1_to_Laplace_ratio=ratio,within_factor_three=bool(1/3 <= ratio <= 3),
                         GMRES_converged=converged,iterations=int(iterations[0]),final_residual=float(residual.max()),
                         corrector_median=float(np.median(errors)),corrector_max=float(np.max(errors))))
        print(f"[G0/integration] M={M}, H1={error:.7e}, Laplace={baseline_E:.7e}, ratio={ratio:.5g}",flush=True)
        del adapter,model,solver
        cleanup()
    pd.DataFrame(rows).to_csv(directory/"g0_integration_loads.csv",index=False)
    pd.DataFrame(source_rows).to_csv(directory/"g0_integration_sources.csv",index=False)
    result = dict(passed=bool(all(row["within_factor_three"] and row["GMRES_converged"] for row in rows)),
                  comparator="same-model, same-grid Laplace tuning-load error",loads=rows,sources=source_rows,
                  gmres=dict(rtol=1e-8,restart=50,max_iter=400),E4_started=False)
    write_json(directory/"g0_integration_check.json",result)
    return result


def lattice_figure(directory, selected):
    from plot_g0_lattice import plot_selected_lattice
    return plot_selected_lattice(directory, selected)


def finalize_g0(directory,selected,integration):
    directory=Path(directory)
    status=pd.read_csv(directory/"delivery_status.csv")
    complete=integration is not None and integration["passed"]
    reason=f"E_star={selected['E_star']:.9e}; accuracy gate={selected['gate_decision']}; integration={'PASS' if complete else 'not passed/not run'}; E4 awaits user decision"
    status.loc[status.item.eq("G0"),["status","reason"]]=["delivered" if complete else "partial",reason]
    status.loc[status.item.eq("F2_addition"),["status","reason"]]=["delivered","Flower lattice PNG and CSV generated"]
    status.to_csv(directory/"delivery_status.csv",index=False)
    report=["# CP6 G0 gate result", "",reason,"",f"Common box: {selected['box']}.",
            f"Accurate: {selected['accurate']}.",f"Cheap: {selected['cheap']}.","",
            "Cheap selection uses measured fitting plus FFT preparation, within ten times the best tuning-load error and in the accurate model's selected box.",
            "The complete sweep includes failures and explicitly marked identical-image shared measurements.",
            "Conformance passed the authorized amendment; the original strict FAIL record is retained.",
            "No E4 or other baseline training has started. Wait for the user's decision."]
    (directory/"G0_GATE_NOTE_EN.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    progress(directory,"G0 complete - awaiting user decision",selected=selected,integration_passed=complete)
    from report_g0 import generate
    generate(directory)
    snapshot_code(directory)
    refresh_manifest(directory)


def _run_g0_unlocked(directory,retry_failed=False,limit=None):
    require_conformance(directory)
    progress(directory,"G0 started",total_configurations=len(specifications()),E4_authorized=False)
    for box in ("default","tight"):
        reference_box(directory,box)
    specs=specifications()
    if limit is not None:
        specs=specs[:limit]
    for index,spec in enumerate(specs):
        result=run_case(directory,spec,retry_failed)
        table=summarize(directory)
        progress(directory,"G0 sweep",completed=len(table),total_configurations=60,
                 last_case=case_id(spec),last_status=result["status"])
        if (directory/"STOP_G0_AFTER_CASE").exists():
            progress(directory,"G0 paused after saved case",completed=len(table),last_case=case_id(spec))
            return table
    if limit is not None and len(table)<60:
        return table
    selected=select_configurations(directory)
    integration=integration_check(directory,selected)
    lattice_figure(directory,selected)
    finalize_g0(directory,selected,integration)
    return selected


def run_g0(directory=None,retry_failed=False,limit=None):
    directory=prepare_g0(directory or prepare_run())
    with exclusive_run(directory), (directory/"logs/g0_run.log").open("a",encoding="utf-8") as log, \
         redirect_stdout(_Tee(sys.stdout,log)), redirect_stderr(_Tee(sys.stderr,log)), threadpool_limits(limits=8):
        print(f"[G0/resume] {datetime.now().isoformat()}, pid={os.getpid()}, retry_failed={retry_failed}",flush=True)
        return _run_g0_unlocked(directory,retry_failed,limit)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("references","run","status"))
    parser.add_argument("--limit",type=int)
    parser.add_argument("--retry-failed",action="store_true")
    args=parser.parse_args()
    directory=prepare_run()
    if args.action=="references":
        prepare_g0(directory)
        with exclusive_run(directory):
            for box in ("default","tight"):
                reference_box(directory,box)
    elif args.action=="status":
        print(read_json(directory/"g0_progress.json") if (directory/"g0_progress.json").exists() else "G0 not started")
        print(summarize(directory).to_string(index=False))
    else:
        print(run_g0(directory,retry_failed=args.retry_failed,limit=args.limit))


if __name__=="__main__":
    main()
