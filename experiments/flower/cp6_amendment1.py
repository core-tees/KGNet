"""Apply the user's CP6 amendment 1 without deleting the initial strict failure."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from cp6_driver import (ROOT, read_json, write_json, sha256, refresh_manifest)


def amendment_comparison(actual, expected):
    if set(actual) != set(expected):
        raise ValueError("Coefficient fields differ from the supplied expected file")
    rows = []
    for field, reference in expected.items():
        if actual[field]["coef"] != reference["coef"]:
            raise ValueError(f"Coefficient identity differs: {field}")
        for metric, value in reference.items():
            if metric == "coef" or metric in ("t_ref_s", "t_loads_s"):
                continue
            a, e = np.asarray(actual[field][metric]), np.asarray(value)
            if a.shape != e.shape:
                raise ValueError(f"Incorrect shape for {field}/{metric}")
            for index in np.ndindex(e.shape) if e.ndim else [()]:
                observed, target = float(a[index]), float(e[index])
                difference = abs(observed-target)
                relative = difference/abs(target) if target else (0.0 if difference == 0 else np.inf)
                if metric in ("iters_load", "iters_src"):
                    criterion, limit, checked = "integer_exact", 0.0, difference
                elif metric in ("ref_res_load", "ref_res_corr"):
                    criterion, limit, checked = "relative_difference", 1e-6, relative
                elif metric in ("err_load", "err_corr", "masked"):
                    criterion, limit, checked = "absolute_difference", 1e-8, difference
                elif metric == "relres":
                    criterion, limit, checked = "actual_residual_upper_bound", 1e-8, observed
                else:
                    raise ValueError(f"Metric not covered by amendment 1: {metric}")
                rows.append(dict(field=field, metric=metric,
                                 element="scalar" if not index else ",".join(map(str, index)),
                                 expected=target, actual=observed,
                                 absolute_difference=difference, relative_difference=relative,
                                 criterion=criterion, threshold=limit,
                                 checked_value=checked, passed=bool(np.isfinite(observed) and checked <= limit)))
    return pd.DataFrame(rows)


def apply_amendment1(directory):
    directory = Path(directory)
    amendment = ROOT/"cp6/checkpoint6_amendment_1.md"
    if not amendment.is_file():
        raise FileNotFoundError("The user-supplied amendment 1 is required")
    if "Replacement criterion" not in amendment.read_text(encoding="utf-8"):
        raise ValueError("Unexpected amendment document")
    strict_copy = directory/"g0_conformance_original_strict.json"
    if not strict_copy.exists():
        shutil.copy2(directory/"g0_conformance.json", strict_copy)
    history = directory/"history"
    history.mkdir(exist_ok=True)
    for filename in ("g0_conformance_comparison.csv", "CONFORMANCE_NOTE_EN.md", "conformance_decision.json"):
        if (directory/filename).is_file() and not (history/filename).exists():
            shutil.copy2(directory/filename, history/filename)
    notebook = ROOT/"Paper1_Checkpoint6_20261015.ipynb"
    old_notebook = history/"Paper1_Checkpoint6_before_amendment1.ipynb"
    if notebook.is_file() and not old_notebook.exists():
        shutil.copy2(notebook, old_notebook)
    shutil.copy2(amendment, directory/"inputs"/amendment.name)
    actual = read_json(directory/"cp6_conformance_M64.json")
    expected = read_json(directory/"inputs/cp6_conformance_expected.json")
    comparison = amendment_comparison(actual, expected)
    comparison.to_csv(directory/"g0_conformance_amendment1_comparison.csv", index=False)
    score = comparison[comparison.metric.isin(["err_load", "err_corr", "masked"])]
    resolution = comparison[comparison.metric.isin(["ref_res_load", "ref_res_corr"])]
    summary = dict(protocol="review-v8-paper1-cp6-20261015", criterion="checkpoint6_amendment_1",
                   passed=bool(comparison.passed.all()), compared_numeric_values=len(comparison),
                   matched_values=int(comparison.passed.sum()), amendment_sha256=sha256(amendment),
                   amendment_file=str(directory/"inputs"/amendment.name),
                   original_strict_result=str(strict_copy),
                   original_strict_comparison=str(directory/"g0_conformance_comparison.csv"),
                   original_FAIL_note=str(directory/"CONFORMANCE_NOTE_EN.md"),
                   max_error_score_absolute_difference=float(score.absolute_difference.max()),
                   max_reference_resolution_relative_difference=float(resolution.relative_difference.max()),
                   max_final_residual=float(comparison.loc[comparison.metric.eq("relres"), "actual"].max()),
                   all_iteration_counts_match=bool(comparison.loc[comparison.criterion.eq("integer_exact"), "passed"].all()),
                   next_action="G0 steps 2-5 only; report E_star before any E4 training")
    write_json(directory/"g0_conformance.json", summary)
    decision = directory/"conformance_decision_amendment1.json"
    if not decision.exists():
        write_json(decision, dict(recorded=datetime.now().isoformat(),
                                  user_authorization="Apply supplied amendment 1 and continue G0 steps 2-5",
                                  G0_authorized_to_start=summary["passed"], E4_authorized_to_start=False,
                                  amendment_sha256=sha256(amendment)))
    protocol = read_json(directory/"protocol.json")
    protocol.update(active_conformance_criterion="checkpoint6_amendment_1",
                    original_strict_gate_retained_as_historical=True,
                    conformance_amendment1=dict(iterations="exact", reference_rtol=1e-6,
                                               error_score_atol=1e-8, final_residual_max=1e-8,
                                               clocks="not compared"),
                    E4_launch_requires_new_user_decision=not (directory/"training_authorization.json").is_file())
    write_json(directory/"protocol.json", protocol)
    original_config = directory/"history/config_before_amendment1.json"
    if not original_config.exists():
        shutil.copy2(directory/"config.json", original_config)
    config = read_json(directory/"config.json")
    config.update(active_conformance_criterion="checkpoint6_amendment_1",
                  active_conformance_rules=protocol["conformance_amendment1"],
                  original_conformance_settings_are_historical=True,
                  E4_authorized_to_start=(directory/"training_authorization.json").is_file())
    write_json(directory/"config.json", config)
    write_json(directory/"config.yaml", config)
    state = pd.read_csv(directory/"delivery_status.csv")
    if not (directory/"g0_selected.json").exists():
        state.loc[state.item.eq("G0"), ["status", "reason"]] = ["partial", "Conformance PASS under amendment 1; execute fitting, sweep, selection and integration check"]
    state.to_csv(directory/"delivery_status.csv", index=False)
    (directory/"CONFORMANCE_AMENDMENT1_NOTE_EN.md").write_text(
        "# CP6 amendment 1: conformance PASS\n\n"
        f"{summary['matched_values']}/{summary['compared_numeric_values']} numerical checks pass the replacement criteria.\n\n"
        f"Largest error-score absolute discrepancy: {summary['max_error_score_absolute_difference']:.9e}.\n"
        f"Largest reference-resolution relative discrepancy: {summary['max_reference_resolution_relative_difference']:.9e}.\n"
        f"Largest final residual: {summary['max_final_residual']:.9e}.\n\n"
        "The original strict comparison and FAIL note remain in this delivery. The change is authorized by the supplied amendment, not an unrecorded tolerance override.\n\n"
        "Proceed with G0 steps 2-5 only. E4 remains unstarted pending the user's decision after receiving E_star and the integration check.\n",
        encoding="utf-8")
    refresh_manifest(directory)
    if not summary["passed"]:
        raise RuntimeError("The measured values did not pass amendment 1")
    return comparison, summary


if __name__ == "__main__":
    from cp6_driver import prepare_run
    frame, summary = apply_amendment1(prepare_run())
    print(frame.to_string(index=False))
    print(summary)
