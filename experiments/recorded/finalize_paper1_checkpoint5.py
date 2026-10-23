"""Snapshot source/progress into the checkpoint-5 notebook and local delivery."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import traceback

import paper1_checkpoint5 as cp5


def snapshot():
    root, directory = cp5.ROOT, cp5.directory()
    notebook = root / "Paper1_Checkpoint5_20261007.ipynb"
    book = json.loads(notebook.read_text(encoding="utf-8"))
    namespace = {"__name__": "checkpoint5_notebook_snapshot"}
    execution = 0
    for cell in book["cells"]:
        if cell["cell_type"] != "code":
            continue
        execution += 1
        outputs = []
        def display(value):
            output = value.to_string(index=False) if hasattr(value, "to_string") else repr(value)
            outputs.append(dict(output_type="display_data", data={"text/plain": [output]}, metadata={}))
        namespace["display"] = display
        stream = io.StringIO()
        try:
            with redirect_stdout(stream):
                source="".join(cell["source"])
                if "cp5.launch(" in source:
                    print("Background launch/pause controls are not executed while snapshotting results; see launcher.json and the progress cell.")
                else:
                    exec(compile(source, f"CP5-notebook-cell-{execution}", "exec"), namespace)
        except Exception as error:
            outputs.append(dict(output_type="error", ename=type(error).__name__, evalue=str(error), traceback=traceback.format_exc().splitlines()))
            raise
        finally:
            if stream.getvalue():
                outputs.insert(0, dict(output_type="stream", name="stdout", text=stream.getvalue().splitlines(keepends=True)))
            cell.update(execution_count=execution, outputs=outputs)
    book["metadata"]["checkpoint5_snapshot"] = dict(updated=cp5.stamp(), run_directory=str(directory),
          note="Setup/status/results cells executed; launch controls skipped to avoid duplicate jobs. Completion is determined only by delivery_status.csv.")
    notebook.write_text(json.dumps(book, indent=1), encoding="utf-8")
    files = ["Paper1_Checkpoint5_20261007.ipynb", "paper1_checkpoint5.py", "paper1_cp5_matching.py",
             "paper1_cp5_sun.py", "paper1_cp5_neural.py", "build_paper1_checkpoint5_notebook.py",
             "finalize_paper1_checkpoint5.py", "test_paper1_checkpoint5.py", "verify_paper1_checkpoint5.py", "prepare_paper1_cp5_lgnn_repository.py",
             "paper1_cp5_sun_evaluation.py", "prepare_paper1_cp5_complete_repository.py", "finalize_paper1_cp5_completion.py", "test_paper1_cp5_continuation.py",
             "paper1_checkpoint2.py", "paper1_checkpoint3.py", "paper1_checkpoint4.py", "paper1_cp4_kernels.py",
             "paper1_cp3_point_addendum.py", "paper1_cp3_point_geofno.py", "paper1_cp3_sw_point.py", "paper1_cp4_sw_interpolation.py"]
    missing = [name for name in files if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(missing)
    for name in files:
        shutil.copy2(root / name, directory / "code" / name)
    cp5.write(directory / "code/source_snapshot.json", {name: cp5.c4.digest(root / name) for name in files})
    if not (directory / "failures.csv").exists():
        import pandas as pd
        pd.DataFrame(columns=["stage", "method", "domain", "status", "error", "log"]).to_csv(directory / "failures.csv", index=False)
    print(notebook)
    print(directory / "CHECKPOINT5_RESULTS_EN.md")
    return notebook


if __name__ == "__main__":
    snapshot()
