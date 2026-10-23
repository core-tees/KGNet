"""CPU-only validation, kept separate from GPU benchmark measurements."""
import os
from pathlib import Path
import subprocess
import sys

import paper1_checkpoint5 as cp5


def run():
    directory = cp5.directory()
    output = directory / "validation"
    output.mkdir(exist_ok=True)
    temporary = output / "tmp"
    temporary.mkdir(exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8",
               TEMP=str(temporary), TMP=str(temporary), TMPDIR=str(temporary))
    results = []
    for label, cwd, arguments in (
        ("cp5_tests", cp5.ROOT, ["-m", "unittest", "test_paper1_checkpoint5", "test_paper1_cp5_continuation", "test_restart_paper1_checkpoint5_queue", "-v"]),
        ("lgnn_release_tests", cp5.ROOT / "paper1_checkpoint5/lgnn-paper1", ["-m", "unittest", "discover", "-s", "tests", "-v"]),
    ):
        completed = subprocess.run([sys.executable, *arguments], cwd=cwd, env=env, capture_output=True, text=True, errors="replace")
        (output / f"{label}.txt").write_text(completed.stdout+completed.stderr, encoding="utf-8")
        results.append(dict(label=label, returncode=completed.returncode, log=f"validation/{label}.txt"))
        print(label, completed.returncode)
    frozen = cp5.read(directory / "frozen_inputs.json")
    differences = [name for name, digest in frozen.items() if cp5.c4.digest(directory / name) != digest]
    cp5.write(output / "checks.json", dict(updated=cp5.stamp(), tests=results, frozen_inputs_checked=len(frozen),
          changed_frozen_inputs=differences, GPU_benchmark_performed=False))
    if differences or any(r["returncode"] for r in results):
        raise RuntimeError("Checkpoint-5 validation failed; see retained logs")
    print("Frozen inputs unchanged:", len(frozen))


if __name__ == "__main__":
    run()
