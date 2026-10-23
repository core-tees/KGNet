"""Run on the machine that GENERATED the CP6 expected JSON; no scientific solves."""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import platform
import sys


def captured(function):
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        function()
    return output.getvalue()


def collect(materials=None):
    report = dict(collected_at=datetime.now().isoformat(), python=sys.version,
                  executable=sys.executable, OS=platform.platform(), machine=platform.machine(),
                  CPU=platform.processor(), environment_role="Set to expected-value generator only if run there",
                  thread_environment={key: os.environ.get(key) for key in
                                      ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                       "MKL_DYNAMIC", "MKL_CBWR", "OMP_DYNAMIC", "NUMEXPR_NUM_THREADS")})
    for name in ("numpy", "scipy", "torch"):
        try:
            module = importlib.import_module(name)
            entry = dict(version=module.__version__, path=module.__file__)
            if name in ("numpy", "scipy"):
                entry["show_config"] = captured(module.show_config)
            else:
                entry.update(config=module.__config__.show(), cuda_runtime=module.version.cuda,
                             torch_threads=module.get_num_threads(),
                             default_dtype=str(module.get_default_dtype()),
                             deterministic_algorithms=module.are_deterministic_algorithms_enabled())
            report[name] = entry
        except Exception as error:
            report[name] = dict(error=repr(error))
    try:
        from threadpoolctl import threadpool_info
        report["threadpools"] = threadpool_info()
    except ImportError:
        report["threadpools"] = "threadpoolctl not installed; no packages installed by this script"
    if materials is not None:
        materials = Path(materials)
        names = ("cp6_conformance_test.py", "cp6_conformance_expected.json", "cp6_definitions.py",
                 "cp6_kgnetv.py", "cp6_reference.py", "b1_standin_vc_core.py")
        report["scientific_source_hashes"] = {
            name: hashlib.sha256((materials/name).read_bytes()).hexdigest()
            if (materials/name).is_file() else "not found" for name in names}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--materials", default=str(Path(__file__).resolve().parent/"cp6/materials"))
    parser.add_argument("--output", default="cp6_expected_generator_environment.json")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing environment report: {output}")
    output.write_text(json.dumps(collect(args.materials), indent=2), encoding="utf-8")
    print(output.resolve())


if __name__ == "__main__":
    main()
