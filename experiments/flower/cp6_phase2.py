"""Authorization and process coordination for CP6 E4 training / E1 references."""
from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from cp6_driver import ROOT, prepare_run, read_json, write_json, require_conformance


def authorize(directory):
    directory = Path(directory)
    require_conformance(directory)
    selected = read_json(directory/"g0_selected.json")
    if selected["E_star"] > 1e-2 or not read_json(directory/"g0_integration_check.json")["passed"]:
        raise RuntimeError("G0 accuracy/integration gate does not authorize subsequent stages")
    path = directory/"training_authorization.json"
    if not path.exists():
        write_json(path, dict(time=datetime.now().isoformat(), user_request="Start subsequent training",
                              stages=["E4_training", "E1"], E_star=selected["E_star"],
                              E9_authorized=False, gpu_timing_during_training=False))
    for name in ("config.json", "config.yaml", "protocol.json"):
        record = read_json(directory/name)
        if record.get("E4_authorized_to_start") is not True or record.get("E4_launch_requires_new_user_decision") is not False:
            record.update(E4_authorized_to_start=True, E4_launch_requires_new_user_decision=False)
            write_json(directory/name, record)
    return directory


def status(directory=None):
    directory = Path(directory or prepare_run())
    result = {"directory": str(directory)}
    for stage in ("e4", "e1"):
        path = directory/f"{stage}_progress.json"
        result[stage] = read_json(path) if path.exists() else {"status": "not_started"}
    return result


def supervise(directory):
    """Long-lived coordinator; use from an independent VS Code kernel or OS task."""
    directory = authorize(directory)
    lock = directory/"phase2_supervisor.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    children, handles = [], []
    try:
        for stage, script in (("e4", "cp6_sun_flower.py"), ("e1", "cp6_references.py")):
            (directory/f"STOP_{stage.upper()}").unlink(missing_ok=True)
            log = (directory/"logs"/f"{stage}_stdout.log").open("a", encoding="utf-8", buffering=1)
            handles.append(log)
            env = os.environ.copy()
            env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="8",
                       MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8")
            child = subprocess.Popen([sys.executable, "-X", "utf8", str(ROOT/script),
                                      "--directory", str(directory)], cwd=ROOT, env=env,
                                     stdout=log, stderr=subprocess.STDOUT,
                                     creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            children.append((stage, child))
        while any(child.poll() is None for _, child in children):
            write_json(directory/"phase2_supervisor.json", dict(
                status="running", pid=os.getpid(), heartbeat=datetime.now().isoformat(),
                children=[dict(stage=s, launcher_pid=c.pid, returncode=c.poll()) for s,c in children]))
            time.sleep(10)
        codes = {s:c.returncode for s,c in children}
        stages = status(directory)
        success = all(c==0 for c in codes.values())
        paused = any("paused" in stages[s].get("status","") for s in codes)
        failed = any("fail" in stages[s].get("status","") for s in codes)
        write_json(directory/"phase2_supervisor.json", dict(
            status="failed" if failed or not success else "paused" if paused else "complete",
            pid=os.getpid(), finished=datetime.now().isoformat(), returncodes=codes))
    finally:
        for h in handles:
            h.close()
        lock.unlink(missing_ok=True)


def launch_from_notebook(directory=None):
    """Run this in the user's independent VS Code notebook, not a managed terminal."""
    directory = authorize(directory or prepare_run())
    lock = directory/"phase2_supervisor.lock"
    if lock.exists():
        raise RuntimeError(f"Supervisor lock exists: {lock}. Inspect progress before any restart.")
    stream = (directory/"logs/phase2_supervisor.log").open("a", encoding="utf-8")
    try:
        child = subprocess.Popen([sys.executable, "-X", "utf8", str(ROOT/"cp6_phase2.py"),
                                  "supervise", "--directory", str(directory)], cwd=ROOT,
                                 stdout=stream, stderr=subprocess.STDOUT,
                                 creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    finally:
        stream.close()
    time.sleep(3)
    if child.poll() is not None:
        raise RuntimeError("Coordinator exited; inspect logs/phase2_supervisor.log")
    print(f"Coordinator launched (PID {child.pid}). Inspect the next status cell for actual worker epochs.")
    return child.pid


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["authorize", "supervise", "status"])
    p.add_argument("--directory")
    args = p.parse_args()
    directory = Path(args.directory) if args.directory else prepare_run()
    if args.action == "authorize":
        print(authorize(directory))
    elif args.action == "status":
        print(status(directory))
    else:
        try:
            supervise(directory)
        except Exception:
            write_json(directory/"phase2_supervisor_error.json", dict(error=traceback.format_exc()))
            raise
