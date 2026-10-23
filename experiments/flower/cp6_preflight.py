"""Read-only host workload check. Never kills or pauses another user's program."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import time

import psutil

COMPUTE_NAMES = re.compile(r"python|jupyter|matlab|moose|wsl|octave", re.I)
TRAIN_COMMAND = re.compile(r"train|paper2|p2_original|GF-Net|checkpoint5|cp6_sun_flower", re.I)


def inspect_workload(interval=3.0):
    own = psutil.Process()
    ancestors = {p.pid for p in own.parents()} | {own.pid}
    visible = set(psutil.pids())
    snapshots, denied = {}, []
    for pid in visible:
        try:
            p = psutil.Process(pid)
            name = p.name()
            if COMPUTE_NAMES.search(name) and pid not in ancestors:
                snapshots[pid] = dict(pid=pid,name=name,cmdline=p.cmdline(),
                                      cpu_start=sum(p.cpu_times()[:2]),created=p.create_time())
        except (psutil.AccessDenied,psutil.NoSuchProcess):
            denied.append(pid)
    query = subprocess.run(["nvidia-smi","--query-compute-apps=pid,process_name",
                            "--format=csv,noheader"],capture_output=True,text=True,errors="replace")
    gpu_pids = set()
    for line in query.stdout.splitlines():
        try:
            gpu_pids.add(int(line.split(",",1)[0].strip()))
        except ValueError:
            pass
    time.sleep(interval)
    suspects, programs = [], []
    for pid,row in snapshots.items():
        try:
            process = psutil.Process(pid)
            if abs(process.create_time()-row["created"])>1:
                continue
            cpu_s = max(0.,sum(process.cpu_times()[:2])-row.pop("cpu_start"))
            row.update(cpu_seconds_during_check=cpu_s,gpu_context=pid in gpu_pids)
            programs.append(row)
            command = " ".join(row["cmdline"])
            if cpu_s>.05 or (TRAIN_COMMAND.search(command) and pid in gpu_pids):
                suspects.append(row)
        except (psutil.AccessDenied,psutil.NoSuchProcess):
            pass
    gpu = subprocess.run(["nvidia-smi","--query-gpu=name,utilization.gpu,memory.used",
                          "--format=csv,noheader"],capture_output=True,text=True,errors="replace")
    invisible = sorted(gpu_pids-visible)
    # An isolated managed shell may report only itself, while nvidia-smi exposes
    # host PIDs. Absence from that process list is not proof of an idle host.
    unreadable_gpu=sorted(gpu_pids.intersection(denied))
    incomplete = bool(invisible or unreadable_gpu) or len(visible)<20
    verdict = ("blocked_competing_compute" if suspects else
               "unknown_process_visibility" if incomplete or query.returncode else
               "pass_no_visible_competing_compute")
    return dict(recorded_utc=datetime.now(timezone.utc).isoformat(),inspector_pid=os.getpid(),
                visible_process_count=len(visible),process_visibility_incomplete=incomplete,
                gpu_pids_not_visible=invisible,other_compute_programs=programs,
                unreadable_gpu_processes=unreadable_gpu,
                suspected_competing_computation=suspects,unreadable_pids=denied,
                gpu_summary=gpu.stdout.strip(),nvidia_query_returncode=query.returncode,
                nvidia_query_stderr=query.stderr,verdict=verdict,
                any_process_modified=False)


def check_host(directory, save=True, filename='e23_host_preflight.json'):
    record = inspect_workload()
    if save:
        from cp6_driver import write_json
        write_json(Path(directory)/filename,record)
        history=Path(directory)/'diagnostics/host_checks'
        write_json(history/f'{Path(filename).stem}_{time.time_ns()}.json',record)
    print(json.dumps(record,indent=2,ensure_ascii=False))
    return record


def require_clear_host(directory, filename='e23_host_preflight.json'):
    record = check_host(directory,filename=filename)
    if record["verdict"]!="pass_no_visible_competing_compute":
        raise RuntimeError("Formal CP6 timing held: competing computation or incomplete host visibility. "
                           f"Inspect {filename} from the independent VS Code kernel. "
                           "No other process was stopped.")
    return record


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--directory")
    args=p.parse_args()
    if args.directory:
        check_host(args.directory)
    else:
        print(json.dumps(inspect_workload(),indent=2))
