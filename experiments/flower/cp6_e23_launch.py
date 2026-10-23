"""Independent VS Code launcher for the sequential CP6 E2/E3 workload."""
from pathlib import Path
import os
import subprocess
import sys
import time

from cp6_driver import ROOT,prepare_run,read_json,write_json
from cp6_preflight import require_clear_host


def launch(directory=None):
    directory=Path(directory or prepare_run())
    require_clear_host(directory)
    if (directory/'e23.lock').exists():
        raise RuntimeError('An E2/E3 lock exists. Inspect Status before restarting.')
    (directory/'STOP_E23').unlink(missing_ok=True)
    env=os.environ.copy()
    env.update(PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',
               OPENBLAS_NUM_THREADS='8')
    with (directory/'logs/e23_worker.log').open('a',encoding='utf-8') as stream:
        worker=subprocess.Popen([sys.executable,'-X','utf8',str(ROOT/'cp6_e23.py'),'run',
             '--directory',str(directory)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,
             creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    write_json(directory/'e23_launch.json',dict(launcher_pid=worker.pid,python=sys.executable,
               note='A launcher PID is not completion evidence; inspect the worker progress and log'))
    time.sleep(3)
    if worker.poll() is not None:
        raise RuntimeError('Worker exited during startup; inspect logs/e23_worker.log')
    print('E2/E3 worker launched. Offline: 3 independent cold fits per configuration; then E2 followed by E3.')
    return worker.pid


def status(directory=None):
    directory=Path(directory or prepare_run())
    record=read_json(directory/'e23_progress.json') if (directory/'e23_progress.json').exists() else {'status':'not_started'}
    record['completed_case_files']=len(list((directory/'e23_cases').glob('E[23]_*.json')))
    record['cold_repeat_files']=len(list((directory/'e23_cold').glob('*_repeat*.json')))
    return record
