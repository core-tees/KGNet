"""Load readable frozen definitions, with all experiment autoruns removed."""
from __future__ import annotations
import contextlib
import ast
import importlib
import io
import json
import math
from pathlib import Path
import sys
import types

from . import ROOT

_NS = None


def load(output=None):
    global _NS
    import numpy as np
    import pandas as pd
    import torch
    if _NS is None:
        record = ROOT / "experiments/recorded"
        sys.path.insert(0, str(record))
        module = types.ModuleType("kgnet_paper_frozen")
        sys.modules[module.__name__] = module
        ns = module.__dict__
        ns.update(RUN_SECTION45=False, np=np, pd=pd, torch=torch,
                  __file__=str(ROOT / "experiments/frozen/definitions_00.py"))
        with contextlib.redirect_stdout(io.StringIO()):
            for file in sorted((ROOT / "experiments/frozen").glob("definitions_*.py")):
                exec(compile(file.read_text(encoding="utf-8"), str(file), "exec"), ns)
        ns.update(S_STAR="box_mfs_svd_arnoldi", BOX_MFS_RCOND=1e-12,
            GPU_BLOCK_RCOND=1e-12, BOUNDARY_POINTS=2000, SECTION45_DEFAULT_GRID=64,
            GEOFNO_DEFAULT_GRID=64, SECTION45_GEOFNO_M=64, GEOFNO_N_TRAIN=1000,
            GEOFNO_N_VAL=200, GEOFNO_EARLY_STOP_TARGET=-1.)
        torch.set_num_threads(8)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        _NS = ns
    ns = _NS
    out = Path(output or ROOT / "outputs/runtime").resolve()
    out.mkdir(parents=True, exist_ok=True)
    ns.update(OUT_DIR=out, DATA_DIR=out / "data", FIG_DIR=out / "figures",
              G47_OUT=out, G47_RUN_ID=out.name, CP2_DIRECTORY=str(out))
    for name in ("DATA_DIR", "FIG_DIR"):
        ns[name].mkdir(exist_ok=True)
    return ns


def fixed(name, output):
    ns = load(output)
    for file in ("plotting", "fixed_point", name):
        path = ROOT / "experiments/fixed" / f"{file}.py"
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)
    return ns


def recorded(output):
    """Adapt only historical path/context access; numerical functions stay copied."""
    ns = load(output)
    cp2 = importlib.import_module("paper1_checkpoint2")
    cp2.load_scope = lambda directory: load(directory)
    cp2.fp32_namespace = fp32_namespace
    import paper1_cp3_sw_point as sw
    import paper1_cp4_sw_interpolation as sw_trace
    sw.interpolation_plan=sw_trace.interpolation_plan
    return ns


def fp32_namespace(ns, directory):
    import numpy as np
    import geofno_official as official
    result = dict(ns)
    result.update(OfficialGeoFNO2d=official.FNO2d, OfficialGeoIPHI=official.IPHI,
                  geofno_count_params=official.count_params)
    source = (ROOT/'experiments/frozen/definitions_05.py').read_text(encoding='utf-8')
    nodes = [n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and 'geofno' in n.name]
    for node in nodes:
        for child in ast.walk(node):
            if isinstance(child,ast.Assign) and any(isinstance(t,ast.Attribute) and t.attr=='allow_tf32' for t in child.targets):
                child.value=ast.Constant(False)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])), 'paper_geofno_fp32','exec'),result)
    result.update(GEOFNO_NUMPY_DTYPE=np.float32,GEOFNO_EPOCHS=500,
        GEOFNO_ENABLE_CHECKPOINT=False,GEOFNO_RESUME_CHECKPOINT=False,
        GEOFNO_CHECKPOINT_DIR=Path(directory)/'checkpoints',GEOFNO_EARLY_STOP_TARGET=-1.,
        GEOFNO_EARLY_STOP_MIN_EPOCHS=50,GEOFNO_EARLY_STOP_PATIENCE_CHECKS=12,
        GEOFNO_FULL_VALIDATION_SAMPLES=200)
    return result


def parity(output):
    ns = dict(load(output))
    with contextlib.redirect_stdout(io.StringIO()):
        for file in sorted((ROOT/'experiments/parity_oracle').glob('definitions_*.py')):
            exec(compile(file.read_text(encoding='utf-8'),str(file),'exec'),ns)
    return ns


def prepare(output):
    import shutil
    import platform
    import torch
    import numpy as np
    out = Path(output).resolve()
    for name in ("inputs/cp1", "inputs/loads", "inputs/models", "inputs/sources", "models", "sources", "references", "fields",
                 "logs", "chunks", "cold", "timings", "config", "status", "scores", "source_fits", "spectra"):
        (out/name).mkdir(parents=True, exist_ok=True)
    for name in ('sources','references','models','geofno_resume','logs','timings','chunks'):
        (out/'point_addendum'/name).mkdir(parents=True,exist_ok=True)
    for file in (ROOT / "data/frozen/constant").glob("loads_*.json"):
        shutil.copy2(file, out/"inputs/cp1"/file.name)
        shutil.copy2(file, out/"inputs"/file.name)
        shutil.copy2(file, out/'inputs/loads'/file.name)
    for file in (ROOT / "models").glob("*.pt"):
        for folder in ("models", "inputs/models"):
            shutil.copy2(file, out/folder/file.name)
    for file in (ROOT / "data/frozen/constant").glob("*_test.csv"):
        for folder in ("sources", "inputs/sources",'point_addendum/sources'):
            shutil.copy2(file, out/folder/file.name)
    shutil.copy2(ROOT/"experiments/frozen/runtime_cells.json",out/"runtime_cells.json")
    cfg = dict(protocol="paper1-v3-portable", E3_seed=20261007, no_test_selection=True,
        source_seed=20260926, load_seed=20260924, mask_radius=3*500/128,
        tau_svd=1e-12, boundary_points=2000,
        E1=str(ROOT/'data/published/revision/E1'))
    if not (out/"config.json").exists():
        (out/"config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    environment=dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,numpy=np.__version__,
        device='cuda' if torch.cuda.is_available() else 'cpu',gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        TF32=False,cpu_threads=8)
    (out/'environment.json').write_text(json.dumps(environment,indent=2),encoding='utf-8')
    hashes = {str(p.relative_to(out)):__import__("hashlib").sha256(p.read_bytes()).hexdigest()
              for p in (out/"inputs").rglob("*") if p.is_file()}
    hashes["runtime_cells.json"] = __import__("hashlib").sha256((out/"runtime_cells.json").read_bytes()).hexdigest()
    (out/"frozen_inputs.json").write_text(json.dumps(hashes,indent=2),encoding="utf-8")
    return out


def revision(output):
    out = prepare(output)
    sys.path.insert(0,str(ROOT/"experiments/revision"))
    sys.path.insert(0,str(ROOT/'experiments/flower'))
    sys.path.insert(0,str(ROOT/'experiments/flower/cp6/materials'))
    recorded(out)
    import e0_compression as E0
    import e1_plateau as E1
    E0.scope = lambda directory: load(directory)
    # Work copies use a common portable input layout rather than workstation pointers.
    E0.WORKSPACE = E1.WORKSPACE = ROOT
    return out, E0, E1


def flower():
    folder = ROOT/"experiments/flower"
    sys.path.insert(0,str(folder))
    sys.path.insert(0,str(folder/"cp6/materials"))
    import cp6_definitions as D
    import cp6_flower_runtime as F
    selection = json.loads((ROOT/"data/frozen/flower/g0_selected.json").read_text(encoding="utf-8"))
    D.BOX = tuple(selection["box_bounds"])
    return D,F,selection

