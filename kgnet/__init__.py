"""Paper-facing name for the unchanged lattice Green numerical core."""
from pathlib import Path
import json
import math
import numpy as np
import torch
from lgnn import core, execution

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/frozen/constant"
core.GPU_BLOCK_RCOND = core.BOX_MFS_RCOND = 1e-12
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def domain(name):
    return core.DOMAINS[{"disk": "circle", "disc": "circle", "bracket": "engine_bracket"}.get(name, name)]


def load_model(name, q, K, model_directory=None):
    name = {"disk": "circle", "disc": "circle", "engine_bracket": "bracket"}.get(name, name)
    file = Path(model_directory or ROOT / "models") / f"{name}_q{q}_K{K}.pt"
    state = torch.load(file, map_location="cpu", weights_only=False)
    model = core.LGNNModel2D(domain(name), q, K, state["alpha"], use_a0=True, alpha_mode="cellwise")
    model.solver_backend = "box_mfs_svd_arnoldi"
    return model


def fit(name, q, K, n_sources=1024, n_boundary=2000, seed=2026):
    return core.train_lgnn_cellwise_gpu(domain(name), q, K, n_sources=n_sources,
        n_boundary=n_boundary, seed=seed, sources_per_cell=max(16, math.ceil(n_sources/q**2)),
        val_sources_per_cell=max(4, math.ceil(256/q**2)), rcond=1e-12)


def point_field(model, receivers, sources):
    sources = np.asarray(sources, dtype=np.float64).reshape(-1, 2)
    plan = execution.point_plan(vars(core), model, receivers)
    return execution.point_predict(plan, sources)


def fft_plan(model, M, cached=True, self_scheme='square'):
    if cached and core.DEVICE.type == "cuda" and self_scheme=='square':
        return execution.cached_fft_plan(vars(core), model, model.domain, M)
    return core.build_merged_image_fft_plan(model, model.domain, M,
        dtype=torch.float64, device=core.DEVICE, self_scheme=self_scheme,
        mapping_cache_bytes=96*2**20 if cached else 0)


def distributed_field(model, source, plan):
    out = core.apply_merged_image_fft_batch(model, model.domain, source, plan)
    return (out * plan["domain_mask"]).cpu()


def load_family(name, M):
    record = json.loads((DATA / f"loads_{name}.json").read_text(encoding="utf-8"))
    params = {k: np.asarray(v) for k,v in record["parameters"].items()}
    return core._evaluate_mms_family(domain(name), M, params, output_dtype=np.float64)


def test_sources(name, count=1000):
    import pandas as pd
    name = "bracket" if name == "engine_bracket" else name
    points = pd.read_csv(DATA / f"{name}_test.csv")[["xi_x", "xi_y"]].to_numpy()
    if count > len(points):
        raise ValueError(f"Only {len(points)} frozen sources exist for {name}")
    return points[:count].copy()

__version__ = "0.3.0"

