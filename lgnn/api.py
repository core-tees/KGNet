"""Small public interface to the unchanged frozen LGNN numerical core."""
from pathlib import Path
import json
import math
import numpy as np
import torch
from . import core
from . import execution


def domains():
    return core.DOMAINS


def domain(name):
    return domains()["engine_bracket" if name == "bracket" else name]


def fit(name, q=1, K=3, n_sources=1024, n_boundary=2000, seed=None):
    geometry = domain(name)
    per_cell = max(16, int(math.ceil(n_sources/(q*q))))
    return core.train_lgnn_cellwise_gpu(geometry, q, K, n_sources=n_sources, n_boundary=n_boundary,
                seed=core.SEED if seed is None else seed, sources_per_cell=per_cell,
                val_sources_per_cell=max(4, int(math.ceil(per_cell/4))), rcond=core.GPU_BLOCK_RCOND)


def load_model(name, q, K, model_directory=None):
    directory = Path(model_directory or Path(__file__).resolve().parents[1] / "models")
    file = directory / f"{name}_q{q}_K{K}.pt"
    data = torch.load(file, map_location="cpu", weights_only=False)
    model = core.LGNNModel2D(domain(name), q, K, data["alpha"], use_a0=True, alpha_mode="cellwise")
    model.solver_backend = data["metadata"]["solver_backend"]
    return model


def point_field(model, receivers, sources):
    return execution.point_predict(execution.point_plan(vars(core), model, receivers), np.asarray(sources, dtype=np.float64))


def fft_plan(model, M, cached=True):
    if cached and core.DEVICE.type == "cuda":
        return execution.cached_fft_plan(vars(core), model, model.domain, M)
    return core.build_merged_image_fft_plan(model, model.domain, M, dtype=torch.float64,
                device=core.DEVICE, self_scheme="square", mapping_cache_bytes=96*2**20 if cached else 0)


def distributed_field(model, sources, plan):
    prediction = core.apply_merged_image_fft_batch(model, model.domain, sources, plan)
    return (prediction*plan["domain_mask"]).cpu()


def load_family(name, M, count=50, seed=20260924, n_terms=None):
    geometry = domain(name)
    file = Path(__file__).resolve().parents[1] / "data" / f"loads_{name}.json"
    if n_terms is None and count == 50 and seed == 20260924 and file.exists():
        record = json.loads(file.read_text(encoding="utf-8"))
        parameters = {key:np.asarray(value) for key,value in record["parameters"].items()}
    else:
        parameters = core._sample_mms_parameters(geometry, count, core.SECTION45_GAUSSIAN_MAX if n_terms is None else n_terms, seed)
    return core._evaluate_mms_family(geometry, M, parameters, output_dtype=np.float64)


def test_sources(name, count=1000, seed=20260926):
    return core.g47_random_sources(domain(name), count, seed)
