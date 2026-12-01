"""E3.2: original Sun network, physically rescaled, without retraining.

The dense corrector is evaluated online in tiles, never cached as an N-by-N
operator. Diagonal values use a declared four-sided local corrector average;
no exact reference value is substituted into the prediction.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import torch

import comparison_experiments as cp5
from sun_training import TRAIN_DIR

RADIUS = 250.
CENTER = (250., 250.)
PAIR_CHUNK = 65536
TARGET_CHUNK = 256
SOURCE_CHUNK = 256


def load_model(path, device):
    file = TRAIN_DIR / "Models/FcNet/FcNet.py"
    definition = importlib.util.spec_from_file_location("sun_original_fcnet_evaluation", file)
    module = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(module)
    model = module.FcNet(5, 40, 1, 3).to(device=device, dtype=torch.float64)
    saved = torch.load(path / "e3_sun/model_best_train.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(saved["state_dict"])
    return model.eval(), dict(checkpoint="e3_sun/model_best_train.pth", epoch=saved["epoch"],
                              checkpoint_selection="Original author's minimum training loss; not the test-selected gate checkpoint",
                              original_fcnet_sha256=cp5.c4.digest(file))


@torch.inference_mode()
def paired_corrector(model, x, y, return_green=False):
    """Physical (x,y) pairs -> G_unit + log(|x-y|)/(2*pi)."""
    if x.shape != y.shape or x.shape[-1] != 2:
        raise ValueError("Expected equal (pairs,2) physical coordinate arrays")
    radius = torch.linalg.vector_norm(x-y, dim=-1)
    if bool((radius <= 0).any()):
        raise ValueError("The original network's log-distance input is undefined at coincident points")
    center = x.new_tensor(CENTER)
    inputs = torch.cat(((x-center)/RADIUS, (y-center)/RADIUS,
                        torch.log(radius/RADIUS).unsqueeze(-1)), dim=-1)
    green=model(inputs).reshape(-1)
    return green if return_green else green+torch.log(radius)/(2*math.pi)


@torch.inference_mode()
def diagonal_corrector(model, points, h, offset_fraction=.25):
    distance = RADIUS-torch.linalg.vector_norm(points-points.new_tensor(CENTER), dim=1)
    if bool((distance <= 0).any()):
        raise ValueError("Sun evaluation receivers must lie strictly inside the circle")
    delta = torch.minimum(torch.full_like(distance, offset_fraction*h), distance/2)
    directions = points.new_tensor(((1., 0.), (-1., 0.), (0., 1.), (0., -1.)))
    x = points[:, None]+delta[:, None, None]*directions[None]
    y = points[:, None].expand_as(x)
    return paired_corrector(model, x.reshape(-1, 2), y.reshape(-1, 2)).reshape(-1, 4).mean(1)


@torch.inference_mode()
def corrector_tile(model, target, sources, diagonal=None, target_offset=0, source_offset=0, return_green=False):
    x = target[:, None].expand(-1, len(sources), -1).reshape(-1, 2)
    y = sources[None].expand(len(target), -1, -1).reshape(-1, 2)
    coincident = torch.all(x == y, dim=1)
    if bool(coincident.any()):
        if diagonal is None:
            raise ValueError("Coincident receiver/source requires the declared diagonal rule")
        # Do not feed log(0) to the author's architecture, even in discarded entries.
        y = y.clone()
        y[coincident, 0] += 1e-3
    values = paired_corrector(model, x, y, return_green).reshape(len(target), len(sources))
    if diagonal is not None:
        lo = max(target_offset, source_offset)
        hi = min(target_offset+len(target), source_offset+len(sources))
        if lo < hi:
            index = torch.arange(lo, hi, device=target.device)
            values[index-target_offset, index-source_offset] = diagonal[index]
    return values


@torch.inference_mode()
def point_fields(model, targets, sources, device, return_green=False):
    target = torch.as_tensor(targets, dtype=torch.float64, device=device)
    source = torch.as_tensor(sources, dtype=torch.float64, device=device)
    result = torch.empty((len(source), len(target)), dtype=torch.float64, device="cpu")
    for s0 in range(0, len(source), SOURCE_CHUNK):
        s1 = min(s0+SOURCE_CHUNK, len(source))
        for x0 in range(0, len(target), TARGET_CHUNK):
            x1 = min(x0+TARGET_CHUNK, len(target))
            result[s0:s1, x0:x1] = corrector_tile(model, target[x0:x1], source[s0:s1], return_green=return_green).T.cpu()
    return result


@torch.inference_mode()
def corrector_apply(model, points, weighted_loads, h, offset_fraction=.25):
    """C @ (h^2 f), with all network evaluations inside the online callable."""
    diagonal = diagonal_corrector(model, points, h, offset_fraction)
    result = points.new_zeros((len(points), weighted_loads.shape[1]))
    for x0 in range(0, len(points), TARGET_CHUNK):
        x1 = min(x0+TARGET_CHUNK, len(points))
        for s0 in range(0, len(points), SOURCE_CHUNK):
            s1 = min(s0+SOURCE_CHUNK, len(points))
            tile = corrector_tile(model, points[x0:x1], points[s0:s1], diagonal, x0, s0)
            result[x0:x1] += tile @ weighted_loads[s0:s1]
    return result


def distributed_callable(ns, model, M, mask, points, kernel, offset_fraction=.25):
    device = ns["DEVICE"]
    active = torch.as_tensor(mask.ravel(), dtype=torch.bool, device=device)
    def apply(source_cpu):
        with torch.inference_mode():
            f = torch.as_tensor(source_cpu, dtype=torch.float64, device=device)*active.reshape(M,M)
            particular = ns["freespace_conv"](f, M, kernel, extended=False)
            weights = f.reshape(len(f), -1)[:, active].T.contiguous()*(500./M)**2
            correction = corrector_apply(model, points, weights, 500./M, offset_fraction)
            output = particular.reshape(len(f), -1)
            output[:, active] += correction.T
            output[:, ~active] = 0
            return output.reshape(len(f), M, M).cpu()
    return apply


def pause_if_requested(path):
    if (path / "STOP_AFTER_CHECKPOINT").exists():
        raise cp5.CheckpointPause("E3.2 paused between completed receiver-grid cases")


def evaluate(path, spec=None):
    path = Path(path)
    gate = cp5.read(path / "e3_sun/gate_complete.json")
    if gate["status"] != "passed":
        cp5.set_status(path, "E3.2", "not_run", "Original retraining gate failed; no replacement baseline")
        return dict(status="ok", gate_failed=True)
    cp5.c4.require_idle()
    cp5.set_status(path, "E3.2", "partial", "Physical-circle point and direct-sum load evaluation; original minimum-training-loss checkpoint")
    ns = cp5.scope(path)
    torch.set_default_dtype(torch.float64)
    model, model_metadata = load_model(path, ns["DEVICE"])
    config = dict(**model_metadata, precision="float64", no_retraining=True, circle_radius=RADIUS, center=CENTER,
                  corrector="C(z,w)=G_unit((z-c)/R,(w-c)/R)+log(|z-w|)/(2*pi)",
                  pair_chunk=PAIR_CHUNK, target_chunk=TARGET_CHUNK, source_chunk=SOURCE_CHUNK,
                  diagonal_rule="Mean of C(x+/-delta*e_i,x), delta=min(h/4,dist(x,boundary)/2); network values only",
                  diagonal_note="Finite quadrature regularization of the original log-distance network; sensitivity checked at delta/2, not an analytic replacement",
                  dense_operator_cache=False, free_space_rule="Accepted LGNN midpoint FFT with its square-cell analytic self weight",
                  A_s=gate["wall_s"], A_repeats=1,
                  offline_exception="E3.2 explicitly requests the single full 30000-epoch gate training wall time; no fabricated three-training median",
                  parameter_count=sum(p.numel() for p in model.parameters()), protocol=cp5.PROTOCOL)
    cp5.write(path / "e3_sun/evaluation_config.json", config)
    sources = pd.read_csv(path / "sources/circle_test.csv")[["xi_x", "xi_y"]].to_numpy(dtype=np.float64)
    frames, distributed, timings = [], [], []
    for M in (64, 128):
        pause_if_requested(path)
        target = cp5.point.target_points(ns, "circle", M)
        tag = f"sun_point_M{M}"
        completion = path / "chunks" / f"{tag}.json"
        if completion.exists():
            timings.append(cp5.read(completion))
            frame = pd.read_csv(path / "chunks" / f"{tag}.csv")
        else:
            print(f"[E3.2] point sources: circle M={M}, {len(sources)} sources, {len(target)} receivers", flush=True)
            corrector = point_fields(model, target, sources, ns["DEVICE"]).numpy()
            reference = np.stack([ns["g47_reference_green"](ns["DOMAINS"]["circle"], target, source) for source in sources])
            free = cp5.sw.free_field(target, sources)
            frame = pd.DataFrame(cp5.point.metric_records(ns, "circle", sources, target, reference, free, corrector+free,
                                                         method="Sun-original", M=M, evaluation_grid_M=M, protocol=cp5.PROTOCOL))
            file = path / "fields" / f"sun_circle_M{M}_point_corrector.npz"
            np.savez_compressed(file, corrector=corrector, sources=sources, receivers=target, config_json=json.dumps(config))
            frame["prediction_file"] = str(file.relative_to(path))
            frame.to_csv(path / "chunks" / f"{tag}.csv", index=False)
            timing = cp5.c4.timing(path, tag, lambda: point_fields(model, target, sources, ns["DEVICE"], return_green=True), 1000, True)
            storage = ns["g47_storage_bytes"](dict(model=model.state_dict()))
            timing.update(method="Sun-original", query_type="point", domain="circle", M=M, precision="float64", A_s=gate["wall_s"], A_repeats=1,
                          offline_exception=config["offline_exception"], n_parameters=config["parameter_count"], storage_MiB=sum(storage.values())/2**20,
                          receiver_count=len(target), protocol=cp5.PROTOCOL, **model_metadata)
            cp5.write(completion, timing)
            timings.append(timing)
        frames.append(frame)
        pd.concat(frames, ignore_index=True).to_csv(path / "e3_sun_pointload.csv", index=False)
        cp5.point.bands_for(pd.concat(frames, ignore_index=True)).to_csv(path / "e3_sun_bands.csv", index=False)
        pd.DataFrame(timings).to_csv(path / "e3_sun_timings.csv", index=False)
        pause_if_requested(path)
        tag = f"sun_distributed_M{M}"
        completion = path / "chunks" / f"{tag}.json"
        if completion.exists():
            distributed.append(cp5.read(completion))
        else:
            data = cp5.c4.load_fields(path, ns, "circle", M)
            mask = data["mask"].astype(bool)
            if len(target) != int(mask.sum()):
                raise AssertionError("Point receivers and WP2 integration centres differ")
            axis=(np.arange(M)+.5)*(500./M)
            X,Y=np.meshgrid(axis,axis,indexing="xy")
            if not np.array_equal(target,np.column_stack((X.ravel(),Y.ravel()))[mask.ravel()]):
                raise AssertionError("WP2 and Sun physical receiver coordinates/order differ")
            points = torch.as_tensor(target, dtype=torch.float64, device=ns["DEVICE"])
            kernel = ns["g47_lag_kernel_fft"](M, ns["DEVICE"], extended=False)
            apply = distributed_callable(ns, model, M, mask, points, kernel)
            loads = torch.from_numpy(data["f"])
            print(f"[E3.2] direct online corrector sum: M={M}, {len(target)}x{len(target)} pairs, 50 loads; no dense cache", flush=True)
            predicted = apply(loads).numpy()
            error = cp5.c3.scalar_errors(predicted, data["u"], mask)
            sensitivity = distributed_callable(ns, model, M, mask, points, kernel, .125)(loads).numpy()
            change = cp5.c3.scalar_errors(sensitivity, predicted, mask)
            np.savez_compressed(path / "fields" / f"sun_circle_M{M}_distributed.npz", prediction=predicted, prediction_half_offset=sensitivity,
                                reference=data["u"], loads=data["f"], mask=mask, config_json=json.dumps(config))
            pd.DataFrame(dict(query_index=np.arange(50), rel_l2_error=error, diagonal_half_offset_change=change,
                              protocol=cp5.PROTOCOL)).to_csv(path / "chunks" / f"{tag}_errors.csv", index=False)
            measurement = cp5.c4.timing(path, tag, lambda: apply(loads), 50, True)
            storage = ns["g47_storage_bytes"](dict(model=model.state_dict(), points=points, kernel=kernel))
            row = dict(method="Sun-original", domain="circle", M=M, status="ok", query_type="distributed", precision="float64",
                       E_mean=float(error.mean()), E_median=float(np.median(error)), E_max=float(error.max()),
                       diagonal_sensitivity_mean=float(change.mean()), diagonal_sensitivity_max=float(change.max()),
                       A_s=gate["wall_s"], A_repeats=1, offline_exception=config["offline_exception"],
                       storage_MiB=sum(storage.values())/2**20, n_parameters=config["parameter_count"],
                       receiver_count=len(target), direct_pairs=len(target)**2, dense_corrector_cached=False,
                       protocol=cp5.PROTOCOL, **measurement, **model_metadata)
            cp5.write(completion, row)
            distributed.append(row)
        pd.DataFrame(distributed).to_csv(path / "e3_sun_distributed.csv", index=False)
        pd.DataFrame(timings+distributed).to_csv(path / "e3_sun_timings.csv", index=False)
    cp5.set_status(path, "E3.2", "delivered", "1000 physical point sources and 50 frozen loads at M64/M128; online tiled network sum, declared diagonal sensitivity, predictions and 20-batch timings retained")
    return dict(status="ok", grids=[64, 128], point_rows=sum(len(f) for f in frames), distributed_rows=len(distributed))
