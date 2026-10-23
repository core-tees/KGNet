"""Fresh, per-domain point-corrector Geo-FNO for checkpoint-3 E5."""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

import paper1_checkpoint2 as cp
import paper1_checkpoint3 as c3
import paper1_cp3_sw_point as sw
import paper1_cp3_point_addendum as a


def encode_source(target, sources, h=500 / 64):
    """Unit integrated discrete Gaussian mass on the active physical centres."""
    values = np.empty((len(sources), len(target)), dtype=np.float32)
    for start in range(0, len(sources), 32):
        subset = np.asarray(sources[start:start + 32])
        difference = (target[None] - subset[:, None]) / h
        bump = np.exp(-.5 * np.sum(difference ** 2, axis=-1))
        mass = bump.sum(axis=1) * h ** 2
        if np.any(mass <= 0):
            raise FloatingPointError("Source Gaussian has zero discrete mass")
        values[start:start + len(subset)] = (bump / mass[:, None]).astype(np.float32)
    return torch.from_numpy(values)


def dataset(directory, ns, name):
    root = a.addon(directory)
    path = root / "references" / f"geofno_point_labels_{name}_M64.pt"
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)
    start = time.perf_counter()
    target = a.target_points(ns, name, 64)
    train = a.sources(directory, ns, name, label="geofno_train", count=1000, seed=20261005)
    val = a.sources(directory, ns, name, label="geofno_val", count=200, seed=20261006)
    test = a.sources(directory, ns, name)
    combined = np.concatenate((train, val, test))
    if len(np.unique(combined, axis=0)) != len(combined):
        raise AssertionError("Training, validation and WP1 test positions overlap")
    system = sw.build_system(a.geometry(ns, name), 64)
    C = sw.corrector_nodes(system, np.concatenate((train, val)), chunk=4)
    _, mask, _ = sw.grid(a.geometry(ns, name), 64)
    data = dict(domain_name=name, M=64, mask=mask, n_train=1000, n_val=200, n_test=1000,
                n_points=len(target), n_training_points=len(target),
                training_point_index=torch.arange(len(target), dtype=torch.long),
                physical_training_grid_M=64, latent_grid_M=64,
                coords=torch.as_tensor(ns["DOMAINS"][name].normalize(target), dtype=torch.float32),
                f_train=encode_source(target, train), f_val=encode_source(target, val),
                f_test=encode_source(target, test),
                u_train=torch.from_numpy(C[:1000].astype(np.float32)),
                u_val=torch.from_numpy(C[1000:].astype(np.float32)),
                train_sources=train, validation_sources=val, test_sources=test,
                target=target, labels="Shortley-Weller corrector, M64, reused sparse LU",
                input_encoding="exp(-|x-xi|^2/(2h^2)) / (h^2 sum_active exp(...)); sigma=h=500/64")
    data.update(f_mean=float(data["f_train"].mean()), f_std=float(data["f_train"].std()),
                u_mean=float(data["u_train"].mean()), u_std=float(data["u_train"].std()))
    if min(data["f_std"], data["u_std"]) <= 0:
        raise FloatingPointError("Training-only normalization has zero standard deviation")
    data["generation_time_s"] = time.perf_counter() - start
    data["normalization_scope"] = "training set only; shared scalar mean/std"
    data["dataset_sha256"] = hashlib.sha256(combined.tobytes() + C.tobytes()).hexdigest()
    torch.save(data, path)
    del system, C
    gc.collect()
    return data


def namespace(directory, ns, data):
    fresh = cp.fp32_namespace(ns, directory)
    # This directory has only this new task's checkpoints, never distributed ones.
    fresh.update(GEOFNO_CHECKPOINT_DIR=a.addon(directory) / "geofno_resume",
                 GEOFNO_ENABLE_CHECKPOINT=True, GEOFNO_RESUME_CHECKPOINT=True,
                 GEOFNO_CHECKPOINT_EVERY=5, GEOFNO_PRINT_EVERY=5)
    for key, value in list(fresh.items()):
        if key.startswith("_GEOFNO_") and isinstance(value, dict):
            fresh[key] = {}
    original_signature = fresh["_geofno_checkpoint_signature"]
    def signature(*args):
        result = original_signature(*args)
        result.update(task="point-corrector-E5", precision="float32", tf32=False,
                      dataset_sha256=data["dataset_sha256"])
        return result
    fresh["_geofno_checkpoint_signature"] = signature
    original_save = fresh["_save_geofno_checkpoint"]
    original_load = fresh["_load_geofno_checkpoint"]
    def save(path, state):
        state.update(torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                     numpy_rng=np.random.get_state())
        original_save(path, state)
        pd.DataFrame(state["history"]).to_csv(Path(directory) / f"wp1b_geofno_pointsource_{data['domain_name']}_history.csv", index=False)
        a.write(a.addon(directory) / "geofno_progress.json", dict(status="running", domain=data["domain_name"],
                epoch=state["epoch"], best_epoch=state["best_epoch"], best_val=state["best_val"],
                active_training_s=state["optimization_elapsed_s"], checkpoint=str(path), updated=a.now()))
    def load(path, signature_value):
        state = original_load(path, signature_value)
        if state is not None:
            torch.set_rng_state(state["torch_rng"].cpu())
            torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda_rng"]])
            np.random.set_state(state["numpy_rng"])
        return state
    fresh["_save_geofno_checkpoint"], fresh["_load_geofno_checkpoint"] = save, load
    fresh["GEOFNO_FULL_VALIDATION_SAMPLES"] = 200
    return fresh


def load_entry(namespace_value, state, device):
    model = namespace_value["OfficialGeoFNO2d"](12, 12, 32, in_channels=3, out_channels=1, s1=64, s2=64).to(device).float().eval()
    iphi = namespace_value["OfficialGeoIPHI"](width=32).to(device).float().eval()
    model.load_state_dict(state["model"])
    iphi.load_state_dict(state["iphi"])
    entry = dict(state["metadata"], model=model, iphi=iphi, _g47_namespace=namespace_value)
    return entry


def infer_corrector(entry, data, source_tensor):
    ns = entry["_g47_namespace"]
    output = []
    with torch.inference_mode():
        for i in range(0, len(source_tensor), int(entry["micro_batch_size"])):
            pred = ns["_geofno_forward_full"](entry["model"], entry["iphi"],
                    source_tensor[i:i + int(entry["micro_batch_size"])].to(ns["DEVICE"]), data)
            output.append(pred.cpu())
    return torch.cat(output)


def same_grid_cases(directory, ns, name, xi, target, reference, free):
    q, K = cp.PAIRS[name][-1]
    tag = f"E5_same_{name}_Lq{q}_K{K}_M64"
    if not a.case_done(directory, tag):
        model = a.load_lgnn(directory, ns, name, q, K)
        def apply():
            return cp.lgnn_points(ns, model, target, xi)
        pred = apply().numpy()
        rows = a.metric_records(ns, name, xi, target, reference, free, pred, method="L", q=q, K=K, M=64)
        timing = a.batch_timing(directory, tag, apply, len(xi), device="cuda")
        timing.update(method="L", domain=name, q=q, K=K, M=64,
                      offline_origin="unchanged accepted reusable coefficients; no additional fit")
        a.save_case(directory, tag, rows, timing)
        del model, pred
        cp.release()
    tag = f"E5_same_{name}_M_Ns512_eta4_M64"
    if not a.case_done(directory, tag):
        cold = a.cold_gpu(directory, dict(method="M", domain=name, N_s=512, eta=4, M=64))
        plan = a.mfs_plan(ns, name, 512, 4, M=64)
        def apply():
            return cp.mfs_predict(plan, xi, name)
        pred = apply().numpy()
        rows = a.metric_records(ns, name, xi, target, reference, free, pred, method="M", N_s=512, eta=4, M=64)
        timing = a.batch_timing(directory, tag, apply, len(xi), device="cuda")
        timing.update(method="M", domain=name, N_s=512, eta=4, M=64, **cold)
        a.save_case(directory, tag, rows, timing)
        del plan, pred
        cp.release()
    tag = f"E5_same_{name}_B2c_M64"
    if not a.case_done(directory, tag):
        cold = a.cold_sw(directory, ns, name, 64)
        system = sw.build_system(a.geometry(ns, name), 64)
        def apply():
            return sw.predict(system, xi, target)
        pred = apply()
        rows = a.metric_records(ns, name, xi, target, reference, free, pred, method="B2c", M=64)
        timing = a.batch_timing(directory, tag, apply, len(xi))
        timing.update(method="B2c", domain=name, M=64, **cold)
        a.save_case(directory, tag, rows, timing)
        del system, pred


def run_e5(directory):
    ns = cp.load_scope(directory)
    root = a.addon(directory)
    rows = []
    for name in ("circle", "square", "triangle"):
        summary = root / "chunks" / f"E5_geofno_summary_{name}.json"
        if summary.exists():
            rows.append(c3.read(summary))
            continue
        data = dataset(directory, ns, name)
        xi, target = data["test_sources"], data["target"]
        reference, free = a.exact_reference(directory, ns, name, xi, M=64)
        same_grid_cases(directory, ns, name, xi, target, reference, free)
        torch.set_default_dtype(torch.float32)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        fresh = namespace(directory, ns, data)
        model_file = root / "models" / f"geofno_pointsource_{name}_M64.pt"
        print(f"[E5] {name}: new point-corrector Geo-FNO, physical=latent=inference=64, train=1000, val=200", flush=True)
        try:
            if model_file.exists():
                entry = load_entry(fresh, torch.load(model_file, map_location="cpu", weights_only=False), ns["DEVICE"])
            else:
                entry = fresh["train_official_geofno"](data, seed=20261005)
                entry["_g47_namespace"] = fresh
                metadata = {k: v for k, v in entry.items() if isinstance(v, (str, bool, int, float))}
                torch.save(dict(model={k: v.detach().cpu() for k, v in entry["model"].state_dict().items()},
                                iphi={k: v.detach().cpu() for k, v in entry["iphi"].state_dict().items()}, metadata=metadata), model_file)
                entry["history"].to_csv(Path(directory) / f"wp1b_geofno_pointsource_{name}_history.csv", index=False)
            for network in (entry["model"], entry["iphi"]):
                if any(p.dtype != (torch.complex64 if p.is_complex() else torch.float32) for p in network.parameters()):
                    raise AssertionError("Point-source Geo-FNO parameter precision changed")
            def apply():
                encoded = encode_source(target, xi)
                corrector = infer_corrector(entry, data, encoded).double().numpy()
                return corrector + sw.free_field(target, xi)
            pred = apply()
            records = a.metric_records(ns, name, xi, target, reference, free, pred, method="GFNO", M=64)
            tag = f"E5_point_GFNO_{name}_M64"
            timing = a.batch_timing(directory, tag, apply, len(xi), device="cuda")
            timing.update(method="GFNO", domain=name, M=64,
                          A_s=entry["offline_time_s"] + data["generation_time_s"],
                          offline_repeats=1, offline_origin="one fresh training run; includes label and encoding generation",
                          persistent_mib=sum(p.numel() * p.element_size() for net in (entry["model"], entry["iphi"]) for p in net.parameters()) / 2 ** 20,
                          online_scope="source encoding + H2D + corrector network + D2H + analytic singularity add-back")
            a.save_case(directory, tag, records, timing)
            error = np.linalg.norm(pred - reference, axis=1) / np.linalg.norm(reference - free, axis=1)
            row = dict(domain=name, M=64, train_samples=1000, validation_samples=200, test_samples=1000,
                       training_repeats=1, training_time_s=entry["optimization_time_s"],
                       model_setup_s=entry["model_and_data_setup_time_s"], data_generation_s=data["generation_time_s"],
                       epochs=entry["epochs_completed"], micro_batch=entry["micro_batch_size"],
                       stop_reason=entry["early_stop_reason"], error_mean=float(error.mean()), error_max=float(error.max()),
                       err_corrector_median=float(np.median(error)), err_corrector_p95=float(np.percentile(error, 95)),
                       E_fp32_mean=float(error.mean()), E_fp32_max=float(error.max()),
                       tf32=False, precision="float32", amp=False, mode="point-corrector-early-stop",
                       fresh_start_epoch=1, physical_training_grid_M=64, latent_grid_M=64,
                       labels=data["labels"], input_encoding=data["input_encoding"],
                       normalization=data["normalization_scope"], training_peak_gib=entry["peak_cuda_memory_gib"])
            row.update(timing)
            # Timing already includes domain/M and the explicit pipeline convention.
            a.write(summary, row)
            rows.append(row)
            pd.DataFrame(rows).to_csv(Path(directory) / "wp1b_geofno_pointsource.csv", index=False)
            a.write(root / f"geofno_pointsource_{name}_config.json", dict(
                **a.c3.read(root / "config.json")["GeoFNO"], modes=12, width=32, batch_size=20,
                learning_rate=.001, weight_decay=.0001, scheduler_step=100, scheduler_gamma=.5,
                abs_delta=.0001, rel_delta=.002, print_every=5, checkpoint_every=5,
                training_output_points_per_step=1024, validation_output_chunk=2048,
                full_confirmation_samples=200, official_commit="d499bde15104",
                dataset_sha256=data["dataset_sha256"], input_encoding=data["input_encoding"],
                source_seed_policy="same specified seed independently applied within each physical domain"))
            if name in ("square", "triangle"):
                corners, info = a.corner_sources(directory, ns, name)
                ref, pfree = a.exact_reference(directory, ns, name, corners, M=64, label="corners")
                C = infer_corrector(entry, data, encode_source(target, corners)).double().numpy()
                records = a.metric_records(ns, name, corners, target, ref, pfree, C + pfree, method="GFNO", M=64)
                a.save_case(directory, f"corner_{name}_GFNO_M64", a.attach_corner_metadata(records, info))
            del entry, fresh, data, pred, reference, free
        finally:
            torch.set_default_dtype(torch.float64)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            cp.release()
    pd.DataFrame(rows).to_csv(Path(directory) / "wp1b_geofno_pointsource.csv", index=False)
    checkpoints = [dict(file=str(path.relative_to(directory)), bytes=path.stat().st_size,
                        reason="Model or training checkpoint excluded from small delivery; reproducible source and protocols included")
                   for path in root.rglob("*.pt")]
    pd.DataFrame(checkpoints).to_csv(Path(directory) / "excluded_checkpoints.csv", index=False)
    a.write(root / "status_E5.json", dict(status="complete", completed=a.now(),
            reason="Three fresh float32 point-corrector Geo-FNO models; fixed M64, independent train/val, original 1000 test positions and same-grid companions"))
    a.refresh_tables(directory)
    a.plot_figures(directory)
