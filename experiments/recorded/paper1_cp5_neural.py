"""Checkpoint-5 E1/E2 validation-selected neural operator experiments.

Geo-FNO uses the already pinned official architecture and checkpoint-4 forward
implementation. Plain FNO uses its established uniform Fourier layer and four
spectral/pointwise blocks. All label and model seeds are distinct from tests.
"""
from __future__ import annotations

import gc
import hashlib
import json
import random
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

import paper1_checkpoint5 as cp5
import paper1_checkpoint2 as cp2
from paper1_cp5_sun import atomic_save, rng, restore_rng

TRAIN_SEED = 20261008
FIT_SEEDS = (20261009, 20261010, 20261011)


def dataset(path, ns, name, M, repeat=0):
    suffix = "" if repeat == 0 else f"_cold{repeat}"
    file = path / "references" / f"neural_{name}_M{M}{suffix}_labels.pt"
    if file.exists():
        return torch.load(file, map_location="cpu", weights_only=False)
    start = time.perf_counter()
    random.seed(TRAIN_SEED)
    np.random.seed(TRAIN_SEED)
    torch.manual_seed(TRAIN_SEED)
    fresh = cp2.fp32_namespace(ns, path)
    domain = ns["DOMAINS"][name]
    data = fresh["generate_geofno_dataset"](domain, M, 1000, 200, 0, seed=TRAIN_SEED)
    f = torch.cat((data["f_train"], data["f_val"])).cpu().double().numpy()
    system = ns["build_cellface_fdm_amg"](domain, M)
    active = np.asarray(data["mask"], dtype=bool).ravel()
    labels = []
    for index, source in enumerate(f):
        grid = np.zeros(M*M, dtype=np.float64)
        grid[active] = source
        u = ns["solve_cellface_amg"](system, grid.reshape(M, M))[0]
        labels.append(u.ravel()[active])
        if (index+1) % 100 == 0:
            print(f"[CP5 labels] {name} M{M}: {index+1}/1200", flush=True)
    labels = torch.from_numpy(np.stack(labels).astype(np.float32))
    data["u_train"], data["u_val"] = labels[:1000].contiguous(), labels[1000:].contiguous()
    for key in ("f_train", "f_val", "coords"):
        data[key] = data[key].float()
    data.update(u_mean=float(labels[:1000].mean()), u_std=float(labels[:1000].std()),
                training_label_seed=TRAIN_SEED, label_generation_repeat=repeat,
                generation_time_s=time.perf_counter()-start,
                label_solver="Unchanged checkpoint-1 cell-face FDM/PyAMG assembly and solve settings",
                label_reference="FDM labels for training/validation; analytic MMS on frozen test loads")
    params = ns["_sample_mms_parameters"](domain, 1200, ns["SECTION45_GAUSSIAN_MAX"], TRAIN_SEED)
    cp5.write(path / "config" / f"neural_{name}_M{M}_training_loads.json", dict(seed=TRAIN_SEED, count=1200, parameters={k: np.asarray(v).tolist() for k,v in params.items()}))
    frozen = cp5.c4.load_fields(path, ns, name, M)
    data.update(f_test=torch.from_numpy(frozen["f"].reshape(50, -1)[:, active].astype(np.float32)),
                u_test=torch.from_numpy(frozen["u"].reshape(50, -1)[:, active].astype(np.float64)),
                f_test_grid=torch.from_numpy(frozen["f"].astype(np.float32)), n_test=50,
                dataset_sha256=hashlib.sha256(f.tobytes()+labels.numpy().tobytes()).hexdigest())
    # Full physical arrays, not just seed differences, must not repeat a test load.
    for test in data["f_test"].numpy():
        if np.any(np.all(data["f_train"].numpy() == test, axis=1)) or np.any(np.all(data["f_val"].numpy() == test, axis=1)):
            raise AssertionError("A frozen test load leaked into training/validation")
    atomic_save(file, data)
    if repeat:
        original = torch.load(path / "references" / f"neural_{name}_M{M}_labels.pt", map_location="cpu", weights_only=False)
        if data["dataset_sha256"] != original["dataset_sha256"]:
            raise AssertionError("Independent cold label generation changed the seeded training data")
        del original
    del system, labels
    cp2.release()
    return data


def geo_namespace(path, ns, data, spec):
    namespace = cp2.fp32_namespace(ns, path)
    namespace.update(GEOFNO_MODES=spec["modes"], GEOFNO_WIDTH=spec["width"], GEOFNO_EPOCHS=1000,
                     GEOFNO_BATCH_SIZE=20, GEOFNO_EARLY_STOP_TARGET=-1., GEOFNO_VALIDATE_EVERY=1,
                     GEOFNO_EARLY_STOP_PATIENCE_CHECKS=100, GEOFNO_EARLY_STOP_MIN_EPOCHS=1,
                     GEOFNO_EARLY_STOP_ABS_DELTA=0., GEOFNO_EARLY_STOP_REL_DELTA=0.,
                     GEOFNO_TRAIN_OUTPUT_CHUNK=data["n_points"],
                     GEOFNO_VALIDATION_OUTPUT_CHUNK=data["n_points"], GEOFNO_FULL_VALIDATION_SAMPLES=200,
                     GEOFNO_ENABLE_CHECKPOINT=True, GEOFNO_RESUME_CHECKPOINT=True,
                     GEOFNO_CHECKPOINT_EVERY=10, GEOFNO_PRINT_EVERY=10,
                     GEOFNO_CHECKPOINT_DIR=path / "neural_resume" / cp5.identifier(spec))
    namespace["GEOFNO_CHECKPOINT_DIR"].mkdir(parents=True, exist_ok=True)
    signature_function = namespace["_geofno_checkpoint_signature"]
    def signature(*args):
        value = signature_function(*args)
        value.update(task="CP5-E1", dataset_sha256=data["dataset_sha256"], validation_patience=100, max_epochs=1000, no_target_stop=True,
                     full_training_output=True, cold_repeat=spec.get("offline_repeat", 0))
        return value
    namespace["_geofno_checkpoint_signature"] = signature
    save_original = namespace["_save_geofno_checkpoint"]
    load_original = namespace["_load_geofno_checkpoint"]
    def save(file, state):
        state["rng"] = rng()
        save_original(file, state)
        cp5.write(path / "neural_progress.json", dict(spec=spec, epoch=state["epoch"], best_epoch=state["best_epoch"], best_val=state["best_val"], optimization_s=state["optimization_elapsed_s"]))
        if (path / "STOP_AFTER_CHECKPOINT").exists():
            raise cp5.CheckpointPause("Neural fit paused after an epoch checkpoint")
    def load(file, signature_value):
        state = load_original(file, signature_value)
        if state is not None:
            restore_rng(state["rng"])
            if state["epoch"] >= 1000 or state["bad_validation_checks"] >= 100:
                namespace["GEOFNO_EPOCHS"] = state["epoch"]
        return state
    namespace["_save_geofno_checkpoint"], namespace["_load_geofno_checkpoint"] = save, load
    return namespace


class PlainFNO(nn.Module):
    """Four uniform Fourier layers, with the pinned official spectral primitive."""
    def __init__(self, spectral_class, width, modes, M):
        super().__init__()
        self.fc0 = nn.Linear(3, width)
        self.spectral = nn.ModuleList([spectral_class(width, width, modes, modes, s1=M, s2=M) for _ in range(4)])
        self.pointwise = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(4)])
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = self.fc0(x).permute(0, 3, 1, 2)
        for index, (spectral, pointwise) in enumerate(zip(self.spectral, self.pointwise)):
            x = spectral(x)+pointwise(x)
            if index < 3:
                x = F.gelu(x)
        return self.fc2(F.gelu(self.fc1(x.permute(0, 2, 3, 1)))).squeeze(-1)


def plain_model(ns, spec):
    official = {"__name__": "cp5_fno_official_primitive"}
    exec(compile(ns["g47_bundle"]()["official"], "cp5_fno_official_primitive", "exec"), official)
    return PlainFNO(official["SpectralConv2d"], spec["width"], spec["modes"], spec["M"]).to(ns["DEVICE"]).float()


def plain_forward(model, source, data, device):
    M = data["M"]
    f = ((source.to(device).float()-data["f_mean"])/data["f_std"]).reshape(-1, M, M)
    coordinates = data["coords"].to(device).float().reshape(M, M, 2).unsqueeze(0).expand(len(f), -1, -1, -1)
    x = torch.cat((f.unsqueeze(-1), coordinates), dim=-1)
    return model(x).reshape(len(f), -1)*data["u_std"]+data["u_mean"]


def relative_errors(pred, target):
    return torch.linalg.vector_norm(pred-target, dim=1)/torch.linalg.vector_norm(target, dim=1).clamp_min(1e-12)


def plain_train(path, ns, data, spec):
    torch.manual_seed(spec["seed"])
    torch.cuda.manual_seed_all(spec["seed"])
    model = plain_model(ns, spec)
    fresh = cp2.fp32_namespace(ns, path)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=fresh["GEOFNO_STEP_SIZE"], gamma=fresh["GEOFNO_GAMMA"])
    file = path / "neural_resume" / f"{cp5.identifier(spec)}.pth"
    file.parent.mkdir(exist_ok=True)
    first, best, bad, elapsed, best_weights = 1, np.inf, 0, 0., None
    history = []
    if file.exists():
        saved = torch.load(file, map_location=ns["DEVICE"], weights_only=False)
        if saved["spec"] != spec or saved["dataset_sha256"] != data["dataset_sha256"]:
            raise RuntimeError("FNO resume signature mismatch")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        first, best, bad, elapsed, best_weights = saved["epoch"]+1, saved["best"], saved["bad"], saved["elapsed_s"], saved["best_weights"]
        history = saved["history"]
        restore_rng(saved["rng"])
    start = time.perf_counter()
    epoch = first-1
    elapsed_now = elapsed
    for epoch in range(first, 1001) if bad < 100 else ():
        model.train()
        order = torch.randperm(1000)
        total = 0.
        for i0 in range(0, 1000, 20):
            indices = order[i0:i0+20]
            optimizer.zero_grad(set_to_none=True)
            pred = plain_forward(model, data["f_train"][indices], data, ns["DEVICE"])
            loss = relative_errors(pred, data["u_train"][indices].to(ns["DEVICE"]).float()).mean()
            loss.backward()
            optimizer.step()
            total += float(loss.detach())*len(indices)
        scheduler.step()
        model.eval()
        values = []
        with torch.inference_mode():
            for i0 in range(0, 200, 20):
                pred = plain_forward(model, data["f_val"][i0:i0+20], data, ns["DEVICE"])
                values.append(relative_errors(pred, data["u_val"][i0:i0+20].to(ns["DEVICE"]).float()).cpu())
        val = float(torch.cat(values).mean())
        if not np.isfinite(val):
            raise FloatingPointError("Nonfinite FNO validation error")
        if val < best:
            best, bad = val, 0
            best_weights = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            bad += 1
        cp2.sync()
        elapsed_now = elapsed+time.perf_counter()-start
        history.append(dict(epoch=epoch, train_rel_l2=total/1000, val_rel_l2=val, elapsed_s=elapsed_now))
        saved = dict(spec=spec, dataset_sha256=data["dataset_sha256"], epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), best=best, bad=bad, elapsed_s=elapsed_now, best_weights=best_weights, history=history, rng=rng())
        if epoch == 1 or epoch % 10 == 0 or bad >= 100 or epoch == 1000 or (path / "STOP_AFTER_CHECKPOINT").exists():
            atomic_save(file, saved)
        cp5.write(path / "neural_progress.json", dict(spec=spec, epoch=epoch, best_val=best, optimization_s=elapsed_now))
        if epoch == first or epoch % 10 == 0:
            print(f"[CP5 FNO] epoch={epoch}, val={val:.5e}, best={best:.5e}, bad={bad}/100", flush=True)
        if (path / "STOP_AFTER_CHECKPOINT").exists():
            raise cp5.CheckpointPause("FNO paused at completed epoch")
        if bad >= 100:
            break
    model.load_state_dict(best_weights)
    return dict(model=model.eval(), epochs_completed=epoch, best_val_loss=best, optimization_time_s=elapsed_now,
                offline_time_s=elapsed_now, history=pd.DataFrame(history), micro_batch_size=20,
                early_stop_reason="validation_patience_exhausted" if bad >= 100 else "max_epochs")


def worker(path, spec):
    cp5.c4.require_idle()
    ns = cp5.scope(path)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = dataset(path, ns, spec["domain"], spec["M"], spec.get("offline_repeat", 0))
    cp2.sync()
    torch.cuda.reset_peak_memory_stats()
    model_file = path / "models" / f"{spec['method']}_{cp5.identifier(spec)}.pt"
    if spec["method"] == "Geo-FNO":
        fresh = geo_namespace(path, ns, data, spec)
        if model_file.exists():
            saved = torch.load(model_file, map_location="cpu", weights_only=False)
            model = fresh["OfficialGeoFNO2d"](spec["modes"], spec["modes"], spec["width"], in_channels=3, out_channels=1, s1=spec["M"], s2=spec["M"]).to(ns["DEVICE"]).float()
            iphi = fresh["OfficialGeoIPHI"](width=spec["width"]).to(ns["DEVICE"]).float()
            model.load_state_dict(saved["model"])
            iphi.load_state_dict(saved["iphi"])
            entry = dict(saved["metadata"], model=model.eval(), iphi=iphi.eval())
        else:
            with cp5.sw.PeakRSS() as training_memory:
                entry = fresh["train_official_geofno"](data, seed=spec["seed"])
            entry.update(peak_training_rss_gib=training_memory.peak_bytes/2**30,
                         peak_training_gpu_gib=torch.cuda.max_memory_allocated()/2**30)
            atomic_save(model_file, dict(model={k:v.detach().cpu() for k,v in entry["model"].state_dict().items()},
                 iphi={k:v.detach().cpu() for k,v in entry["iphi"].state_dict().items()}, metadata={k:v for k,v in entry.items() if isinstance(v, (int, float, bool, str))}, spec=spec))
        def infer(source):
            out = []
            with torch.inference_mode():
                for i0 in range(0, len(source), entry["micro_batch_size"]):
                    out.append(fresh["_geofno_forward_full"](entry["model"], entry["iphi"], source[i0:i0+entry["micro_batch_size"]].to(ns["DEVICE"]).float(), data).cpu())
            return torch.cat(out)
        parameters = list(entry["model"].parameters())+list(entry["iphi"].parameters())
    else:
        if model_file.exists():
            saved = torch.load(model_file, map_location="cpu", weights_only=False)
            model = plain_model(ns, spec)
            model.load_state_dict(saved["model"])
            entry = dict(saved["metadata"], model=model.eval())
        else:
            with cp5.sw.PeakRSS() as training_memory:
                entry = plain_train(path, ns, data, spec)
            entry.update(peak_training_rss_gib=training_memory.peak_bytes/2**30,
                         peak_training_gpu_gib=torch.cuda.max_memory_allocated()/2**30)
            atomic_save(model_file, dict(model={k:v.detach().cpu() for k,v in entry["model"].state_dict().items()},
                 metadata={k:v for k,v in entry.items() if isinstance(v, (int, float, bool, str))}, spec=spec))
        def infer(source):
            out = []
            with torch.inference_mode():
                for i0 in range(0, len(source), 20):
                    out.append(plain_forward(entry["model"], source[i0:i0+20], data, ns["DEVICE"]).cpu())
            return torch.cat(out)
        parameters = list(entry["model"].parameters())
    cp2.sync()
    entry["model"].zero_grad(set_to_none=True)
    if spec["method"] == "Geo-FNO":
        entry["iphi"].zero_grad(set_to_none=True)
    if "history" in entry:
        entry["history"].to_csv(path / "logs" / f"{cp5.identifier(spec)}_history.csv", index=False)
    val_prediction = infer(data["f_val"]).double()
    test_prediction = infer(data["f_test"]).double()
    val = relative_errors(val_prediction, data["u_val"].double()).numpy()
    test = relative_errors(test_prediction, data["u_test"].double()).numpy()
    training_peak = entry.get("peak_training_gpu_gib", torch.cuda.max_memory_allocated()/2**30)
    retained = path / "logs/administrative_pause" / f"neural_{cp5.identifier(spec)}.json"
    if retained.exists():
        training_peak=cp5.read(retained)["peak_training_and_validation_gib"]
    measured = cp5.c4.timing(path, cp5.identifier(spec), lambda: infer(data["f_test"]), 50, True)
    train_time = entry["offline_time_s"]
    geometry = ({key:value for key,value in fresh.items() if "cache" in key.lower() and "geofno" in key.lower()}
                if spec["method"] == "Geo-FNO" else {})
    storage_roots = dict(model=entry["model"].state_dict(), coords=data["coords"], geometry=geometry,
                         coordinate_cache={key:value for key,value in data.items() if key.startswith("_coords")})
    if spec["method"] == "Geo-FNO":
        storage_roots["iphi"] = entry["iphi"].state_dict()
    storage = ns["g47_storage_bytes"](storage_roots)
    row = dict(**spec, **measured, status="ok", protocol=cp5.PROTOCOL, precision="float32", AMP=False, TF32=False,
               epochs=entry["epochs_completed"], stop_reason=entry["early_stop_reason"], micro_batch=entry["micro_batch_size"],
               train_samples=1000, validation_samples=200, test_samples=50, training_seed=TRAIN_SEED,
               validation_E_mean=float(val.mean()), validation_E_median=float(np.median(val)), validation_E_max=float(val.max()),
               E_mean=float(test.mean()), E_median=float(np.median(test)), E_max=float(test.max()),
               training_wall_s=train_time, data_generation_s=data["generation_time_s"], A_s=train_time+data["generation_time_s"],
               peak_training_and_validation_gib=training_peak,
               peak_training_rss_gib=entry.get("peak_training_rss_gib",np.nan),
               training_memory_scope="Fit and validation; original GPU peak retained for the already-completed primary fit when inference is rechecked",
               A_repeats=1, offline_origin="Independent cold seeded fit; three repeat records aggregated by the coordinator",
               n_parameters=sum(p.numel()*(2 if p.is_complex() else 1) for p in parameters),
               parameter_storage_MiB=sum(p.numel()*p.element_size() for p in parameters)/2**20,
               storage_MiB=sum(storage.values())/2**20, storage_breakdown_json=json.dumps(storage),
               storage_scope="Unique inference model/buffer, coordinate and Geo-FNO cache storages; no training data/optimizer",
               train_output_points=data["n_points"], validation_output_points=data["n_points"], latent_grid_M=spec["M"],
               checkpoint_every_epochs=10, label_reference=data["label_reference"],
               model_file=str(model_file.relative_to(path)), official_commit="d499bde15104f4ac34db6eaf57d3528a101e4ef6")
    pd.DataFrame(dict(query_index=np.arange(50), rel_l2_error=test)).to_csv(path / "chunks" / f"{cp5.identifier(spec)}_test_errors.csv", index=False)
    pd.DataFrame(dict(query_index=np.arange(200), rel_l2_error=val)).to_csv(path / "chunks" / f"{cp5.identifier(spec)}_validation_errors.csv", index=False)
    np.savez_compressed(path / "fields" / f"neural_{cp5.identifier(spec)}.npz", validation=val_prediction.numpy(),
                        test=test_prediction.numpy(), reference_test=data["u_test"].numpy(),
                        coords=data["coords"].numpy(), mask=np.asarray(data["mask"]), spec_json=json.dumps(spec))
    return row


def measured_fit(path, spec):
    """Independent cold repetitions are not confused with the seed robustness study."""
    repeats = []
    for repeat in range(3):
        actual = dict(spec, offline_repeat=repeat)
        try:
            row = cp5.run_case(path, "neural", actual)
        except cp5.CheckpointPause:
            raise
        except RuntimeError:
            failure = cp5.read(path / "chunks" / f"neural_{cp5.identifier(actual)}.json")
            row = dict(actual, status="failed", error=failure["error"], log=failure["log"], protocol=cp5.PROTOCOL)
        repeats.append(row)
        pd.DataFrame(repeats).to_csv(path / "cold" / f"neural_{cp5.identifier(spec)}.csv", index=False)
        if row["status"] != "ok":
            return dict(spec, status="failed", error=row["error"], log=row["log"], protocol=cp5.PROTOCOL,
                        A_repeats=sum(r["status"] == "ok" for r in repeats))
    costs = np.asarray([r["A_s"] for r in repeats])
    np.save(path / "timings" / f"neural_{cp5.identifier(spec)}_offline.npy", costs)
    return dict(repeats[0], A_s=float(np.median(costs)), A_q1_s=float(np.percentile(costs, 25)),
                A_q3_s=float(np.percentile(costs, 75)), A_repeats=3,
                training_wall_s=float(np.median([r["training_wall_s"] for r in repeats])),
                data_generation_s=float(np.median([r["data_generation_s"] for r in repeats])),
                offline_origin="Three independent cold processes with the same locked seed/configuration; separate label-generation repeat records",
                raw_offline_file=f"timings/neural_{cp5.identifier(spec)}_offline.npy",
                cold_fit_records=f"cold/neural_{cp5.identifier(spec)}.csv")


def experiments(path, item):
    cases = [dict(stage=item, method="Geo-FNO" if item == "E1" else "FNO", domain=name, M=64, width=width, modes=modes, seed=FIT_SEEDS[0])
             for name in (("circle", "square", "triangle") if item == "E1" else ("square",))
             for width in (32, 64) for modes in ((12, 16, 20) if item == "E1" else (12, 16))]
    cp5.set_status(path, item, "partial", "Independent-seed fits; validation-only architecture selection; no accuracy-target stopping")
    rows = []
    name = "e1_geofno_sweep.csv" if item == "E1" else "e2_fno.csv"
    for spec in cases:
        rows.append(measured_fit(path, spec))
        pd.DataFrame(rows).to_csv(path / name, index=False)
    selected = []
    for domain in sorted({spec["domain"] for spec in cases}):
        pool = [row for row in rows if row["domain"] == domain and row["status"] == "ok"]
        if not pool:
            continue
        best = min(pool, key=lambda row: (row["validation_E_mean"], row["width"], row["modes"]))
        frozen = {key:best[key] for key in ("stage", "method", "domain", "M", "width", "modes", "seed")}
        cp5.write(path / "config" / f"{item}_{domain}_architecture_lock.json", dict(spec=frozen, criterion="minimum validation mean relative L2 only", test_not_used=True))
        seed_rows = [best]
        for seed in FIT_SEEDS[1:]:
            row = measured_fit(path, dict(frozen, seed=seed))
            rows.append(row)
            seed_rows.append(row)
            pd.DataFrame(rows).to_csv(path / name, index=False)
        if all(row["status"] == "ok" for row in seed_rows):
            selected.append(dict(domain=domain, width=best["width"], modes=best["modes"], seeds=list(FIT_SEEDS),
                        E_mean_mean=float(np.mean([row["E_mean"] for row in seed_rows])), E_mean_min=min(row["E_mean"] for row in seed_rows),
                        E_mean_max=max(row["E_mean"] for row in seed_rows), A_s_median=float(np.median([row["A_s"] for row in seed_rows])),
                        protocol=cp5.PROTOCOL, offline_seed_fits=3, cold_repeats_per_seed=3))
        if item == "E2":
            rows.append(measured_fit(path, dict(frozen, M=128)))
            pd.DataFrame(rows).to_csv(path / name, index=False)
    if item == "E1":
        pd.DataFrame(selected).to_csv(path / "e1_geofno_selected.csv", index=False)
    expected = 24 if item == "E1" else 7
    complete = len(rows) == expected and all(row["status"] == "ok" for row in rows)
    cp5.set_status(path, item, "delivered" if complete else "partial",
                   f"{sum(row['status'] == 'ok' for row in rows)}/{expected} seeded configurations; three cold repeats each; failures retained as rows")
