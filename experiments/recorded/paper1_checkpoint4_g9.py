"""G9: E5 point-source Geo-FNO retraining with the accuracy target disabled.

Architecture, data, seeds, validation patience and the 500-epoch ceiling stay
unchanged. Checkpoints are isolated from E5 and never warm-start its networks.
"""
from __future__ import annotations

import os
for variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "8"
os.environ.setdefault("MPLBACKEND","Agg")
import argparse
import gc
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
import psutil
import torch
import paper1_checkpoint4 as cp4
import paper1_cp3_point_geofno as e5


ADDENDUM = "Addendum G9 to checkpoint 4: please retrain the three point-source Geo-FNO models from E5 without the 0.95% full-grid validation target, running to the 500-epoch limit with the other stopping rules unchanged, and report error and training time as in wp1b_geofno_pointsource.csv."


def disable_accuracy_target(namespace):
    expected = dict(GEOFNO_EPOCHS=500,GEOFNO_EARLY_STOP_MIN_EPOCHS=50,
        GEOFNO_EARLY_STOP_PATIENCE_CHECKS=12,GEOFNO_VALIDATE_EVERY=5,
        GEOFNO_EARLY_STOP_ABS_DELTA=1e-4,GEOFNO_EARLY_STOP_REL_DELTA=2e-3)
    for key,value in expected.items():
        if namespace[key] != value:
            raise AssertionError(f"E5 setting changed: {key}={namespace[key]} expected {value}")
    before = {k:v for k,v in namespace.items() if k.startswith("GEOFNO_") and isinstance(v,(str,bool,int,float))}
    namespace["GEOFNO_EARLY_STOP_TARGET"] = -1.
    after = {k:v for k,v in namespace.items() if k.startswith("GEOFNO_") and isinstance(v,(str,bool,int,float))}
    changes = {k:dict(old=before[k],new=after[k]) for k in before if before[k] != after[k]}
    if changes != {"GEOFNO_EARLY_STOP_TARGET":dict(old=.0095,new=-1.)}:
        raise AssertionError(f"Unexpected training-policy change: {changes}")
    return changes


def prepare(path):
    root = path / "G9"
    for folder in ("point_addendum/models","point_addendum/geofno_resume","point_addendum/references",
                   "point_addendum/timings","point_addendum/sources","point_addendum/chunks","logs","inputs"):
        (root/folder).mkdir(parents=True,exist_ok=True)
    if not (root/"config.json").exists():
        cp4.write(root/"config.json",dict(protocol=cp4.PROTOCOL,addendum="G9",source=ADDENDUM,
            created=cp4.now(),fresh_start_epoch=1,epochs_limit=500,accuracy_target_disabled=True,
            unchanged_patience_checks=12,unchanged_min_epochs=50,training_repeats=1,
            labels_reused_from_E5=True,precision="float32",TF32=False,AMP=False,
            source_code_sha256=cp4.digest(Path(__file__)),original_E5_code_sha256=cp4.digest(Path(e5.__file__))))
        (root/"ADDENDUM_G9_EN.md").write_text("# Checkpoint 4 Addendum G9\n\n"+ADDENDUM+"\n\nOnly the accuracy-target stopping branch is disabled. The patience rule may still stop a run before epoch 500; actual epochs and stop reasons must be reported. E5 results are retained, not overwritten. Each new domain starts from epoch 1.\n",encoding="utf-8")
        shutil.copy2(cp4.SOURCE/"wp1b_geofno_pointsource.csv",root/"inputs/E5_accepted.csv")
        shutil.copy2(Path(__file__),root/"inputs/paper1_checkpoint4_g9.py")
        shutil.copy2(Path(e5.__file__),root/"inputs/paper1_cp3_point_geofno.py")
        for name in ("circle","square","triangle"):
            shutil.copy2(cp4.SOURCE/"point_addendum"/f"geofno_pointsource_{name}_config.json",root/"inputs"/f"E5_{name}_config.json")
            source = cp4.SOURCE/"point_addendum/references"/f"geofno_point_labels_{name}_M64.pt"
            destination = root/"point_addendum/references"/source.name
            shutil.copy2(source,destination)
            for split in ("train","val"):
                source = cp4.SOURCE/"point_addendum/sources"/f"{name}_geofno_{split}.csv"
                shutil.copy2(source,root/"point_addendum/sources"/source.name)
        cp4.write(root/"frozen_inputs.json",{str(p.relative_to(root)):cp4.digest(p)
            for folder in (root/"inputs",root/"point_addendum/references",root/"point_addendum/sources")
            for p in folder.glob("*") if p.is_file()})
    return root


def verify(root):
    for relative,sha in cp4.read(root/"frozen_inputs.json").items():
        if cp4.digest(root/relative) != sha:
            raise RuntimeError(f"G9 frozen input changed: {relative}")
    if cp4.digest(Path(__file__)) != cp4.read(root/"config.json")["source_code_sha256"]:
        raise RuntimeError("G9 code changed after preparation")


def worker(path,name):
    cp4.require_idle()
    root = prepare(path)
    verify(root)
    ns = cp4.scope(path)
    label_path = root/"point_addendum/references"/f"geofno_point_labels_{name}_M64.pt"
    data = torch.load(label_path,map_location="cpu",weights_only=False)
    accepted_source = pd.read_csv(path/"sources"/f"{name}_test.csv")[["xi_x","xi_y"]].to_numpy()
    if not np.allclose(data["test_sources"],accepted_source,rtol=0,atol=1e-10):
        raise AssertionError("G9 changed the original physical test sources")
    target,xi = data["target"],data["test_sources"]
    reference,free = cp4.a3.exact_reference(cp4.SOURCE,ns,name,xi,M=64)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    fresh = e5.namespace(root,ns,data)
    changed = disable_accuracy_target(fresh)
    # Task signatures and the new directory prevent any E5 model/checkpoint reuse.
    signature = fresh["_geofno_checkpoint_signature"]
    def g9_signature(*args):
        value = signature(*args)
        value.update(task="point-corrector-G9-no-accuracy-target",accuracy_target=-1.)
        return value
    fresh["_geofno_checkpoint_signature"] = g9_signature
    config = cp4.read(root/"inputs"/f"E5_{name}_config.json")
    config.update(stopping_target=-1.,accuracy_target_disabled=True,task="G9",policy_changes=changed,
                  dataset_sha256=data["dataset_sha256"],original_label_file_sha256=cp4.digest(label_path),
                  imports_and_cuda_context_excluded=True)
    cp4.write(root/f"G9_{name}_config.json",config)
    model_path = root/"point_addendum/models"/f"geofno_pointsource_{name}_M64.pt"
    try:
        if model_path.exists():
            entry = e5.load_entry(fresh,torch.load(model_path,map_location="cpu",weights_only=False),ns["DEVICE"])
        else:
            print(f"[CP4/G9] {name}: E5 architecture/data, fresh epoch 1; target disabled; limit=500; patience unchanged",flush=True)
            torch.empty(1,device=ns["DEVICE"])
            cp4.cp.sync()
            cp4.cp.release()
            entry = fresh["train_official_geofno"](data,seed=20261005)
            entry["_g47_namespace"] = fresh
            metadata = {k:v for k,v in entry.items() if isinstance(v,(str,bool,int,float))}
            torch.save(dict(model={k:v.detach().cpu() for k,v in entry["model"].state_dict().items()},
                iphi={k:v.detach().cpu() for k,v in entry["iphi"].state_dict().items()},metadata=metadata),model_path)
            entry["history"].to_csv(root/f"wp1b_geofno_pointsource_{name}_history.csv",index=False)
        if entry["early_stop_reason"] == "full_grid_target_reached":
            raise AssertionError("Disabled accuracy stopping was still used")
        for network in (entry["model"],entry["iphi"]):
            if any(p.dtype != (torch.complex64 if p.is_complex() else torch.float32) for p in network.parameters()):
                raise AssertionError("G9 changed the E5 parameter precision")
        def apply():
            encoded = e5.encode_source(target,xi)
            corrector = e5.infer_corrector(entry,data,encoded).double().numpy()
            return corrector + cp4.sw.free_field(target,xi)
        pred = apply()
        records = cp4.a3.metric_records(ns,name,xi,target,reference,free,pred,method="GFNO",M=64,
            evaluation_grid_M=64,stage="G9",mode="point-corrector-target-disabled")
        pd.DataFrame(records).to_csv(root/f"wp1b_pointload_GFNO_{name}.csv",index=False)
        timing = cp4.a3.batch_timing(root,f"G9_{name}",apply,1000,device="cuda")
        error = np.linalg.norm(pred-reference,axis=1)/np.linalg.norm(reference-free,axis=1)
        row = dict(method="GFNO",domain=name,M=64,train_samples=1000,validation_samples=200,test_samples=1000,
            training_repeats=1,training_time_s=entry["optimization_time_s"],
            model_setup_s=entry["model_and_data_setup_time_s"],data_generation_s=data["generation_time_s"],
            data_generation_origin="unchanged E5 generation measurement; frozen labels reused",
            epochs=entry["epochs_completed"],micro_batch=entry["micro_batch_size"],stop_reason=entry["early_stop_reason"],
            error_mean=float(error.mean()),error_max=float(error.max()),
            err_corrector_median=float(np.median(error)),err_corrector_p95=float(np.percentile(error,95)),
            E_fp32_mean=float(error.mean()),E_fp32_max=float(error.max()),tf32=False,precision="float32",amp=False,
            mode="point-corrector-target-disabled",fresh_start_epoch=1,physical_training_grid_M=64,latent_grid_M=64,
            labels=data["labels"],input_encoding=data["input_encoding"],normalization=data["normalization_scope"],
            training_peak_gib=entry["peak_cuda_memory_gib"],A_s=entry["offline_time_s"]+data["generation_time_s"],
            offline_repeats=1,offline_origin="one fresh G9 fit/setup run plus unchanged E5 label-generation cost",
            persistent_mib=sum(p.numel()*p.element_size() for net in (entry["model"],entry["iphi"]) for p in net.parameters())/2**20,
            online_scope="source encoding + H2D + network + D2H + exact singularity add-back",
            accuracy_target_disabled=True,epochs_limit=500,status="ok",protocol=cp4.PROTOCOL)
        row.update(timing)
        cp4.write(root/f"G9_{name}_result.json",row)
        print(f"[CP4/G9] {name} complete: epochs={row['epochs']} stop={row['stop_reason']} median={row['err_corrector_median']:.6g} p95={row['err_corrector_p95']:.6g} train={row['training_time_s']:.2f}s",flush=True)
        return row
    finally:
        torch.set_default_dtype(torch.float64)
        cp4.cp.release()


def refresh(path):
    root = path/"G9"
    rows = [cp4.read(root/f"G9_{name}_result.json") for name in ("circle","square","triangle")
            if (root/f"G9_{name}_result.json").exists()]
    result = pd.DataFrame(rows)
    result.to_csv(path/"wp1b_geofno_pointsource.csv",index=False)
    old = pd.read_csv(root/"inputs/E5_accepted.csv")
    old["measurement_version"]="E5-with-0.95-percent-target"
    result["measurement_version"]="G9-without-accuracy-target"
    pd.concat([old,result],ignore_index=True).to_csv(path/"wp1b_geofno_E5_vs_G9.csv",index=False)
    status = pd.read_csv(path/"delivery_status.csv")
    status = status[~status.item.eq("G9")]
    complete = sum(r.get("status")=="ok" for r in rows)
    g9 = dict(item="G9",status="delivered" if complete==3 else "partial",completed=complete,requested=3,
        reason="Three E5 point Geo-FNO networks retrained without accuracy-target stopping" if complete==3 else "See G9 domain logs; pending or failed domains retained")
    pd.concat([status,pd.DataFrame([g9])],ignore_index=True).to_csv(path/"delivery_status.csv",index=False)
    view = pd.concat([old,result],ignore_index=True)
    cols = [k for k in ("measurement_version","domain","epochs","stop_reason","training_time_s",
        "err_corrector_median","err_corrector_p95","error_mean","error_max","b_s","micro_batch") if k in view]
    (path/"CHECKPOINT4_G9_RESULTS_EN.md").write_text("# Checkpoint 4 Addendum G9\n\n"+ADDENDUM+
        "\n\nThe earlier E5 runs are retained unchanged. New runs use the same labels, sources, architecture, optimizer and sampling. Only the 0.0095 validation accuracy-target stopping branch is disabled; patience and the 500-epoch cap remain unchanged. An early patience stop is reported as such, not described as 500 epochs. Training repeats remain one as in E5.\n\n"+
        cp4.markdown(view[cols])+"\n\nThe online timings include source encoding, transfers, network evaluation and exact singularity add-back, using three warmups and twenty full-batch repeats. Frozen E5 label-generation cost is separately attributed; labels are not regenerated or tuned on test sources. No new figures were produced.\n",encoding="utf-8")
    cp4.manifest(path)


def run(path=None,domains=("circle","square","triangle")):
    path = cp4.directory(path)
    cp4.require_idle()
    checkpoint4_lock = path/"worker.lock"
    if checkpoint4_lock.exists():
        item = cp4.read(checkpoint4_lock)
        if psutil.pid_exists(item["pid"]):
            raise RuntimeError("G1-G5 timing is still active. Run G9 after it completes.")
    root = prepare(path)
    verify(root)
    lock = root/"worker.lock"
    if lock.exists():
        old = cp4.read(lock)
        if psutil.pid_exists(old["pid"]):
            raise RuntimeError("A G9 coordinator is already active")
        lock.unlink()
    cp4.write(lock,dict(pid=os.getpid(),create_time=psutil.Process().create_time()))
    try:
        for name in domains:
            destination = root/f"G9_{name}_result.json"
            if destination.exists() and cp4.read(destination).get("status")=="ok":
                continue
            cp4.write(root/"progress.json",dict(status="running",domain=name,updated=cp4.now()))
            log = root/"logs"/f"G9_{name}.log"
            with log.open("w",encoding="utf-8") as stream:
                process = subprocess.run([sys.executable,"-u",str(Path(__file__)),"worker","--directory",str(path),"--domain",name],stdout=stream,stderr=subprocess.STDOUT)
            if process.returncode:
                cp4.write(destination,dict(domain=name,status="failed",error=log.read_text(encoding="utf-8",errors="replace")[-6000:]))
            refresh(path)
        rows = [cp4.read(root/f"G9_{name}_result.json") for name in ("circle","square","triangle") if (root/f"G9_{name}_result.json").exists()]
        cp4.write(root/"progress.json",dict(status="complete" if len(rows)==3 and all(r.get("status")=="ok" for r in rows) else "partial",updated=cp4.now()))
        refresh(path)
    finally:
        lock.unlink(missing_ok=True)
    return path


def queue_after_measurements(path):
    lock = path / "worker.lock"
    print("[CP4/G9] Queued after G1-G5; no GPU context or training is started while their coordinator is active.",flush=True)
    while lock.exists():
        record = cp4.read(lock)
        try:
            process = psutil.Process(record["pid"])
            if abs(process.create_time()-record["create_time"]) > 1:
                break
        except psutil.NoSuchProcess:
            break
        time.sleep(10)
    progress = cp4.read(path/"progress.json")
    if progress["status"] != "complete":
        raise RuntimeError(f"G1-G5 need inspection before G9: {progress}")
    return run(path)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("run","worker","refresh","queue"))
    parser.add_argument("--directory")
    parser.add_argument("--domain",choices=("circle","square","triangle"))
    args=parser.parse_args()
    path=cp4.directory(args.directory)
    if args.command=="run":
        run(path)
    elif args.command=="worker":
        worker(path,args.domain)
    elif args.command=="queue":
        queue_after_measurements(path)
    else:
        refresh(path)
