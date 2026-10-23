"""Run the unmodified mathematical core of Sun's original Poisson disc script.

AST extraction stops before the original training loop/plotting tail. The
original train_epoch/test_epoch are compiled verbatim. Only checkpoint/log
administration is wrapped, including exact epoch-boundary resume.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

from paper1_checkpoint5 import ROOT, write, read, set_status, PROTOCOL

VENDOR = ROOT / "paper1_checkpoint5/vendor/SgEncd_Green_Function"
ORIGINAL = VENDOR / "Exp_Poisson2D/SgEncd_Green_Poisson2D"
TRAIN_DIR = ORIGINAL / "Train_SgEncd_Green_Poisson2D"
SCRIPT = TRAIN_DIR / "train_SgEncd_Green_Poisson2D.py"
AUTHOR_MODEL = ORIGINAL / "Data/Checkpoints/Poisson2D/simulation_0/model_best.pth.tar"
AUTHOR_LOG = ORIGINAL / "Data/Checkpoints/Poisson2D/simulation_0/log.txt"
PAPER_BEST = 4.87e-6


def rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def atomic_save(file, value):
    temporary = file.with_suffix(file.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(file)


def original_namespace(path, seed=20261007):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = SCRIPT.read_text(encoding="utf-8")
    nodes = ast.parse(source).body
    prefix = []
    for node in nodes:
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == "epoch":
            break
        prefix.append(node)
    else:
        raise RuntimeError("Original epoch loop not found; do not guess author architecture")
    namespace = {"__name__": "sun_original_definitions", "__file__": str(SCRIPT)}
    argv = sys.argv
    sys.path.insert(0, str(TRAIN_DIR))
    try:
        sys.argv = [str(SCRIPT), "--checkpoint", str(path / "e3_sun/author_io"), "--image", str(path / "e3_sun/unused_image_directory")]
        exec(compile(ast.Module(body=prefix, type_ignores=[]), str(SCRIPT), "exec"), namespace)
    finally:
        sys.argv = argv
    assert namespace["width"] == 40 and namespace["depth"] == 3 and namespace["num_epochs"] == 30000
    assert namespace["beta_bndry"] == namespace["beta_symtr"] == namespace["beta_snglr"] == 400
    assert next(namespace["model"].parameters()).dtype == torch.float64
    return namespace


def gate_row(path, row):
    file = path / "p2_gates.csv"
    frame = pd.read_csv(file) if file.exists() else pd.DataFrame()
    if len(frame):
        frame = frame[~frame.example.eq(row["example"])]
    row["protocol"] = PROTOCOL
    pd.concat([frame, pd.DataFrame([row])], ignore_index=True).to_csv(file, index=False)


def train_gate(path):
    path = Path(path)
    root = path / "e3_sun"
    root.mkdir(exist_ok=True)
    file = root / "resume.pth"
    seed = read(path / "config.json")["E3_seed"]
    completed_file = root / "gate_complete.json"
    if completed_file.exists():
        return read(completed_file)
    if not torch.cuda.is_available():
        raise RuntimeError("E3 original gate requires the requested GPU")
    set_status(path, "E3.1", "partial", "Author checkpoint evaluation followed by full 30,000-epoch original-script retraining; resume enabled")
    namespace = original_namespace(path, seed)
    model, optimizer, scheduler = namespace["model"], namespace["optimizer"], namespace["schedular"]
    device = namespace["device"]
    source = SCRIPT.read_text(encoding="utf-8")
    commit = subprocess.check_output(["git", "-C", str(VENDOR), "rev-parse", "HEAD"], text=True).strip()
    log = pd.read_csv(AUTHOR_LOG, sep="\t")
    author_loss = pd.to_numeric(log.TestLoss)
    config = dict(seed=seed, original_git_commit=commit, original_script_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  author_checkpoint_sha256=hashlib.sha256(AUTHOR_MODEL.read_bytes()).hexdigest(),
                  precision="float64", width=40, depth=3, README_depth=4, epochs=30000,
                  author_log_rows=len(log), author_log_best=float(author_loss.min()), author_log_best_epoch=int(author_loss.idxmin())+1,
                  author_log_final=float(author_loss.iloc[-1]), teacher_comparison_value=PAPER_BEST,
                  mathematical_changes="none: original train_epoch/test_epoch, model, data and optimizer unchanged",
                  administrative_changes="Seed recorded; figures skipped; atomic epoch-boundary checkpoint and append-only CSV; true resume after scheduler step",
                  author_best_selection="minimum TRAIN loss (preserved); additional best TEST checkpoint only for gate diagnosis",
                  train_epoch_note="Original cumulative-within-epoch loss reporting retained exactly")
    write(root / "config.json", config)
    shutil_files = ((SCRIPT, "original_train_script.py"), (AUTHOR_LOG, "author_log.txt"))
    import shutil
    for original, name in shutil_files:
        shutil.copy2(original, root / name)
    if not (root / "author_checkpoint_evaluation.json").exists():
        states = rng()
        author = copy.deepcopy(model)
        checkpoint = torch.load(AUTHOR_MODEL, map_location=device, weights_only=False)
        author.load_state_dict(checkpoint["state_dict"])
        value = namespace["test_epoch"](0, author, optimizer, device)
        write(root / "author_checkpoint_evaluation.json", dict(test_mse=value, ratio=value/PAPER_BEST, own_script_test_seed=seed,
              samples=10000, saved_checkpoint_epoch=checkpoint.get("epoch"), checkpoint_selection="original minimum training loss"))
        gate_row(path, dict(method="Sun-original", example="author_checkpoint_TestLoss", paper_value=PAPER_BEST, our_value=value,
                 ratio=value/PAPER_BEST, **{"pass": .5 <= value/PAPER_BEST <= 2}, gpu_hours=0,
                 notes="Own original-script 10000-pair test sampler; author model_best selects training loss, not minimum logged test loss"))
        del checkpoint, author
        restore_rng(states)
    start_epoch, train_best, test_best, elapsed = 0, 1e10, np.inf, 0.
    if file.exists():
        checkpoint = torch.load(file, map_location=device, weights_only=False)
        if checkpoint["config_hash"] != hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest():
            raise RuntimeError("Sun resume configuration differs; cannot silently continue")
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"]
        train_best, test_best, elapsed = checkpoint["train_best"], checkpoint["test_best"], checkpoint["elapsed_s"]
        restore_rng(checkpoint["rng"])
        del checkpoint
    hash_config = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    training_start = time.perf_counter()
    csv = root / "training_log.csv"
    if csv.exists():
        # Discard at most an uncheckpointed final log line after an interrupted write.
        logged = pd.read_csv(csv)
        logged[logged.epoch <= start_epoch].to_csv(csv, index=False)
    for epoch in range(start_epoch, 30000):
        values = namespace["train_epoch"](epoch, model, optimizer, device)
        test = namespace["test_epoch"](epoch, model, optimizer, device)
        if not np.isfinite(values).all() or not np.isfinite(test):
            raise FloatingPointError(f"Nonfinite original Sun loss at epoch {epoch+1}; last completed checkpoint preserved")
        best_train, best_test = values[0] < train_best, test < test_best
        train_best, test_best = min(train_best, values[0]), min(test_best, test)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        torch.cuda.synchronize()
        total_s = elapsed + time.perf_counter()-training_start
        checkpoint = dict(epoch=epoch+1, state_dict=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                          train_best=train_best, test_best=test_best, final_test=test, elapsed_s=total_s, rng=rng(), config_hash=hash_config)
        atomic_save(file, checkpoint)
        if best_train:
            atomic_save(root / "model_best_train.pth", checkpoint)
        if best_test:
            atomic_save(root / "model_best_test.pth", checkpoint)
        row = dict(epoch=epoch+1, lr=lr, train_loss=values[0], test_mse=test, regular_loss=values[1], boundary_loss=values[2],
                   singularity_loss=values[3], symmetry_loss=values[4], elapsed_s=total_s)
        pd.DataFrame([row]).to_csv(csv, index=False, mode="a", header=not csv.exists())
        write(root / "progress.json", dict(status="running", epoch=epoch+1, target=30000, best_test_mse=test_best,
              final_test_mse=test, elapsed_s=total_s, gpu_hours=total_s/3600, checkpoint=str(file), pid=os.getpid()))
        if epoch == start_epoch or (epoch+1) % 25 == 0:
            print(f"[E3 Sun] epoch={epoch+1}/30000 test={test:.8e} best={test_best:.8e} elapsed={total_s/3600:.3f} h", flush=True)
        if (path / "STOP_AFTER_CHECKPOINT").exists():
            write(root / "progress.json", dict(status="paused_at_checkpoint", epoch=epoch+1, elapsed_s=total_s, checkpoint=str(file)))
            set_status(path, "E3.1", "partial", f"Paused after completed epoch {epoch+1}/30000; exact state preserved")
            return dict(status="paused", epoch=epoch+1)
    ratio = test_best/PAPER_BEST
    passed = .5 <= ratio <= 2
    result = dict(status="passed" if passed else "failed", best_test_mse=test_best, final_test_mse=test, ratio=ratio, wall_s=total_s,
                  gpu_hours=total_s/3600, epochs=30000)
    for example, value in (("retrain_best_TestLoss", test_best), ("retrain_final_TestLoss", test)):
        gate_row(path, dict(method="Sun-original", example=example, paper_value=PAPER_BEST if "best" in example else config["author_log_final"], our_value=value,
                ratio=value/(PAPER_BEST if "best" in example else config["author_log_final"]), **{"pass": passed if "best" in example else np.nan},
                gpu_hours=total_s/3600, notes="Full 30000 epochs; no early stopping; original FP64; gate based on best test MSE"))
    gate_row(path, dict(method="Sun-original", example="MATLAB_preconditioner_optional", paper_value=np.nan, our_value=np.nan, ratio=np.nan,
                       **{"pass": np.nan}, gpu_hours=0, notes="Not run: optional MATLAB reproduction is separate from mandatory learned-Green gate"))
    write(completed_file, result)
    write(root / "progress.json", result)
    set_status(path, "E3.1", "delivered", f"Original 30000-epoch gate {result['status']}; best test MSE ratio={ratio:.6g}")
    if not passed:
        set_status(path, "E3.2", "not_run", "Required retraining gate failed; no substitute method or measured performance ratio")
        (path / "E3_GATE_NOTE_EN.md").write_text(
            f"The original Sun et al. Poisson-disc script completed 30,000 epochs in {total_s/3600:.3f} GPU hours. "
            f"Its best test MSE was {test_best:.8e}, ratio {ratio:.4f} to 4.87e-6, outside the required [0.5, 2] interval. "
            "E3 has therefore stopped at the gate, as requested. No replacement baseline has been used. Configuration, training log and checkpoints are retained.\n", encoding="utf-8")
    return result
