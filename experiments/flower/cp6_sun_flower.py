"""CP6 E4: minimal Eq. (43)/(44) adaptation of the authors' 2-D Poisson training."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime
import difflib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from itertools import cycle

from cp6_driver import ROOT, MATERIALS, prepare_run, read_json, write_json, sha256
from cp6_phase2 import authorize

sys.path.insert(0, str(MATERIALS))
import cp6_definitions as D

VENDOR = ROOT/"vendor/SgEncd_Green_Function"
if not VENDOR.is_dir():
    VENDOR = ROOT.parent/"comparison_experiments/vendor/SgEncd_Green_Function"
TRAIN = VENDOR/"Exp_Poisson2D/SgEncd_Green_Poisson2D/Train_SgEncd_Green_Poisson2D"
SCRIPT = TRAIN/"train_SgEncd_Green_Poisson2D.py"
MODEL = TRAIN/"Models/FcNet/FcNet.py"
CONFIG = dict(seed=20261015, epochs=30000, width=40, paper_depth=6, author_depth_blocks=3,
              N_R=640, N_S=200, N_B=640, M_sources=160, batch_num=8,
              penalties=[400,400,400], radii=[0.1,0.08,0.064,0.005],
              optimizer="AdamW", lr=1e-3, betas=[0.9,0.999], eps=1e-8,
              weight_decay=0.01, milestones=[15000,25000], gamma=0.1,
              dtype="float64", cpu_threads=8, TF32=False,
              checkpoint_selection="minimum author train_epoch cumulative training loss",
              test_based_stopping=False, early_stopping=False,
              commit="b867c0e3991ce448c8f9e9a8fc75df01f6181252")


def seed_all():
    random.seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])
    torch.cuda.manual_seed_all(CONFIG["seed"])
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda"]])


def atomic_save(path, data):
    temporary = Path(str(path)+".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def make_model():
    spec = importlib.util.spec_from_file_location("cp6_author_fcnet", MODEL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.FcNet(5, CONFIG["width"], 1, CONFIG["author_depth_blocks"])
    model.Xavier_initi()
    return model


class ArrayDataset(torch.utils.data.Dataset):
    def __init__(self, values, attribute):
        setattr(self, attribute, values)
        self.values = values

    def __len__(self):
        return len(self.values)

    def __getitem__(self, i):
        return self.values[i]


class Augmentation:
    @staticmethod
    def augmented_func(pairs):
        return torch.log(torch.linalg.vector_norm(pairs[:,:2]-pairs[:,2:], dim=1, keepdim=True))


def pairs(x, y):
    return torch.cat([x[:,None,:].expand(-1,len(y),-1).reshape(-1,2),
                      y[None,:,:].expand(len(x),-1,-1).reshape(-1,2)], dim=1)


def make_data():
    gen = np.random.default_rng(CONFIG["seed"])
    interior = lambda n: torch.from_numpy(D.sample_interior(n, gen))
    regular = pairs(interior(CONFIG["N_R"]), interior(CONFIG["M_sources"]))
    # The supplied sampler is uniform in arclength. A seeded random phase
    # preserves the authors' random boundary offset without changing geometry.
    boundary = torch.from_numpy(D.boundary_points(CONFIG["N_B"], shift=float(gen.random()))[0])
    boundary = pairs(boundary, interior(CONFIG["M_sources"]))
    centres = interior(CONFIG["M_sources"])
    radii = torch.tensor(CONFIG["radii"])
    centres = centres[:,None,:].expand(-1,4,-1).reshape(-1,1,2)
    radii = radii[None,:].expand(CONFIG["M_sources"],-1).reshape(-1,1,1)
    angle = 2*np.pi*torch.rand(CONFIG["M_sources"]*4,CONFIG["N_S"],1)
    y = centres.expand(-1,CONFIG["N_S"],-1)
    x = y+radii*torch.cat([torch.cos(angle),torch.sin(angle)], dim=2)
    singular = torch.cat([x,y], dim=2)
    return regular, boundary, singular


def author_train_function(namespace, directory=None):
    source = SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train_epoch")
    original = ast.get_source_segment(source,node)
    replacements = {
        "Residual_reglr": "Residual_reglr = -(1+smppts_reglr[:,[0]]**2)*(Gx1x1_NN_reglr + Gx2x2_NN_reglr + 2*Gx1z_NN_reglr*normVec_reglr[:,[0]] + 2*Gx2z_NN_reglr*normVec_reglr[:,[1]] + Gzz_NN_reglr/dist_xy_reglr**2) - 2*smppts_reglr[:,[0]]*(Gx1_NN_reglr + Gz_NN_reglr*normVec_reglr[:,[0]])",
        "Integral_Snglr": "Integral_Snglr = -2*np.pi*torch.mean((1+smppts_snglr[:,0].reshape(-1,num_snglr_pts_x)**2)*(Gx1_NN_snglr*diff_x1_y1 + Gx2_NN_snglr*diff_x2_y2 + Gz_NN_snglr), dim=1)"}
    lines = original.splitlines(keepends=True)
    base = node.lineno
    edits = []
    for child in ast.walk(node):
        if isinstance(child,ast.Assign) and len(child.targets)==1 and isinstance(child.targets[0],ast.Name):
            name = child.targets[0].id
            if name in replacements:
                edits.append((child.lineno-base,child.end_lineno-base+1,"        "+replacements[name]+"\n"))
    if len(edits)!=2:
        raise RuntimeError("Author function changed: expected exactly two mathematical substitutions")
    for start,stop,text in sorted(edits,reverse=True):
        lines[start:stop] = [text]
    adapted = "".join(lines)
    if directory is not None:
        (directory/"e4_sun_train_epoch_original.py").write_text(original+"\n",encoding="utf-8")
        (directory/"e4_sun_train_epoch_flower.py").write_text(adapted+"\n",encoding="utf-8")
        difference = "".join(difflib.unified_diff(original.splitlines(True),adapted.splitlines(True),
                             fromfile="author/train_epoch",tofile="CP6/Eq44/train_epoch"))
        (directory/"e4_sun_script.diff").write_text(difference,encoding="utf-8")
    exec(compile(adapted,"e4_sun_train_epoch_flower.py","exec"),namespace)
    return namespace["train_epoch"]


def setup(directory):
    seed_all()
    regular,boundary,singular = make_data()
    datasets = [ArrayDataset(v,a) for v,a in zip([regular,boundary,singular],
                ["SmpPts_Train","SmpPts_Bndry","SmpPts_Snglr"])]
    loaders = [DataLoader(d,batch_size=len(d)//8,shuffle=True,num_workers=0) for d in datasets]
    ns = dict(torch=torch,np=np,cycle=cycle,Exact_Solution=Augmentation,dim_prob=2,
              num_snglr_pts_x=CONFIG["N_S"], beta_bndry=400,beta_symtr=400,beta_snglr=400)
    for name,loader,data in zip(["reglr","bndry","snglr"],loaders,datasets):
        ns["dataloader_"+name] = loader
        ns["traindata_"+name] = data
    fn = author_train_function(ns,directory)
    model = make_model().cuda()
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-3,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer,CONFIG["milestones"],gamma=.1)
    sampling = dict(regular_pairs=list(regular.shape),boundary_pairs=list(boundary.shape),
                    singular_circles=list(singular.shape), minibatch_sizes=[len(l.dataset)//8 for l in loaders],
                    fraction_ring_receivers_outside=float((~D.inside(singular[:,:,:2].numpy())).mean()),
                    ring_policy="As author sampler: sources inside, circles not clipped or rejected at boundary",
                    training_data_sha256=hashlib.sha256(b"".join(v.numpy().tobytes() for v in [regular,boundary,singular])).hexdigest())
    return model,optimizer,scheduler,fn,sampling


def diagnostics(model):
    """Independent physical diagnostics, never used for selection or stopping."""
    gen = np.random.default_rng(20261115)
    x,y = [torch.tensor(D.sample_interior(2000,gen),device="cuda") for _ in range(2)]
    with torch.no_grad():
        xy,yx = torch.cat([x,y],1),torch.cat([y,x],1)
        a,b = model(torch.cat([xy,Augmentation.augmented_func(xy)],1)),model(torch.cat([yx,Augmentation.augmented_func(yx)],1))
        symmetry = float(torch.sqrt(torch.mean((a-b)**2)))
    centres = torch.tensor(D.sample_interior(160,gen),device="cuda")
    angle = torch.arange(200,device="cuda")*(2*np.pi/200)
    unit = torch.stack([angle.cos(),angle.sin()],1)
    result = dict(symmetry_rms_2000_pairs=symmetry)
    for radius in CONFIG["radii"]:
        xx = centres[:,None,:]+radius*unit[None,:,:]
        yy = centres[:,None,:].expand_as(xx)
        p = torch.cat([xx,yy],2).reshape(-1,4)
        augmented = torch.cat([p,Augmentation.augmented_func(p)],1).requires_grad_(True)
        value = model(augmented)
        grad = torch.autograd.grad(value,augmented,torch.ones_like(value))[0]
        flux = -2*np.pi*((1+p[:,0]**2)*(torch.sum(grad[:,:2]*(p[:,:2]-p[:,2:]),1)+grad[:,4])).reshape(160,200).mean(1)
        result[f"flux_rms_r{radius:g}"] = float(torch.sqrt(torch.mean((flux-1)**2)))
    return result


def train(directory, stop_epoch=None):
    directory = authorize(directory)
    if not torch.cuda.is_available():
        raise RuntimeError("E4 requires the same GPU as the other learned methods")
    checkpoint = directory/"models/e4_sun_resume.pt"
    config = dict(CONFIG, script_sha256=sha256(SCRIPT), model_sha256=sha256(MODEL),
                  geometry_sha256=sha256(MATERIALS/"cp6_definitions.py"))
    config_hash = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    config.update(config_hash=config_hash)
    if (directory/"e4_sun_config.json").exists() and read_json(directory/"e4_sun_config.json") != config:
        raise RuntimeError("Refusing to resume a different E4 configuration")
    write_json(directory/"e4_sun_config.json",config)
    model,optimizer,scheduler,epoch_fn,sampling = setup(directory)
    write_json(directory/"e4_sun_sampling.json",sampling)
    completed,elapsed,best = 0,0.,float("inf")
    csv = directory/"e4_sun_training.csv"
    if checkpoint.exists():
        saved = torch.load(checkpoint,map_location="cpu",weights_only=False)
        if saved["config_hash"] != config_hash or saved["sampling_hash"] != sampling["training_data_sha256"]:
            raise RuntimeError("Configuration or training samples differ from the saved trajectory")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        completed,elapsed,best = saved["epoch"],saved["elapsed_s"],saved["best_training_loss"]
        restore_rng(saved["rng"])
        if csv.exists():
            history = pd.read_csv(csv)
            history[history.epoch<=completed].to_csv(csv,index=False)
    elif csv.exists():
        raise RuntimeError("Training history exists without its resume checkpoint")
    note = ("# E4: Sun et al. on the flower\n\n"
            f"Author repository commit: `{CONFIG['commit']}`. The repository contains no Eq. (43) flower/variable-coefficient training script.\n\n"
            "The original 2-D Poisson `train_epoch` is retained except for the Eq. (44) variable-coefficient residual and coefficient-weighted flux (see diff). Domain/source samplers import the supplied flower definitions.\n\n"
            "Table 3 training sizes map to (N_R,N_S,N_B,M)=(640,200,640,160). With the original eight mini-batches this gives 12800 regular pairs, 12800 boundary pairs and 80 circles (200 samples each) per update.\n\n"
            "Table 3 depth 6 is six hidden Tanh layers, implemented as three original FcBlock objects, two Linear/Tanh layers each; input/output maps are unchanged. This is not six FcBlock objects (which would double the hidden depth).\n\n"
            "Circles are not clipped or centre-filtered, matching the author's sampler; the coefficient is defined on them. Sampling diagnostics report the outside fraction.\n\n"
            "Selection uses the original cumulative epoch training-loss aggregation, including its within-epoch cumulative weights. Also recorded: the conventional weighted loss from the four epoch component means. No test data, test threshold or early stopping is used.\n\n"
            "There is no published numerical accuracy gate for Eq. (43). Independent flux/symmetry diagnostics are recorded at completion, not used for model selection.\n\n"
            "A is one training run, not a three-cold-fit median. Paused time is excluded. Checkpoint I/O is tracked separately. E2/E3/online benchmark timings must wait for training to finish.\n")
    (directory/"e4_sun_note.md").write_text(note,encoding="utf-8")
    past = pd.read_csv(csv) if csv.exists() else None
    prior_training_wall_s = float((past.epoch_s+past.checkpoint_io_s).sum()) if past is not None else 0.
    previous_progress = read_json(directory/"e4_progress.json") if (directory/"e4_progress.json").exists() else {}
    if previous_progress.get("epoch")==completed:
        prior_training_wall_s = max(prior_training_wall_s,previous_progress.get("training_wall_s",0.))
    print(f"E4 starting/resuming epoch {completed+1}/30000, GPU={torch.cuda.get_device_name(0)}",flush=True)
    wall_session = time.perf_counter()
    for epoch in range(completed,CONFIG["epochs"]):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        losses = epoch_fn(epoch,model,optimizer,torch.device("cuda"))
        scheduler.step()
        torch.cuda.synchronize()
        epoch_s = time.perf_counter()-t0
        elapsed += epoch_s
        if not np.isfinite(losses).all():
            raise FloatingPointError(f"Non-finite E4 losses at epoch {epoch+1}: {losses}")
        is_best = losses[0] < best
        best = min(best,losses[0])
        saved = dict(epoch=epoch+1,model=model.state_dict(),optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(),rng=rng_state(),elapsed_s=elapsed,
                     best_training_loss=best,config_hash=config_hash,
                     sampling_hash=sampling["training_data_sha256"],last_losses=losses)
        t_io = time.perf_counter()
        atomic_save(checkpoint,saved)
        if is_best:
            atomic_save(directory/"models/e4_sun_best.pt",saved)
        io_s = time.perf_counter()-t_io
        row = dict(epoch=epoch+1,lr=lr,epoch_s=epoch_s,elapsed_s=elapsed,checkpoint_io_s=io_s,
                   train_loss=losses[0],loss_regular=losses[1],loss_boundary=losses[2],
                   loss_flux=losses[3],loss_symmetry=losses[4],
                   weighted_component_loss=losses[1]+400*sum(losses[2:]),
                   best_training_loss=best,is_best=is_best)
        pd.DataFrame([row]).to_csv(csv,index=False,mode="a",header=not csv.exists())
        progress = dict(status="running",pid=os.getpid(),epoch=epoch+1,total_epochs=30000,
                        train_loss=losses[0],best_training_loss=best,elapsed_s=elapsed,
                        elapsed_s_definition="sum of synchronized epoch compute times, excluding checkpoint I/O",
                        training_wall_s=prior_training_wall_s+time.perf_counter()-wall_session,
                        mean_epoch_s=elapsed/(epoch+1),eta_s=elapsed/(epoch+1)*(29999-epoch),
                        heartbeat=datetime.now().isoformat(),checkpoint=str(checkpoint))
        write_json(directory/"e4_progress.json",progress)
        if epoch<5 or (epoch+1)%25==0:
            print(f"[E4] epoch={epoch+1:5d}, loss={losses[0]:.6e}, epoch_s={epoch_s:.3f}, best={best:.6e}",flush=True)
        if (directory/"STOP_E4").exists() or (stop_epoch is not None and epoch+1>=stop_epoch):
            progress.update(status="paused_checkpoint_saved")
            write_json(directory/"e4_progress.json",progress)
            return progress
    model.load_state_dict(torch.load(directory/"models/e4_sun_best.pt",map_location="cpu",weights_only=False)["model"])
    checks = diagnostics(model)
    write_json(directory/"e4_sun_diagnostics.json",checks)
    progress = dict(status="training_complete",pid=os.getpid(),epoch=30000,elapsed_s=elapsed,
                    training_wall_s=prior_training_wall_s+time.perf_counter()-wall_session,
                    best_training_loss=best,diagnostics=checks,heartbeat=datetime.now().isoformat(),
                    evaluation_status="pending E1 completion and idle-GPU timing phase")
    write_json(directory/"e4_progress.json",progress)
    return progress


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory")
    parser.add_argument("--stop-epoch",type=int)
    args = parser.parse_args()
    directory = Path(args.directory) if args.directory else prepare_run()
    try:
        train(directory,args.stop_epoch)
    except Exception:
        write_json(directory/"e4_progress.json",dict(status="failed",pid=os.getpid(),error=traceback.format_exc(),
                                                    heartbeat=datetime.now().isoformat()))
        raise
