"""Finalize the English checkpoint-5 record without inventing missing results."""
from pathlib import Path
import csv
import io
import json
import shutil
import zipfile
import numpy as np
import pandas as pd
import paper1_checkpoint5 as cp5


def timing_array_problem(path, relative, count):
    if not isinstance(relative,str) or not (path/relative).is_file():
        return f"Missing timing array: {relative}"
    values=np.load(path/relative,allow_pickle=False)
    if values.shape!=(count,) or not np.isfinite(values).all() or not (values>0).all():
        return f"Invalid timing array: {relative}; expected {count} positive finite observations"
    return None


def audit_artifacts(path):
    checks={}
    for item,name,expected in (("E1","e1_geofno_sweep.csv",24),("E2","e2_fno.csv",7)):
        problems=[]
        file=path/name
        if not file.is_file():
            problems.append(f"Missing {name}")
        else:
            rows=pd.read_csv(file)
            if len(rows)!=expected:
                problems.append(f"Expected {expected} seeded configurations, found {len(rows)}")
            keys=["domain","M","width","modes","seed"]
            if not set(keys).issubset(rows.columns) or rows.duplicated(keys).any():
                problems.append("Missing or duplicate configuration identifiers")
            for _,row in rows.iterrows():
                if row.get("status")!="ok" or row.get("A_repeats")!=3:
                    problems.append("Unsuccessful configuration or missing three cold repetitions")
                    continue
                for key,count in (("raw_offline_file",3),("raw_timing_file",20)):
                    issue=timing_array_problem(path,row.get(key),count)
                    if issue: problems.append(issue)
                model=row.get("model_file")
                if not isinstance(model,str) or not (path/model).is_file():
                    problems.append(f"Missing selected model: {model}")
                cold=row.get("cold_fit_records")
                if not isinstance(cold,str) or not (path/cold).is_file():
                    problems.append(f"Missing cold fit records: {cold}")
                    continue
                repeats=pd.read_csv(path/cold)
                if len(repeats)!=3 or set(repeats.offline_repeat)!={0,1,2}:
                    problems.append(f"Incomplete independent cold records: {cold}")
                for _,record in repeats.iterrows():
                    spec={key:record[key] for key in ("stage","method","domain","M","width","modes","seed","offline_repeat")}
                    for key in ("M","width","modes","seed","offline_repeat"):
                        spec[key]=int(spec[key])
                    identifier=cp5.identifier(spec)
                    for relative in (record["model_file"],f"fields/neural_{identifier}.npz",
                                     f"chunks/{identifier}_test_errors.csv",f"chunks/{identifier}_validation_errors.csv"):
                        if not (path/relative).is_file(): problems.append(f"Missing retained artifact: {relative}")
                    issue=timing_array_problem(path,record.get("raw_timing_file"),20)
                    if issue: problems.append(issue)
                    for label,count in (("test",50),("validation",200)):
                        errors=path/f"chunks/{identifier}_{label}_errors.csv"
                        if errors.is_file():
                            values=pd.read_csv(errors)
                            if len(values)!=count or not np.isfinite(values.rel_l2_error).all():
                                problems.append(f"Incomplete {label} error rows: {errors.name}")
            if item=="E1":
                selected=path/"e1_geofno_selected.csv"
                if not selected.is_file() or len(pd.read_csv(selected))!=3:
                    problems.append("Missing three selected Geo-FNO domain summaries")
        checks[item]=dict(verified=not problems,problems=problems)
    problems=[]
    point=path/"e3_sun_pointload.csv"
    if not point.is_file():
        problems.append("Missing e3_sun_pointload.csv")
    else:
        rows=pd.read_csv(point)
        if rows.groupby("M").size().to_dict()!={64:1000,128:1000}:
            problems.append("Sun point evaluation must retain 1000 sources at both M64 and M128")
    distributed=path/"e3_sun_distributed.csv"
    if not distributed.is_file():
        problems.append("Missing e3_sun_distributed.csv")
    else:
        rows=pd.read_csv(distributed)
        if len(rows)!=2 or set(rows.M)!={64,128} or not rows.status.eq("ok").all():
            problems.append("Sun distributed evaluation must complete both grids")
    for M in (64,128):
        for relative in (f"fields/sun_circle_M{M}_point_corrector.npz",f"fields/sun_circle_M{M}_distributed.npz",
                         f"chunks/sun_distributed_M{M}_errors.csv"):
            if not (path/relative).is_file(): problems.append(f"Missing retained artifact: {relative}")
        for kind in ("point","distributed"):
            issue=timing_array_problem(path,f"timings/sun_{kind}_M{M}.npy",20)
            if issue: problems.append(issue)
    checks["E3.2"]=dict(verified=not problems,problems=problems)
    cp5.write(path/"validation/final_artifact_checks.json",dict(updated=cp5.stamp(),items=checks))
    for item,check in checks.items():
        state=path/"status"/f"{item}.json"
        if not check["verified"] and state.is_file() and cp5.read(state)["status"]=="delivered":
            cp5.set_status(path,item,"partial","Final artifact audit: "+"; ".join(check["problems"][:5]))
    return checks


def table(file, columns):
    if not file.exists():
        return "Not yet available.\n"
    data=pd.read_csv(file)
    keys=[key for key in columns if key in data]
    header="| "+" | ".join(keys)+" |\n|"+"---|"*len(keys)+"\n"
    def value(v):
        if isinstance(v,float): return f"{v:.7g}" if pd.notna(v) else "undefined"
        return str(v).replace("|",";").replace("\n"," ")
    return header+"\n".join("| "+" | ".join(value(v) for v in row)+" |" for row in data[keys].itertuples(index=False,name=None))+"\n"


def finalize(path=None):
    path=cp5.directory(path)
    protocol=cp5.read(path/"protocol.json")
    protocol.update(A_neural="Median of three independent cold same-seed fits per architecture/seed, plus the matching independent seeded label-generation times. The three label records are shared across architectures on a domain/grid, and charged in each model's standalone A.",
                    A_sun="Measured single original full-30000-epoch training wall time, as the E3.2-specific instruction requests; exception to the three-repeat fit protocol disclosed.",
                    neural_stopping="1000 epochs maximum, validation every epoch, patience100, no accuracy-target stop; best-validation checkpoint",
                    separate_seed_study="Validation-selected architecture additionally fitted with two distinct seeds; not the three cold timing repetitions")
    cp5.write(path/"protocol.json",protocol)
    # Preserve the original fit peak when a completed model was reloaded only
    # for inference verification; reloaded inference is not a fresh training.
    for file in (path/"logs/administrative_pause").glob("neural_*.json"):
        original=cp5.read(file)
        if original.get("status")!="ok": continue
        destination=path/"chunks"/file.name
        if destination.exists():
            current=cp5.read(destination)
            current["peak_training_and_validation_gib"]=original["peak_training_and_validation_gib"]
            current["training_memory_origin"]="Original completed cold fit; inference-only recheck does not replace its fit peak"
            cp5.write(destination,current)
        if (path/"e1_geofno_sweep.csv").exists():
            frame=pd.read_csv(path/"e1_geofno_sweep.csv")
            use=frame.model_file.eq(original["model_file"])
            frame.loc[use,"peak_training_and_validation_gib"]=original["peak_training_and_validation_gib"]
            frame.to_csv(path/"e1_geofno_sweep.csv",index=False)
        for cold_file in (path/"cold").glob("neural_*.csv"):
            frame=pd.read_csv(cold_file)
            use=frame.model_file.eq(original["model_file"])
            if use.any():
                frame.loc[use,"peak_training_and_validation_gib"]=original["peak_training_and_validation_gib"]
                frame.to_csv(cold_file,index=False)
    sweep=path/"e1_geofno_sweep.csv"
    if sweep.exists():
        data=pd.read_csv(sweep)
        selected=[]
        for domain in ("circle","square","triangle"):
            lock=path/"config"/f"E1_{domain}_architecture_lock.json"
            if not lock.exists(): continue
            spec=cp5.read(lock)["spec"]
            rows=data[(data.domain==domain)&(data.width==spec["width"])&(data.modes==spec["modes"])&(data.status=="ok")]
            if len(rows)!=3: continue
            primary=rows[rows.seed==spec["seed"]].iloc[0].to_dict()
            selected.append(dict(primary,seeds=rows.seed.astype(int).tolist(),
                                 E_mean_mean=float(rows.E_mean.mean()),E_mean_min=float(rows.E_mean.min()),E_mean_max=float(rows.E_mean.max()),
                                 A_s_median=float(rows.A_s.median()),offline_seed_fits=3,cold_repeats_per_seed=3,
                                 selected_model_files=json.dumps(rows.model_file.tolist()),
                                 selection="architecture locked on first-seed validation only; additional seeds never reselect it"))
        if selected:
            pd.DataFrame(selected).to_csv(path/"e1_geofno_selected.csv",index=False)
    artifact_checks=audit_artifacts(path)
    from verify_paper1_checkpoint5 import run as verify
    verify()
    report=["## Required Learned Comparisons", "",
            "Architectures are selected solely by validation error. The frozen 50 test loads are never used for architecture selection or stopping. "
            "All train/validation/test fields, model state files and logs remain in this run folder. Geo-FNO and plain FNO use FP32, no AMP and no TF32.", "",
            "### E1: Geo-FNO Selected Architectures", "",
            table(path/"e1_geofno_selected.csv",["domain","width","modes","E_mean_mean","E_mean_min","E_mean_max","A_s_median","cold_repeats_per_seed"]),
            "### E2: Plain FNO", "",
            table(path/"e2_fno.csv",["domain","M","width","modes","seed","status","epochs","validation_E_mean","E_mean","E_median","E_max","training_wall_s","data_generation_s","A_s","b_s","storage_MiB"]),
            "### E3: Original Learned Green Function", "",
            table(path/"p2_gates.csv",["example","paper_value","our_value","ratio","pass","gpu_hours"]),
            table(path/"e3_sun_distributed.csv",["M","E_mean","E_median","E_max","A_s","b_s","storage_MiB","diagonal_sensitivity_mean","diagonal_sensitivity_max"]),
            "The E3.2 model is selected by the original author's minimum training loss, not by our best-test gate checkpoint. "
            "The physical scaling includes log(R)/(2*pi). All network-corrector evaluations for distributed loads are online tiled sums shared across the measured 50-load batch; "
            "there is no hidden offline dense corrector matrix. The original log-distance network is undefined at coincident points; "
            "the declared four-direction corrector average and its half-offset sensitivity are retained explicitly. "
            "The Sun offline cost is the measured single full 30,000-epoch gate run, as E3.2 asks, not a fabricated three-training median.", "",
            "## Timing and Selection Protocol", "",
            "Offline costs for E1/E2 are the median of three independent cold seeded fits with separately recorded label-generation costs. "
            "These cost repetitions are different from the three independent fitting seeds used to assess selected-architecture error robustness. "
            "Each model uses up to 1,000 epochs and validation patience 100, with no accuracy-target stop. "
            "Training and validation cover all physical grid points. Geo-FNO latent grids equal the physical M-by-M grids. "
            "The initial micro-batch is 20, reduced only after recorded OOM, with effective batch size maintained by accumulation. "
            "Online times use three warm-ups then 20 synchronized host-to-host batches, with raw arrays, medians and quartiles. "
            "Inference geometry/model storage is reported separately from process peaks and excludes optimizer/training-data tensors.", "",
            "## Complete Local Code Record", "",
            "`lgnn-paper1-local.zip` is the clean LGNN-only method package, including accepted coefficient models, "
            "merged single-convolution cached/uncached evaluation, batched point evaluation and numerical table scripts. "
            "`paper1-all-code-local.zip` is the separate complete private Paper1 source record, including the original Section4 notebook, "
            "all Paper1 checkpoint notebooks/helpers, baseline and upstream source files, the decoded runtime, references and historical result-table inputs. "
            "Baseline models and predicted fields remain in the full result archives listed in the manifests; they are not silently discarded or repeatedly embedded in the code zip. "
            "There are no Git remotes or uploads. No new figures or DOI have been prepared.", ""]
    (path/"report_sections_EN.md").write_text("\n".join(report),encoding="utf-8")
    status=cp5.status(path)
    computed=status[status.item!="E4"]
    complete=bool(computed.status.eq("delivered").all())
    e4=status[status.item=="E4"].iloc[0]
    cp5.write(path/"completion.json",dict(computation_complete=complete,full_checkpoint_complete=complete and e4.status=="delivered",
               E4_status=e4.status,E4_note=e4.reason,updated=cp5.stamp(),
               artifact_audit_verified=all(check["verified"] for check in artifact_checks.values()),
               incomplete_items=status[status.status!="delivered"].to_dict("records")))
    from finalize_paper1_checkpoint5 import snapshot
    snapshot()
    code=path/"code/current_continuation"
    code.mkdir(parents=True,exist_ok=True)
    for file in cp5.ROOT.glob("*paper1*cp5*.py"):
        shutil.copy2(file,code/file.name)
    for name in ("paper1_checkpoint5.py","Paper1_Checkpoint5_20261007.ipynb"):
        shutil.copy2(cp5.ROOT/name,code/name)
    from prepare_paper1_cp5_complete_repository import ALL_CODE, archive
    if ALL_CODE.is_dir():
        shutil.copy2(cp5.ROOT/"Paper1_Checkpoint5_20261007.ipynb",ALL_CODE/"Paper1_Checkpoint5_20261007.ipynb")
        source_manifest=ALL_CODE/"source_manifest.csv"
        if source_manifest.exists():
            sources=pd.read_csv(source_manifest)
            sources.loc[sources.path.eq("Paper1_Checkpoint5_20261007.ipynb"),"sha256"]=cp5.c4.digest(cp5.ROOT/"Paper1_Checkpoint5_20261007.ipynb")
            sources.to_csv(source_manifest,index=False)
        for file in path.glob("*.csv"):
            shutil.copy2(file,ALL_CODE/"record_tables/checkpoint5"/file.name)
        archive(ALL_CODE,path/"paper1-all-code-local.zip")
    # This bundle has its own nonrecursive inventory. The run's full manifest is
    # refreshed by the coordinator after finalization and is not copied stale.
    bundle=path/"Checkpoint5_Report_and_Tables_EN.zip"
    with zipfile.ZipFile(bundle,"w",compression=zipfile.ZIP_DEFLATED) as output:
        inventory=[]
        for file in path.rglob("*"):
            relative=file.relative_to(path)
            if not file.is_file() or file==bundle or file.name in ("file_manifest.csv","progress.json","launcher.json","worker.lock"):
                continue
            include=(len(relative.parts)==1 and file.suffix in (".csv",".json",".md",".txt")) or relative.parts[0] in ("config","timings","code","validation")
            if include and file.suffix not in (".npz",".pt",".pth"):
                output.write(file,relative.as_posix())
                inventory.append(dict(path=relative.as_posix(),bytes=file.stat().st_size,sha256=cp5.c4.digest(file)))
        stream=io.StringIO(newline="")
        writer=csv.DictWriter(stream,fieldnames=("path","bytes","sha256"))
        writer.writeheader()
        writer.writerows(inventory)
        output.writestr("bundle_manifest.csv",stream.getvalue())
    return cp5.read(path/"completion.json")


if __name__=="__main__":
    print(json.dumps(finalize(),indent=2))
