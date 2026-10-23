"""Explicit commands for numerical runs, archive checks and paper mapping."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path
import platform
import sys
from datetime import datetime,timezone

from . import ROOT


def verify():
    manifest=json.loads((ROOT/"provenance/source_manifest.json").read_text(encoding="utf-8"))
    issues=[]
    for row in manifest:
        path=ROOT/row["file"]
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=row["sha256"]:
            issues.append(row["file"])
    release=ROOT/'provenance/release_manifest.json'
    if release.exists():
        for row in json.loads(release.read_text(encoding='utf-8')):
            file=ROOT/row['file']
            if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=row['sha256']:
                issues.append(row['file'])
    for path in ROOT.rglob("*.py"):
        if not set(path.relative_to(ROOT).parts)&{"external","outputs","runs",".venv"}:
            ast.parse(path.read_text(encoding="utf-8"),filename=str(path))
    if issues:
        raise RuntimeError(f"Source/data integrity mismatch: {issues}")
    return dict(passed=True,checked_sources_and_data=len(manifest),scope="Integrity and syntax, not a fresh all-table numerical reproduction")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("list")
    sub.add_parser("verify")
    sub.add_parser("doctor")
    run=sub.add_parser("run")
    run.add_argument("case")
    run.add_argument("--domain",default="square",choices=("circle","square","triangle","heptagon","bracket","engine_bracket","flower"))
    run.add_argument("--q",type=int)
    run.add_argument("--K",type=int)
    run.add_argument("--M",type=int)
    run.add_argument("--eval-M",dest='eval_M',type=int,help='B2c receiver grid; M is its solve mesh')
    run.add_argument("--grids",type=int,nargs="+")
    run.add_argument("--grid3d",type=int,nargs=3)
    run.add_argument("--count",type=int)
    run.add_argument("--Ns",type=int)
    run.add_argument("--eta",type=float)
    run.add_argument("--mode",default="both")
    run.add_argument("--method",default="Geo-FNO")
    run.add_argument("--field",default="H1")
    run.add_argument("--role",default="accurate",choices=("accurate","cheap"))
    run.add_argument("--seed",type=int)
    run.add_argument("--output",type=Path)
    run.add_argument("--refit",action="store_true")
    run.add_argument("--allow-training",action="store_true")
    run.add_argument("--all",action="store_true")
    run.add_argument("--save-fields",action="store_true")
    args=parser.parse_args()
    if args.command=="list":
        print((ROOT/"docs/PAPER_MAP.md").read_text(encoding="utf-8"))
    elif args.command=="verify":
        print(json.dumps(verify(),indent=2))
    elif args.command=="doctor":
        import torch
        import numpy,scipy
        print(json.dumps(dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,
            numpy=numpy.__version__,scipy=scipy.__version__,CUDA=torch.cuda.is_available(),
            GPU=torch.cuda.get_device_name() if torch.cuda.is_available() else None),indent=2))
    else:
        from .cases import HANDLERS,save_json
        if args.case not in HANDLERS:
            parser.error(f"Unknown recipe {args.case}; choices: {', '.join(HANDLERS)}")
        out=Path(args.output or ROOT/"outputs"/f"{args.case}_{args.domain}_{datetime.now().strftime('%Y%m%d_%H%M%S')}").resolve()
        out.mkdir(parents=True,exist_ok=True)
        save_json(out/"invocation.json",dict(args=vars(args),recorded_utc=datetime.now(timezone.utc).isoformat(),
            fresh_computation=True,accepted_inputs_modified=False))
        try:
            result=HANDLERS[args.case](args,out)
        except Exception as error:
            save_json(out/'failure.json',dict(status='failed',type=type(error).__name__,message=str(error)))
            raise
        save_json(out/"summary.json",result)
        print(json.dumps(dict(output=str(out),summary=result),indent=2,default=str))

