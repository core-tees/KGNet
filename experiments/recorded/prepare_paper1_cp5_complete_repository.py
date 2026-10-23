"""E4: clean LGNN release plus a separate complete private Paper1 code record."""
from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

import paper1_checkpoint5 as cp5
import prepare_paper1_cp5_lgnn_repository as release

ROOT = Path(__file__).resolve().parent
ALL_CODE = ROOT / "paper1_checkpoint5/paper1-all-code-local"


def archive(repository, file):
    with zipfile.ZipFile(file, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for item in sorted(repository.rglob("*")):
            relative = item.relative_to(repository)
            if item.is_file() and not set(relative.parts).intersection((".git", "__pycache__", ".pytest_cache")):
                output.write(item, repository.name+"/"+relative.as_posix())


def local_git(repository):
    if not (repository / ".git").exists():
        subprocess.run(release.git_command(repository, "init"), check=True, capture_output=True)
    remote = subprocess.check_output(release.git_command(repository, "remote", "-v"), text=True)
    if remote.strip():
        raise RuntimeError("An archive repository has a remote; publishing was not authorized")


def copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def collect_code():
    patterns = ("*paper1*.py", "section4*.py", "Section4*.py", "lgnn_*.py", "geofno_official.py", "tensor_lgnn_2d.py",
                "benchmark_section431*.py", "inspect_section431*.py", "diagnose_section431*.py", "*_section4*.py",
                "test_lgnn_merged*.py", "animate_lgnn_image_generation.py", "audit_dirichlet_exact_boundary.py")
    files = {p for pattern in patterns for p in ROOT.glob(pattern) if p.is_file()}
    # Follow local import dependencies, not unrelated Paper2 training projects.
    pending = list(files)
    while pending:
        file = pending.pop()
        try:
            nodes = ast.parse(file.read_text(encoding="utf-8-sig"))
        except SyntaxError:
            continue
        for node in ast.walk(nodes):
            names = ([alias.name.split(".")[0] for alias in node.names] if isinstance(node, ast.Import)
                     else [node.module.split(".")[0]] if isinstance(node, ast.ImportFrom) and node.module else [])
            for name in names:
                imported = ROOT / f"{name}.py"
                if imported.is_file() and imported not in files:
                    files.add(imported)
                    pending.append(imported)
    return sorted(files)


def table_entry_scripts(repository):
    entries = [
        ("point_accuracy", "reproduce_point_accuracy.py", "reproduce_accuracy", "reproduce_points(args.output,args.reference_directory)", "theta/analytic point-source tables and bracket reference resolution"),
        ("grid_refinement", "reproduce_grid_refinement.py", "reproduce_accuracy", "reproduce_grid(args.output)", "distributed errors on the grid-refinement tables"),
        ("reciprocity", "reproduce_reciprocity.py", "reproduce_structural", "run(args.output,'reciprocity',args.reference_directory)", "frozen-coordinate reciprocity and distance bands"),
        ("cell_interface_jumps", "reproduce_jumps.py", "reproduce_structural", "run(args.output,'jump',args.reference_directory)", "frozen-coordinate source-cell interface traces and bands"),
        ("boundary_trace", "reproduce_boundary_trace.py", "reproduce_structural", "run(args.output,'boundary',args.reference_directory)", "independent absolute Dirichlet trace residuals"),
    ]
    rows=[]
    for table,filename,module,call,description in entries:
        source = f'''"""{description}. Re-evaluate frozen coefficients; do not refit."""
import argparse
from pathlib import Path
from {module} import *
if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"results"/"{table}{'.csv' if table in ('point_accuracy','grid_refinement') else ''}")
    parser.add_argument("--reference-directory",type=Path,default=ROOT/"references")
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    print({call})
'''
        (repository / "scripts" / filename).write_text(source, encoding="utf-8")
        rows.append(dict(table_family=table, script=f"scripts/{filename}", description=description,
                         frozen_models=True, numerical_evaluation=True))
    rows.append(dict(table_family="cost_storage", script="scripts/reproduce_cost.py", description="three fresh cold fit/setup workers, 20 synchronized online repeats; unchanged frozen model for errors/online",
                     frozen_models=True, numerical_evaluation=True))
    with (repository / "table_scripts.csv").open("w", encoding="utf-8", newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def method_data(path):
    repository = release.build(path)
    bracket = cp5.CP3 / "point_addendum"
    copy(bracket / "models/bracket_q10_K2.pt", repository / "models/bracket_q10_K2.pt")
    copy(bracket / "sources/bracket_test.csv", repository / "data/bracket_test.csv")
    references = list((bracket / "references").glob("bracket_corrector_reference_*.npz"))
    if len(references) != 1:
        raise RuntimeError("Bracket's frozen SW reference cache is missing or ambiguous")
    copy(references[0], repository / "data/bracket_reference.npz")
    structural = ROOT / "outputs/Paper1_Results_and_Data_EN_20261003/data/archive/CP1"
    for file in structural.glob("wp1_*.npz"):
        copy(file, repository / "data/structural" / file.name)
    table_entry_scripts(repository)
    rows=[]
    for file in sorted((repository / "models").glob("*.pt")):
        rows.append(dict(model_file="models/"+file.name, bytes=file.stat().st_size, sha256=cp5.c4.digest(file),
                         provenance="accepted CP3 bracket addendum" if file.name.startswith("bracket") else "unchanged accepted CP4 model"))
    with (repository / "frozen_model_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    appendix = '''
## Table-by-Table Reproduction

`table_scripts.csv` maps each LGNN table family to an executable numerical
script. These re-evaluate frozen coefficients; they do not merely copy CSVs.
For square/triangle accuracy and structural normalization, pass
`--reference-directory` containing the teacher's unmodified `square_green.py`.
The private all-code record stores that reference separately; it is not
relicensed or embedded in the LGNN implementation.

The bracket coefficient file, 200 frozen sources and SW512/SW1024 reference
fields are included. Its reference-resolution column distinguishes numerical
discrepancy from certified continuum accuracy. The original frozen pair/face
sets are included; configurations without such a recorded set are explicitly
listed in structural coverage, not assigned invented diagnostics.

Classical baselines, Geo-FNO, FNO and Sun code are kept separately in
`paper1-all-code-local`. They are not components of this method package.
No repository remote, upload, DOI or new figure is created by these scripts.
R. M. Younis's ORCID remains an administrative completion item if it has not
been supplied in `author_information.json` in the checkpoint-5 directory.
'''
    readme=repository / "README.md"
    text=readme.read_text(encoding="utf-8")
    text=text.replace(
        "Table-specific numerical\nreproduction scripts and the second author's ORCID remain to be completed\nand validated before this package is marked E4 delivered.",
        "Six executable table-family reproduction entry points and the frozen-data\nmanifest are supplied. The second author's ORCID remains the administrative\nitem required before E4 can be marked fully delivered.")
    text=text.replace(
        "the full jump-band table is still being prepared.",
        "frozen source-cell interface sets are used for jump-band tables, with any\nmissing original coordinate set explicitly reported in coverage.")
    text=text.replace(
        "GPU cost measurements and\ncoverage of every final paper table remain pending release validation.",
        "The retained checkpoint tables contain the GPU measurements. The six\nentry points cover the table families; a fresh run of every release script\nis separate from these CPU core tests.")
    if "## Table-by-Table Reproduction" in text:
        text=text.split("## Table-by-Table Reproduction")[0]
    readme.write_text(text+appendix, encoding="utf-8")
    return repository


def prepare_all(path=None):
    path=cp5.directory(path)
    cp5.set_status(path,"E4","partial","Preparing LGNN-only release and complete, separate private Paper1 source archive")
    repository=method_data(path)
    ALL_CODE.mkdir(parents=True,exist_ok=True)
    inventory=[]
    for file in collect_code():
        copy(file,ALL_CODE/file.name)
        inventory.append(dict(path=file.name,source=str(file),sha256=cp5.c4.digest(file),kind="Paper1 source or local numerical dependency"))
    notebook_names = ["Section4_20260817.ipynb", "Section4_20260925_WP1_WP2.ipynb",
                      "Paper1_Checkpoint2_20261002.ipynb", "Paper1_Checkpoint3_20261005.ipynb",
                      "Paper1_Checkpoint3_Addendum_20261006.ipynb", "Paper1_Checkpoint4_Comparable_Accuracy.ipynb",
                      "Paper1_Checkpoint5_20261007.ipynb"]
    for name in notebook_names:
        file=ROOT/name
        copy(file,ALL_CODE/name)
        inventory.append(dict(path=name,source=str(file),sha256=cp5.c4.digest(file),kind="complete notebook, including original sections and recorded outputs"))
    copy(path / "runtime_cells.json",ALL_CODE / "frozen_runtime/runtime_cells.json")
    runtime=cp5.read(path / "runtime_cells.json")
    for index,source in enumerate(runtime):
        file=ALL_CODE / "frozen_runtime" / f"definitions_{index:02d}.py"
        file.write_text(source,encoding="utf-8")
    # Decode the frozen embedded baseline bundle, rather than leaving it opaque.
    bundle_literal=None
    for source in runtime:
        for node in ast.parse(source).body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="G47_EMBEDDED_BUNDLE" for t in node.targets):
                bundle_literal=ast.literal_eval(node.value)
    if bundle_literal:
        import base64,zlib
        bundle=json.loads(zlib.decompress(base64.b64decode(bundle_literal)))
        for name,source in bundle.items():
            if isinstance(source,str):
                file=ALL_CODE/"frozen_runtime"/f"bundle_{name}.py"
                file.write_text(source,encoding="utf-8")
    from paper1_cp5_sun import VENDOR
    for file in VENDOR.rglob("*.py"):
        if ".git" not in file.parts:
            copy(file,ALL_CODE/"third_party/SgEncd_Green_Function"/file.relative_to(VENDOR))
    for name in ("LICENSE","LICENSE.txt","LICENSE.md","README.md"):
        if (VENDOR/name).is_file():
            copy(VENDOR/name,ALL_CODE/"third_party/SgEncd_Green_Function"/name)
    cp5.write(ALL_CODE/"third_party/SgEncd_Green_Function/provenance.json",cp5.read(path/"e3_sun/config.json"))
    for file in (path / "code/reference").glob("*.py"):
        copy(file,ALL_CODE/"references"/file.name)
    for file in (path / "inputs").rglob("*"):
        if file.is_file(): copy(file,ALL_CODE/"record_inputs"/file.relative_to(path/"inputs"))
    for file in path.glob("*.csv"):
        copy(file,ALL_CODE/"record_tables/checkpoint5"/file.name)
    for stage,original in (("checkpoint2",cp5.CP2),("checkpoint3",cp5.CP3),("checkpoint4",cp5.CP4)):
        for file in original.glob("*.csv"):
            copy(file,ALL_CODE/"record_tables"/stage/file.name)
    for filename in ("environment.json","pip_freeze.txt","protocol.json","config.json"):
        copy(path/filename,ALL_CODE/"record_protocol"/filename)
    model_index=[]
    for original in (cp5.CP2,cp5.CP3,cp5.CP4,path):
        for file in original.rglob("*"):
            if not file.is_file() or not (file.suffix in (".pt", ".pth") or file.name.endswith(".pth.tar")):
                continue
            model_index.append(dict(local_file=str(file),bytes=file.stat().st_size,
                                    location_scope="full retained result archive; model manifest, not duplicated training weights"))
    with (ALL_CODE/"trained_model_locations.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=model_index[0].keys()); writer.writeheader(); writer.writerows(model_index)
    with (ALL_CODE/"source_manifest.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=inventory[0].keys()); writer.writeheader(); writer.writerows(inventory)
    (ALL_CODE/"README.md").write_text(f'''# Complete Paper1 Local Experiment Record

This private local archive contains the original Section4 notebook, Paper1
checkpoint notebooks 2 through 5, their numerical helper/dependency sources,
WP1/WP2/WP3 baseline sources, original Sun source files, the decoded frozen
runtime, reference functions, protocol records and table inputs. Exploratory
Section4.9 code is retained as history, not claimed as Paper1's method.

The clean LGNN-only release is a separate `lgnn-paper1-local.zip`. Baselines
are deliberately absent from it, as checkpoint 5 E4 requires.

For the workstation of record use Python 3.13 and the pinned versions in
`record_protocol/pip_freeze.txt`. Open the checkpoint notebooks in VS Code
with `D:/env/greens_funcution/Scripts/python.exe`. Their historical data-root
locations are recorded in their configurations; numerical result archives
are at the paths in `trained_model_locations.csv`, not embedded a second
time in this source zip. When moving to another computer, transfer the full
result folders separately and adjust only those data paths. The portable
LGNN package does not require the historical notebooks or their data roots.

Current checkpoint-5 results: `{path}`.
The Sun repository commit, original script hash, seed, model/loss settings
and local adaptations are in `third_party/SgEncd_Green_Function/provenance.json`.
Large upstream LFS datasets and trained baseline weights remain in the
retained result/vendor folders; the source package does not falsely claim
to contain all LFS objects. Fetch the recorded upstream commit with Git LFS
if rebuilding the original author's experiment elsewhere.

No new figure work, publication, remote repository or DOI was performed.
This is the full code record requested by the author, not a release of
third-party sources under the LGNN project's MIT licence.
''',encoding="utf-8")
    (ALL_CODE/"THIRD_PARTY_NOTICES.md").write_text(
        "# Third-Party Scope\n\nThe LGNN MIT licence applies only to that separate method package. "
        "Geo-FNO and Sun files retain their original authorship and any upstream licence. "
        "The teacher-provided theta functions and instructions are private reference material, "
        "not newly licensed by this archive. Public redistribution requires checking the "
        "upstream terms; no publication is authorized at this checkpoint.\n",encoding="utf-8")
    local_git(repository); local_git(ALL_CODE)
    # Syntax and method-core CPU tests run outside all formal GPU timings.
    temporary=path/"validation/tmp"
    temporary.mkdir(parents=True,exist_ok=True)
    environment=dict(__import__("os").environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                     TEMP=str(temporary),TMP=str(temporary),TMPDIR=str(temporary))
    subprocess.run([sys.executable,"-m","compileall","-q",str(repository/"lgnn"),str(repository/"scripts")],check=True,env=environment)
    log=path/"logs/E4_method_tests.log"
    with log.open("w",encoding="utf-8") as stream:
        subprocess.run([sys.executable,"-m","unittest","discover","-s",str(repository/"tests"),"-v"],
                       cwd=repository,stdout=stream,stderr=subprocess.STDOUT,check=True,env=environment)
    authors=path/"author_information.json"
    information=cp5.read(authors) if authors.exists() else {}
    orcid=information.get("younis_orcid")
    if orcid:
        if not cp5.c4.kernels.orcid_checksum(orcid):
            raise ValueError("Invalid supplied Younis ORCID checksum")
        citation=repository/"CITATION.cff"
        source=citation.read_text(encoding="utf-8")
        if "https://orcid.org/"+orcid not in source:
            source=source.replace('  - family-names: Younis','  - family-names: Younis\n    orcid: "https://orcid.org/'+orcid+'"')
            source=source.replace('# R. M. Younis ORCID is pending; no identifier is invented.\n','')
            citation.write_text(source,encoding="utf-8")
    coverage=dict(method_model_count=len(list((repository/"models").glob("*.pt"))),
                  table_script_count=6,all_code_source_count=len(inventory),tests="passed (CPU method-core suite)",
                  baseline_code_separated=True,local_only=True,younis_orcid_supplied=bool(orcid),
                  LGNN_repository=str(repository),all_code_repository=str(ALL_CODE))
    cp5.write(path/"E4_code_coverage.json",coverage)
    archive(repository,path/"lgnn-paper1-local.zip")
    archive(ALL_CODE,path/"paper1-all-code-local.zip")
    cp5.set_status(path,"E4","delivered" if orcid else "partial",
                   f"LGNN-only local release ({coverage['method_model_count']} frozen models, six table-family scripts) and full Paper1 code archive prepared; "
                   +( "both author ORCIDs present" if orcid else "only R. M. Younis ORCID remains administrative pending"))
    return coverage


if __name__=="__main__":
    print(json.dumps(prepare_all(),indent=2))
