"""Extract an LGNN-only dependency closure; never bundle baseline code blobs."""
from __future__ import annotations

import ast
import builtins
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import symtable
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "paper1_checkpoint5/lgnn-paper1"


def git_command(repository, *arguments):
    repository = Path(repository).resolve()
    if not repository.is_relative_to(ROOT.resolve()):
        raise RuntimeError("Repository access must stay inside this workspace")
    return ["git", "-c", f"safe.directory={repository.as_posix()}",
            "-C", str(repository), *arguments]


def bindings(node):
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return [a.asname or (a.name.split(".")[0] if isinstance(node, ast.Import) else a.name) for a in node.names]
    if isinstance(node, ast.Assign):
        return [child.id for target in node.targets for child in ast.walk(target) if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)]
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return [node.target.id]
    return []


def dependencies(node):
    code = ast.unparse(node)
    table = symtable.symtable(code, "lg_nn", "exec")
    names = set()
    def visit(child):
        for symbol in child.get_symbols():
            if symbol.is_referenced() and symbol.is_global():
                names.add(symbol.get_name())
        for nested in child.get_children():
            visit(nested)
    visit(table)
    return names - set(bindings(node)) - set(dir(builtins))


def build(path):
    path = Path(path)
    module = REPO / "lgnn"
    module.mkdir(parents=True, exist_ok=True)
    sources = json.loads((path / "runtime_cells.json").read_text(encoding="utf-8"))
    nodes = [node for source in sources for node in ast.parse(source).body]
    candidates = {}
    for index, node in enumerate(nodes):
        for name in bindings(node):
            candidates[name] = (index, node)
    roots = {"DOMAINS", "LGNNModel2D", "train_lgnn_cellwise_gpu", "build_merged_image_fft_plan", "apply_merged_image_fft_batch",
             "lattice_metadata_qK", "phi_laplace_torch", "cell_centered_grid", "_sample_mms_parameters", "_evaluate_mms_family", "g47_random_sources",
             "S_STAR", "GPU_BLOCK_RCOND", "BOUNDARY_POINTS", "SEED", "SECTION45_GAUSSIAN_MAX"}
    # Solver settings looked up dynamically in globals() still belong in the release.
    roots.update(name for name in candidates if name.startswith(("BOX_MFS_", "GPU_", "LGNN_")))
    pending, selected, unresolved = list(roots), {}, set()
    while pending:
        name = pending.pop()
        if name in selected or name in unresolved:
            continue
        if name not in candidates:
            unresolved.add(name)
            continue
        index, node = candidates[name]
        selected[name] = (index, node)
        pending.extend(dependencies(node)-selected.keys())
    allowed_runtime_names = {"__file__", "__name__"}
    missing = unresolved-allowed_runtime_names
    if missing:
        raise RuntimeError(f"Unresolved release dependencies (not silently stubbed): {sorted(missing)}")
    unique = {index:node for index,node in selected.values()}
    forbidden = [name for name in selected if name.startswith(("g47_mfs_", "g47_b2_", "_geofno", "OfficialGeo", "G47_EMBEDDED_BUNDLE"))]
    if forbidden:
        raise RuntimeError(f"Baseline contamination in release dependency closure: {forbidden}")
    header = "\"\"\"LGNN numerical definitions mechanically extracted from the accepted frozen runtime.\"\"\"\n"
    header += "from __future__ import annotations\n"
    header += "import os\nfor _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ.setdefault(_key,'8')\n"
    imports = [unique[index] for index in sorted(unique) if isinstance(unique[index], (ast.Import, ast.ImportFrom))]
    definitions = [unique[index] for index in sorted(unique) if not isinstance(unique[index], (ast.Import, ast.ImportFrom))]
    code = header+"\n\n".join(ast.unparse(node) for node in imports+definitions)+"\n"
    code += "\nBOUNDARY_POINTS = 2000\nS_STAR = 'box_mfs_svd_arnoldi'\ntorch.set_default_dtype(torch.float64)\ntorch.backends.cuda.matmul.allow_tf32 = False\ntorch.backends.cudnn.allow_tf32 = False\n"
    (module / "core.py").write_text(code, encoding="utf-8")
    shutil.copy2(ROOT / "paper1_cp4_kernels.py", module / "execution.py")
    (REPO / "models").mkdir(exist_ok=True)
    for file in (path / "models").glob("*_q*_K*.pt"):
        shutil.copy2(file, REPO / "models" / file.name)
    (REPO / "data").mkdir(exist_ok=True)
    for file in (path / "inputs/cp1").glob("loads_*.json"):
        shutil.copy2(file, REPO / "data" / file.name)
    for file in (path / "sources").glob("*_test.csv"):
        shutil.copy2(file, REPO / "data" / file.name)
    versions = [f"{name}=={importlib.metadata.version(name)}" for name in ("numpy", "scipy", "pandas", "matplotlib", "psutil")]
    versions.append("torch==2.8.0")
    (REPO / "requirements.txt").write_text("\n".join(versions)+"\n", encoding="utf-8")
    provenance = dict(runtime_sha256=__import__("paper1_checkpoint4").digest(path / "runtime_cells.json"),
                      selected_definitions=sorted(selected), baseline_definitions_excluded=True, model_count=len(list((REPO / "models").glob("*.pt"))),
                      status="method-and-frozen-data preparation; table reproduction scripts still under validation")
    (REPO / "extraction_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    if not (REPO / ".git").exists():
        subprocess.run(git_command(REPO, "init"), check=True)
    remote = subprocess.check_output(git_command(REPO, "remote", "-v"), text=True)
    if remote.strip():
        raise RuntimeError("Local release unexpectedly has a remote; no upload permitted")
    archive = path / "lgnn-paper1-local.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for file in REPO.rglob("*"):
            relative = file.relative_to(REPO)
            if file.is_file() and ".git" not in relative.parts and "__pycache__" not in relative.parts:
                output.write(file, "lgnn-paper1/"+relative.as_posix())
    print(REPO)
    print(archive)
    return REPO


if __name__ == "__main__":
    import paper1_checkpoint5 as cp5
    build(cp5.directory())
