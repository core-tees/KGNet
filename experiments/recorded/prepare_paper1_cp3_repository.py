"""Prepare local CSV-only figure/table entry points; do not publish anything."""
from pathlib import Path
import ast
import json
import shutil
import pandas as pd
import paper1_checkpoint3 as cp3


LICENSE = """MIT License

Copyright (c) 2026 Zexuan Xu and R. M. Younis

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def prepare(root):
    root = Path(root)
    archive = cp3.ROOT/'outputs/Paper1_Results_and_Data_EN_20261003'
    code = root/'replot'
    code.mkdir(exist_ok=True)
    shutil.copy2(cp3.ROOT/'plot_paper1_figures.py', code/'plot_paper1_figures.py')
    copied = []
    for row in cp3.read(root/'accepted_records.json'):
        prefix = f"methodLGNN_domain{row['domain']}_q{int(row['q'])}_K{int(row['K'])}_M{int(row['M'])}_v2_r"
        for repeat in range(3):
            source = cp3.CP2/'cold'/f'{prefix}{repeat}.json'
            target = root/'inputs/accepted/cold'/source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_file():
                shutil.copy2(source, target)
            elif not target.is_file():
                raise FileNotFoundError(f'Accepted cold-process record is not retained: {source}')
    for source in (archive/'data/figures').glob('*.csv'):
        target = root/'data/figures'/source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append(str(target.relative_to(root)))
    extra = (
        'data/current/WP1/cost_curves.csv',
        'data/archive/CP1/wp1_kelvin_table2.csv',
    )
    for relative in extra:
        target = root/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(archive/relative, target)
        copied.append(relative)
    for source in (archive/'figures/current').glob('*'):
        if source.is_file():
            target = root/'figures/accepted'/source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    for source in archive.glob('summary_*.csv'):
        target = root/'data/accepted_CP2'/source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append(str(target.relative_to(root)))
    mapping = []
    for identifier, function, inputs in (
        ('F1', 'f1', 'data/figures/F1_sources.csv; data/figures/F1_bands.csv'),
        ('F2', 'f2', 'data/figures/F2_sources.csv; data/figures/F2_bands.csv'),
        ('F3', 'f3', 'data/figures/F3_plot.csv'),
        ('F5', 'f5_candidate', 'data/archive/CP1/wp1_kelvin_table2.csv; reports/paper1_cp3_figures_F5_companion_q1K2.csv'),
        ('P1', 'wp1_cost', 'data/current/WP1/cost_curves.csv'),
    ):
        source = f'''"""CSV-only regeneration of {identifier}; no model loading or fitting."""
from pathlib import Path
from plot_paper1_figures import style, {function}

if __name__ == "__main__":
    style()
    {function}(Path(__file__).resolve().parents[1])
'''
        ast.parse(source)
        path = code/f'figure_{identifier}.py'
        path.write_text(source, encoding='utf-8')
        mapping.append(dict(item=identifier, script=str(path.relative_to(root)), inputs=inputs,
                            status='accepted data and images retained'))
    source = '''"""CSV-only F4 regeneration from the completed checkpoint3 delivery."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from plot_paper1_checkpoint3 import plot

if __name__ == "__main__":
    plot(ROOT)
'''
    (code/'figure_F4.py').write_text(source, encoding='utf-8')
    mapping.append(dict(item='F4', script='replot/figure_F4.py',
                        inputs='wp2c.csv; inputs/accepted/wp2_versioned.csv',
                        status='new merged-backend measurements'))
    for identifier, filename in (
        ('LGNN_error_cost', 'wp2c.csv'),
        ('backend_pairs', 'wp2c_backend_pairs.csv'),
        ('training', 'training_protocol.csv'),
        ('B1_locked_configuration', 'B1_locked_configurations.csv'),
        ('Dirichlet_diagnosis', 'dirichlet_diagnosis/dirichlet_decomposition.csv'),
        ('Dirichlet_repair', 'dirichlet_repair/boundary_repair_summary.csv'),
    ):
        source = f'''"""Read deposited measurements; do not run a numerical solver."""
from pathlib import Path
import pandas as pd

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(pd.read_csv(root / "{filename}").to_string(index=False))
'''
        path = code/f'table_{identifier}.py'
        ast.parse(source)
        path.write_text(source, encoding='utf-8')
        mapping.append(dict(item=f'Table: {identifier}', script=str(path.relative_to(root)),
                            inputs=filename, status='deposited CSV'))
    for filename in sorted((root/'data/accepted_CP2').glob('*.csv')):
        identifier = filename.stem
        relative = str(filename.relative_to(root)).replace('\\', '/')
        source = f'''"""Read the unchanged, accepted checkpoint2 table."""
from pathlib import Path
import pandas as pd

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(pd.read_csv(root / "{relative}").to_string(index=False))
'''
        path = code/f'table_{identifier}.py'
        ast.parse(source)
        path.write_text(source, encoding='utf-8')
        mapping.append(dict(item=f'Table: {identifier}', script=str(path.relative_to(root)),
                            inputs=relative, status='accepted CP2 measurement, unchanged'))
    mapping.extend((dict(item='F6', script='not re-exported', inputs='reports/paper1_cp3_figures_F6_source_map.csv',
                         status='native source projects mapped; Origin export unavailable'),
                    dict(item='Figure16', script='reports/source_excerpts/section46_current.py',
                         inputs='original image and plotting source',
                         status='unchanged-data re-export requires saved field arrays')))
    pd.DataFrame(mapping).to_csv(root/'figure_table_script_map.csv', index=False)
    (root/'LICENSE').write_text(LICENSE, encoding='utf-8')
    (root/'THIRD_PARTY_NOTICES.md').write_text('''# Third-party provenance

The bundled Geo-FNO compatibility module retains its original source and MIT
copyright notice: Zongyi Li (2022), official commit
d499bde15104f4ac34db6eaf57d3528a101e4ef6. It is included because the frozen
definition cells import it; no Geo-FNO model is trained in checkpoint3.
PyTorch, NumPy, SciPy, pandas and matplotlib remain separately installed
dependencies under their respective licenses. No Geo-FNO checkpoint weights
are included. The local license file follows the checkpoint instructions;
publication and author/account confirmations remain the authors' actions.
''', encoding='utf-8')
    (code/'README.md').write_text('''# Figure and table entry points

Each figure/table has a separate script listed in ../figure_table_script_map.csv.
Run any of these with Python. They read deposited CSVs only and do not fit models,
load numerical checkpoints, train Geo-FNO, or use a GPU. New plots go to
figures/current or figures; the originally accepted images remain unchanged in
figures/accepted. F6 and Figure16 remain documented native-source export tasks.

The numerical notebook and frozen numerical workers are in the parent folder.
The 50 loads, fitted coefficients, configuration, seeds, timing arrays, package
versions and hash manifest are deposited there. The archive can be reviewed
without opening the original workstation's D: drive. External provenance paths
in configuration files identify historical sources, not required plotting inputs.
''', encoding='utf-8')
    (root/'accepted_plot_data_manifest.json').write_text(json.dumps(copied, indent=2), encoding='utf-8')


if __name__ == '__main__':
    prepare(Path(cp3.read(cp3.LATEST)['directory']))
