import os
import gc
import time
import math
import itertools
import warnings
from dataclasses import dataclass
from pathlib import Path
import numpy as np
try:
    from scipy.linalg import qr, lstsq, svd
    from scipy.sparse import coo_matrix, lil_matrix
    from scipy.sparse.linalg import spsolve
except Exception:
    qr = None
    lstsq = None
    svd = None
    coo_matrix = None
    lil_matrix = None
    spsolve = None
try:
    import pyamg
except Exception:
    pyamg = None
SEED = 2026
try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None
import torch
DTYPE = torch.float64
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if DEVICE.type != 'cuda':
    warnings.warn('CUDA is not available; the notebook will run with torch on CPU.')

def torch_device():
    return DEVICE

def tpack(x, device=None, dtype=torch.float64):
    device = DEVICE if device is None else device
    if torch.is_tensor(x):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(x, device=device, dtype=dtype)

def npack(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)
try:
    import pandas as pd
except Exception:
    from contextlib import nullcontext

    class _MiniSeries:

        def __init__(self, data):
            self.data = np.asarray(data, dtype=object)

        def __array__(self, dtype=None):
            return np.asarray(self.data, dtype=dtype)

        def __iter__(self):
            return iter(self.data)

        def __len__(self):
            return len(self.data)

        def __eq__(self, other):
            return self.data == other

        def __ge__(self, other):
            return self.data >= other

        def __le__(self, other):
            return self.data <= other

        def __gt__(self, other):
            return self.data > other

        def __lt__(self, other):
            return self.data < other

        def max(self):
            vals = [v for v in self.data if v is not None and (not (isinstance(v, float) and np.isnan(v)))]
            return max(vals) if vals else np.nan

        @property
        def iloc(self):
            return self

        def __getitem__(self, idx):
            return self.data[idx]

    class _MiniRow(dict):

        def to_dict(self):
            return dict(self)

    class _MiniILoc:

        def __init__(self, frame):
            self.frame = frame

        def __getitem__(self, idx):
            if isinstance(idx, slice):
                return _MiniDataFrame(self.frame.rows[idx])
            return _MiniRow(self.frame.rows[idx])

    class _MiniPivot:

        def __init__(self, matrix, row_values, col_values):
            self.matrix = matrix
            self.row_values = row_values
            self.col_values = col_values

        def reindex(self, index=None, columns=None):
            index = self.row_values if index is None else list(index)
            columns = self.col_values if columns is None else list(columns)
            out = np.full((len(index), len(columns)), np.nan)
            row_map = {v: i for i, v in enumerate(self.row_values)}
            col_map = {v: j for j, v in enumerate(self.col_values)}
            for i, rv in enumerate(index):
                for j, cv in enumerate(columns):
                    if rv in row_map and cv in col_map:
                        out[i, j] = self.matrix[row_map[rv], col_map[cv]]
            return _MiniPivot(out, index, columns)

        @property
        def values(self):
            return self.matrix

    class _MiniDataFrame:

        def __init__(self, rows=None):
            self.rows = list(rows or [])

        def __len__(self):
            return len(self.rows)

        @property
        def empty(self):
            return len(self.rows) == 0

        @property
        def iloc(self):
            return _MiniILoc(self)

        def __getitem__(self, key):
            if isinstance(key, str):
                return _MiniSeries([r.get(key, np.nan) for r in self.rows])
            mask = np.asarray(key, dtype=bool)
            return _MiniDataFrame([r for r, keep in zip(self.rows, mask) if keep])

        def head(self, n):
            return _MiniDataFrame(self.rows[:n])

        def copy(self):
            return _MiniDataFrame([dict(r) for r in self.rows])

        def iterrows(self):
            for i, r in enumerate(self.rows):
                yield (i, _MiniRow(r))

        def groupby(self, key):
            vals = []
            seen = set()
            for r in self.rows:
                v = r.get(key)
                if v not in seen:
                    vals.append(v)
                    seen.add(v)
            for v in vals:
                yield (v, _MiniDataFrame([r for r in self.rows if r.get(key) == v]))

        def sort_values(self, keys):
            if isinstance(keys, str):
                keys = [keys]
            return _MiniDataFrame(sorted(self.rows, key=lambda r: tuple((r.get(k, np.inf) for k in keys))))

        def pivot(self, index, columns, values):
            row_values = sorted({r[index] for r in self.rows})
            col_values = sorted({r[columns] for r in self.rows})
            matrix = np.full((len(row_values), len(col_values)), np.nan)
            row_map = {v: i for i, v in enumerate(row_values)}
            col_map = {v: j for j, v in enumerate(col_values)}
            for r in self.rows:
                matrix[row_map[r[index]], col_map[r[columns]]] = r.get(values, np.nan)
            return _MiniPivot(matrix, row_values, col_values)

        def to_csv(self, path, index=False):
            keys = []
            for r in self.rows:
                for k in r:
                    if k not in keys:
                        keys.append(k)
            with open(path, 'w', encoding='utf-8') as f:
                f.write(','.join(keys) + '\n')
                for r in self.rows:
                    f.write(','.join((str(r.get(k, '')) for k in keys)) + '\n')

        def __repr__(self):
            if not self.rows:
                return '<empty table>'
            keys = []
            for r in self.rows:
                for k in r:
                    if k not in keys:
                        keys.append(k)
            lines = ['\t'.join(keys)]
            for r in self.rows:
                lines.append('\t'.join((str(r.get(k, '')) for k in keys)))
            return '\n'.join(lines)

    class _MiniPandas:
        DataFrame = _MiniDataFrame

        @staticmethod
        def option_context(*args, **kwargs):
            return nullcontext()
    pd = _MiniPandas()
BOUNDARY_POINTS = 2000
N_SOURCE_SINGLE = 1
N_SOURCE_MULTI_DEFAULT = 1024
N_SOURCE_MULTI_VALIDATION = 256
GLOBAL_SOURCE_COUNT_LIST = [64, 256, 1024]
GLOBAL_SOURCE_AUDIT_M = 128
GLOBAL_SOURCE_AUDIT_FACTOR = 1.05
GLOBAL_SOURCE_PARTITION_EPS = 1e-08
GLOBAL_SOURCE_CHUNK = 32
RUN_GLOBAL_SOURCE_AUDIT = False
STEP2_ALPHA_MODE = 'cellwise'
RUN_STEP2_ALPHA_MODE_AUDIT = False
N_SOURCE_MULTI_FALLBACK = N_SOURCE_MULTI_DEFAULT
MULTI_SOURCE_MODE = 'stratified'
MULTI_SOURCES_PER_CELL = 16
MULTI_VAL_SOURCES_PER_CELL = 4
GPU_BLOCK_RCOND = 1e-10
BOX_MFS_RCOND = 1e-12
BOX_MFS_ARNOLDI_MIN_ORDER = 128
BOX_MFS_ARNOLDI_MAX_ORDER = 768
BOX_MFS_ARNOLDI_OVERSAMPLE = 8
GPU_IMAGE_CHUNK = 128
GPU_CELL_BATCH_MAX = 4
GPU_DENSE_WORKSPACE_FRACTION = 0.12
GPU_DENSE_WORKSPACE_FACTOR = 6.0
GPU_STREAM_SOURCE_CHUNK_MAX = 16
GPU_STREAM_BOUNDARY_CHUNK = 1024
GPU_STREAM_MEMORY_FRACTION = 0.08
FFT_CELL_BATCH = 8
FFT_GRID_MODE = 'cell'
FNO_N_TRAIN = 1000
FNO_N_VAL = 200
FNO_N_TEST = 200
FNO_GAUSSIANS_MAX = 5
FNO_MODES = (12, 12)
FNO_WIDTH = 64
FNO_LAYERS = 4
FNO_BATCH_SIZE = 20
FNO_INFER_BATCH = 4
SECTION45_DOMAIN_NAMES = ('square',)
FNO_EPOCHS = 500
FNO_PATIENCE = 50
FNO_LEARNING_RATE = 0.001
FNO_PRINT_EVERY = 25
FNO_INFER_REPEATS = 5
AMG_ACCURACY_M_LIST = [32, 48, 64, 96, 128, 192, 256, 384, 512]
Q_SOLVER_LIST = [1, 2, 4]
SECTION42_K_LIST = list(range(1, 11))
Q_LIST = [1, 2, 4, 6, 8, 10, 12, 14, 16]
K_LIST = list(range(1, 11))
M_LIST = [32, 48, 64, 96, 128, 192, 256, 384, 512]
PIVOT_QR_TOL = 1e-10
RANK_TOL = 1e-10
MASK_SOURCE_RADIUS_CELLS = 3.0
SOLVER_SPECS = [{'name': 'direct_ls', 'mode': 'direct_ls', 'rcond': None}, {'name': 'colnorm_1e-10', 'mode': 'colnorm_lstsq', 'rcond': 1e-10}, {'name': 'colnorm_1e-12', 'mode': 'colnorm_lstsq', 'rcond': 1e-12}, {'name': 'colnorm_1e-14', 'mode': 'colnorm_lstsq', 'rcond': 1e-14}, {'name': 'pivoted_qr', 'mode': 'pivoted_qr', 'rcond': PIVOT_QR_TOL}, {'name': 'gpu_qr_svd', 'mode': 'gpu_qr_svd', 'rcond': GPU_BLOCK_RCOND}, {'name': 'box_mfs_svd_arnoldi', 'mode': 'box_mfs_svd_arnoldi', 'rcond': BOX_MFS_RCOND}]
SECTION44_SOLVER = 'box_mfs_svd_arnoldi'
SECTION45_SOLVER = SECTION44_SOLVER
S_STAR = SECTION44_SOLVER
NONCONVEX_AUXILIARY_IMAGES = True
OUT_DIR = Path('section4_lgnn_outputs')
FIG_DIR = OUT_DIR / 'figures'
DATA_DIR = OUT_DIR / 'data'
DISTRIBUTED_DOMAIN_NAMES = ('circle', 'square', 'triangle', 'heptagon')
POINT_SOURCE_DOMAIN_NAMES = DISTRIBUTED_DOMAIN_NAMES + ('engine_bracket',)
SECTION44_Q_LIST = [1, 2, 4, 8, 16]
SECTION44_K_LIST = [1, 3, 5, 7]
SECTION44_FIXED_CANDIDATES = tuple(((q, K) for K in SECTION44_K_LIST for q in SECTION44_Q_LIST))
SECTION44_BASE_SOURCES = 1024
SECTION44_MIN_SOURCES_PER_CELL = 16
SECTION44_BASE_VALIDATION = 256
SECTION44_MIN_VALIDATION_PER_CELL = 4
SECTION44_M_LIST = [32, 64, 128, 256, 512, 1024, 2048]
SECTION44_GREEN_TARGET_M = 40
SECTION44_GREEN_TARGET_MAX = 1200
SECTION44_GREEN_SOURCE_COUNT = 32
SECTION44_RANK_SOURCE_COUNT = 3
PRINT_ALL_FIGURE_DATA = True
SECTION43_GREEN_SERIES_TERMS = 512
SECTION44_GREEN_FOURIER_TERMS = 512
SECTION43_POINT_TARGET_M = 128
SECTION43_POINT_TARGET_MAX = None
SECTION43_GREEN_FDM_LEVELS = tuple(range(100, 1001, 100))
SECTION43_FDM_REFERENCE_M = {'heptagon': 600, 'engine_bracket': 500}
SECTION43_FDM_CONVERGENCE_TOL = 0.002
SECTION43_FDM_MIN_STABLE_STEPS = 2
SECTION43_ENGINE_FEM_LEVELS = (3, 4, 5, 6, 7)
SECTION43_ENGINE_FEM_REFERENCE_LEVEL = max(SECTION43_ENGINE_FEM_LEVELS)
SECTION43_ENGINE_FEM_CONVERGENCE_TOL = 0.002
SECTION43_FIELD_PLOT_M = 128
SECTION43_FIGURE_DPI = 600
SECTION44_GREEN_FDM_LEVELS = (256, 512, 1024)
SECTION44_GREEN_FDM_M = max(SECTION44_GREEN_FDM_LEVELS)
SECTION44_SOURCE_MEAN_RMS_MIN = 0.0001
SECTION43_KERNEL_MEMORY_FRACTION = 0.3
SECTION44_STREAMING_PROGRESS_FROM = 1024
SECTION44_ALLOW_FLOAT32_OOM_FALLBACK = False
SECTION45_N_QUERY = 50
SECTION45_AMG_THRESHOLD = 0.0001
SECTION45_GEOFNO_THRESHOLD = 0.01
SECTION45_REPEATS = 5
RUN_SECTION45 = False
SECTION45_FAST_FFT_DTYPE = DTYPE
LGNN_NUMPY_DTYPE = np.float64
GEOFNO_NUMPY_DTYPE = np.float32
SECTION45_KERNEL_MEMORY_FRACTION = 0.55
SECTION45_FUSE_PARITY_FFT = True
SECTION45_FUSED_CELL_BATCH = 8
