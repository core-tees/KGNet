"""Cell-centre targets for the constant-coefficient Paper 1 neural baselines."""
import hashlib
import json
import time

import numpy as np
import torch

from . import ROOT, references


def _targets(data, train, val, description, start):
    data.update(u_train=torch.as_tensor(train, dtype=torch.float32).contiguous(),
                u_val=torch.as_tensor(val, dtype=torch.float32).contiguous(),
                label_reference=description, labels=description)
    data['u_mean'] = float(data['u_train'].mean())
    data['u_std'] = float(data['u_train'].std())
    if not np.isfinite(data['u_std']) or data['u_std'] <= 0:
        raise FloatingPointError('Analytic target scale must be positive and finite')
    digest = hashlib.sha256()
    for key in ('coords', 'f_train', 'f_val', 'u_train', 'u_val'):
        digest.update(data[key].numpy().tobytes())
    data['dataset_sha256'] = digest.hexdigest()
    data['generation_time_s'] = time.perf_counter() - start
    return data


def distributed(path, ns, name, M, repeat=0):
    """Original source family and splits, with exact manufactured targets."""
    from paper1_checkpoint4 import load_fields

    domain = ns['DOMAINS'][name]
    record = ROOT / 'data/frozen/training_parameters' / f'neural_{name}_M{M}_training_loads.json'
    params = json.loads(record.read_text(encoding='utf-8'))['parameters']
    params = {key: np.asarray(value) for key, value in params.items()}
    frozen = load_fields(path, ns, name, M)
    start = time.perf_counter()
    fields = ns['_evaluate_mms_family'](domain, M, params, output_dtype=np.float64)
    mask = np.asarray(fields['mask'], dtype=bool)
    np.testing.assert_array_equal(mask, frozen['mask'])
    X = np.column_stack((fields['X'][mask], fields['Y'][mask]))
    f = fields['f'][:, mask].float().contiguous()
    u = fields['u'][:, mask]
    expected = (1200, len(X))
    if f.shape != expected or u.shape != expected:
        raise ValueError(f'Expected training and validation shape {expected}')
    f_test = torch.from_numpy(frozen['f'][:, mask].astype(np.float32))
    if any(torch.any(torch.all(f == query, dim=1)) for query in f_test):
        raise RuntimeError('Training/validation inputs overlap frozen tests')
    data = dict(domain_name=name, M=M, mask=mask, n_train=1000, n_val=200, n_test=50,
                n_points=len(X), n_training_points=len(X), training_point_index=torch.arange(len(X)),
                coords=torch.as_tensor(domain.normalize(X), dtype=torch.float32),
                physical_training_grid_M=M, latent_grid_M=M, f_train=f[:1000], f_val=f[1000:],
                f_test=f_test, u_test=torch.from_numpy(frozen['u'][:, mask]),
                f_test_grid=torch.from_numpy(frozen['f'].astype(np.float32)),
                f_mean=float(f[:1000].mean()), f_std=max(float(f[:1000].std()), 1e-12))
    return _targets(data, u[:1000], u[1000:], 'analytic MMS cell-centre values', start)


def point(path, ns, name):
    """Original source coordinates and Gaussian encoding, with analytic correctors."""
    from paper1_cp3_point_geofno import encode_source
    from paper1_cp3_point_addendum import geometry
    from paper1_cp3_sw_point import grid

    start = time.perf_counter()
    points, mask, _ = grid(geometry(ns, name), 64)
    X = points[mask.ravel()]
    with np.load(ROOT / 'data/frozen/training_parameters' / f'point_{name}_sources.npz') as record:
        train, val, test = (record[key] for key in ('train', 'validation', 'test'))
    combined = np.concatenate((train, val, test))
    if (len(train), len(val), len(test)) != (1000, 200, 1000) or len(np.unique(combined, axis=0)) != 2200:
        raise ValueError('Invalid frozen point train/validation/test split')
    train_x = encode_source(X, train)
    data = dict(domain_name=name, M=64, mask=mask, n_train=1000, n_val=200, n_test=1000,
                n_points=len(X), n_training_points=len(X), training_point_index=torch.arange(len(X)),
                physical_training_grid_M=64, latent_grid_M=64, target=X,
                coords=torch.as_tensor(ns['DOMAINS'][name].normalize(X), dtype=torch.float32),
                train_sources=train, validation_sources=val, test_sources=test,
                f_train=train_x, f_val=encode_source(X, val), f_test=encode_source(X, test),
                f_mean=float(train_x.mean()), f_std=float(train_x.std()),
                normalization_scope='training set only; shared scalar mean/std')
    return _targets(data, references.corrector(name, X, train), references.corrector(name, X, val),
                    'analytic point corrector at cell centres', start)
