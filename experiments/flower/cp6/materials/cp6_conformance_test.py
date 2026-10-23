"""Conformance test of the checkpoint-6 harness (cp6_kgnetv) and references (cp6_reference), with the
classical FFT + MFS operator (b1_standin_vc_core) standing in for KGNet's S0 and corrector.
It checks YOUR environment, not KGNet: the numbers must match cp6_conformance_expected.json to about
1e-8 relative.  B1 is used here only as a test double; it is not a baseline of checkpoint 6.
Usage: python3 cp6_conformance_test.py 64"""
import sys, time, json
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import cp6_definitions as D
from cp6_reference import SWReference, REF_FACTOR
from cp6_kgnetv import KGNetV, rel_l2, masked_green_error
import b1_standin_vc_core as V
torch.set_num_threads(2)
out = {}
Me = int(sys.argv[1]) if len(sys.argv) > 1 else 64
G = V.Grid(Me); op = V.B1Operator(G, 256, 2.0)
S0 = lambda g: torch.as_tensor(op.S0(g.cpu().numpy().T).T.copy())
def corr0(xi, X):
    return np.stack([op.H(-V.phi(op.fac["xb"], p[None])[:, 0]) for p in xi])
kv = KGNetV(Me, S0, corr0)
assert np.allclose(kv.X, G.xa)
r, rc = REF_FACTOR[Me]
for coef in [D.H_poly(1.0), D.H_osc(0.6), D.H_random(1.0, 0.25, 7), D.H_random(2.0, 0.1, 7)]:
    t0 = time.perf_counter()
    ref = SWReference(r * Me).factor(coef); refc = SWReference(rc * Me).factor(coef)
    loads = [D.jcp_load] + [lambda x, L=L: D.eval_load(L, x) for L in D.test_loads()[:4]]
    U = np.stack([ref.restrict(ref.solve_load(f), Me) for f in loads])
    Uc = np.stack([refc.restrict(refc.solve_load(f), Me) for f in loads])
    C = np.stack([ref.restrict(ref.solve_corrector(p), Me) for p in D.JCP_SOURCES])
    Cc = np.stack([refc.restrict(refc.solve_corrector(p), Me) for p in D.JCP_SOURCES])
    tref = time.perf_counter() - t0
    kv.set_coefficient(coef)
    F = np.stack([f(kv.X) for f in loads])
    t0 = time.perf_counter(); u, it, rr = kv.solve_loads(F); tl = time.perf_counter() - t0
    Ch, itc, rrc = kv.solve_sources(D.JCP_SOURCES)
    s = coef.s(kv.X)
    row = dict(coef=coef.name, ref_res_load=float(rel_l2(Uc, U).max()), ref_res_corr=float(rel_l2(Cc, C).max()),
               err_load=rel_l2(u.numpy(), U).tolist(), iters_load=it.tolist(), relres=float(rr.max()),
               err_corr=rel_l2(Ch.numpy(), C).tolist(), iters_src=itc.tolist(),
               masked=[masked_green_error(Ch.numpy()[k], C[k], kv.X, p, s, float(coef.s(p[None])[0])) for k, p in enumerate(D.JCP_SOURCES)],
               t_ref_s=tref, t_loads_s=tl)
    print(json.dumps(row), flush=True); out[coef.name] = row
json.dump(out, open(f"cp6_conformance_M{Me}.json", "w"), indent=1)
