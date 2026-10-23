"""CPU-only checks; these synthetic cases are not benchmark results."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

import cp6_e23 as E


class E23Tests(unittest.TestCase):
    def test_required_case_coverage(self):
        loads=E.case_specs('E2')
        sources=E.case_specs('E3')
        self.assertEqual(len(loads),144)
        self.assertEqual(len(sources),15)
        self.assertEqual(sum(c.meta['family']=='H4' and m==256 for r,c,m in loads),24)
        self.assertEqual(sum(r=='cheap' for r,c,m in sources),2)
        self.assertEqual(len({E.case_key('E2',r,c,m) for r,c,m in loads}),144)

    def test_provided_gmres_load_and_source_interfaces(self):
        old=E.D.BOX
        E.D.BOX=E.D.TIGHT_BOX
        try:
            solver=E.KGNetV(8,lambda g:.1*g,
                           lambda xi,X:np.full((len(xi),len(X)),.3),device='cpu')
            coefficient=E.D.H_poly(1.)
            solver.set_coefficient(coefficient)
            F=np.stack([np.ones(len(solver.X)),1+solver.X[:,0]])
            u,it,rr=solver.solve_loads(F)
            exact=.1*F/(coefficient.s(solver.X)[None]**2*(1+.1*coefficient.q(solver.X)[None]))
            np.testing.assert_allclose(u.numpy(),exact,rtol=2e-8,atol=1e-10)
            self.assertTrue((rr.numpy()<=1e-8).all())
            xi=np.array([[0.,0.],[.2,.1]])
            C,its,rrs=solver.solve_sources(xi,batch=100)
            phi=np.stack([E.D.phi(solver.X,p) for p in xi])
            for i,p in enumerate(xi):
                index=solver._cell_of(p)
                if index>=0:
                    phi[i,index]=E.D.phi_cell_mean(solver.X[index],solver.hx,solver.hy,p)[0]
            q=coefficient.q(solver.X)[None]
            dv=-.1*q*(.3+phi)/(1+.1*q)
            expected=(.3+dv)/(coefficient.s(solver.X)[None]*coefficient.s(xi)[:,None])
            np.testing.assert_allclose(C.numpy(),expected,rtol=2e-8,atol=1e-10)
            self.assertTrue((rrs.numpy()<=1e-8).all())
        finally:
            E.D.BOX=old

    def test_reference_censoring_not_silent_precision_claim(self):
        shown,censored=E.reported_value(1e-5,1e-4)
        self.assertTrue(censored)
        self.assertTrue(np.isnan(shown))
        shown,censored=E.reported_value(1e-3,1e-4)
        self.assertEqual(shown,1e-3)
        self.assertFalse(censored)
        self.assertEqual(E.reported_value(1e-5,np.nan),(1e-5,False))

    def test_actual_residual_overrides_iteration_flag(self):
        row=E.iteration_summary(np.array([4,5]),np.array([1e-9,2e-8]))
        self.assertEqual(row['status'],'nonconverged')
        self.assertEqual(row['gmres_converged'],1)

    def test_median_of_total_cold_costs(self):
        root=Path(__file__).parent/'test_artifacts/e23'
        (root/'e23_cold').mkdir(parents=True,exist_ok=True)
        (root/'timings').mkdir(exist_ok=True)
        for i,(fit,plan) in enumerate(((1,100),(2,1),(100,2))):
            (root/'e23_cold'/f'accurate_repeat{i}.json').write_text(
                json.dumps(dict(fit_s=fit,plans={'64':{'plan_s':plan}})),encoding='utf-8')
        self.assertEqual(E.offline_cost(root,'accurate',64)['A'],101)

    def test_online_timing_invokes_every_time_and_transfers_outputs(self):
        root=Path(__file__).parent/'test_artifacts/e23'
        (root/'timings').mkdir(parents=True,exist_ok=True)
        calls=[]
        def fn():
            calls.append(1)
            return torch.ones(2,3),torch.ones(2,dtype=torch.long),torch.zeros(2)
        with patch.object(E,'sync'),patch.object(torch.cuda,'memory_allocated',return_value=0),\
             patch.object(torch.cuda,'reset_peak_memory_stats'),\
             patch.object(torch.cuda,'max_memory_allocated',return_value=0),\
             patch.object(torch.cuda,'max_memory_reserved',return_value=0):
            row=E.timed_host_batches(fn,root,'synthetic',2)
        self.assertEqual(len(calls),23)
        self.assertEqual(row['timing_repeats'],20)
        self.assertEqual(np.load(root/'timings/synthetic_batch_s.npy').shape,(20,))

    def test_full_scoring_outputs_with_cpu_test_double(self):
        old=E.D.BOX
        E.D.BOX=E.D.TIGHT_BOX
        root=Path(__file__).parent/'test_artifacts/e23_scoring'
        for folder in ('e1_references','e23_cases','e23_predictions','timings'):
            (root/folder).mkdir(parents=True,exist_ok=True)
        try:
            coefficient=E.D.H_poly(1.)
            solver=E.KGNetV(8,lambda g:.1*g,lambda xi,X:np.full((len(xi),len(X)),.3),device='cpu')
            solver.set_coefficient(coefficient)
            X=solver.X
            F=np.stack([E.D.eval_load(L,X) for L in E.D.test_loads()])
            loads=solver.solve_loads(F)[0].numpy()
            jcp=solver.solve_loads(E.D.jcp_load(X)[None])[0].numpy()[0]
            xi=np.r_[E.D.test_sources()[:3],E.D.JCP_SOURCES]
            C=solver.solve_sources(xi)[0].numpy()
            np.savez(root/'e1_references/H1_M8_reference.npz',receivers=X,loads=1.01*loads,
                     jcp_load=1.01*jcp,sources=1.01*C,source_coordinates=xi,
                     source_labels=np.array(['test']*3+['jcp']*3))
            spec=dict(q=1,K=2,box='tight',enrichment=False)
            with patch.object(E,'sync'),patch.object(E,'offline_cost',return_value={'A':1.}),\
                 patch.object(E,'timed_host_batches',return_value={'b':.1}),\
                 patch.object(E,'resolution_limits',return_value=dict(load=1e-6,corrector=1e-6,masked=np.nan,status='test_double')):
                load=E.run_load_case(root,'accurate',coefficient,8,None,solver,spec)
                source=E.run_source_case(root,'accurate',coefficient,8,None,solver,spec)
            self.assertEqual(load['load_samples'],50)
            self.assertAlmostEqual(load['E_mean_raw'],.01/1.01,places=8)
            self.assertEqual(source['source_samples'],3)
            self.assertEqual(source['jcp_sources'],3)
            table=E.pd.read_csv(root/'e23_cases/E3_accurate_H1_M8_bands.csv')
            self.assertIn('median_err_corrector',table.columns)
            self.assertIn('p95_err_masked',table.columns)
            self.assertEqual(int(table.n.sum()),3)
        finally:
            E.D.BOX=old


if __name__=='__main__':
    unittest.main()
