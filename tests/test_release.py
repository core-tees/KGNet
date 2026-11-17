import ast
import json
from pathlib import Path
import unittest
import numpy as np
import torch
import kgnet
from kgnet_paper import ROOT,references,runtime


class ReleaseTests(unittest.TestCase):
    def test_manifest(self):
        from kgnet_paper.cli import verify
        self.assertTrue(verify()['passed'])

    def test_notebook_syntax(self):
        notebooks=list((ROOT/'notebooks').glob('*.ipynb'))
        self.assertGreaterEqual(len(notebooks),6)
        for file in notebooks:
            nb=json.loads(file.read_text(encoding='utf-8'))
            for cell in nb['cells']:
                if cell['cell_type']=='code':ast.parse(''.join(cell['source']))

    def test_frozen_positions(self):
        for name in ('circle','square','triangle'):
            x=kgnet.test_sources(name)
            self.assertEqual(x.shape,(1000,2));self.assertTrue(kgnet.domain(name).inside(x).all())

    def test_current_neural_cases(self):
        import csv
        from kgnet_paper.cases import HANDLERS
        self.assertNotIn('classical',HANDLERS)
        self.assertNotIn('variable-classical',HANDLERS)
        with (ROOT/'data/published/analytic_labels/A_paper_summary.csv').open(newline='') as stream:
            fits=list(csv.DictReader(stream))
        self.assertEqual(len(fits),8)
        tri=next(r for r in fits if r['domain']=='triangle' and r['task']=='distributed')
        self.assertEqual((tri['width'],tri['modes']),('32','16'))
        for name in ('circle','square','triangle'):
            with np.load(ROOT/'data/frozen/training_parameters'/f'point_{name}_sources.npz') as data:
                for key,count in (('train',1000),('validation',200),('test',1000)):
                    self.assertEqual(data[key].shape,(count,2))
                    self.assertTrue(kgnet.domain(name).inside(data[key]).all())

    def test_flower_model_specifications(self):
        root=ROOT/'data/frozen/flower'
        selected=json.loads((root/'g0_selected.json').read_text(encoding='utf-8'))
        for role in ('accurate','cheap'):
            row=selected[role]
            state=torch.load(root/'models'/(row['case_id']+'.pt'),map_location='cpu',weights_only=False)
            self.assertEqual(state['spec'],row['spec'])
            self.assertTrue(torch.isfinite(state['alpha']).all())

    def test_load_family_count_invariance(self):
        data=kgnet.load_family('square',16)
        self.assertEqual(data['f'].shape,(50,16,16))
        self.assertTrue(np.isfinite(data['f'].numpy()).all())

    def test_fixed_refinement_self_convention(self):
        ns=runtime.fixed('fixed_quadrature',ROOT/'outputs/unit_fixed')
        d=kgnet.domain('square');X,Y,_,mask,_=kgnet.core.cell_centered_grid(d,32)
        exact,f=ns['manufactured_solution'](d,X,Y)
        model=kgnet.load_model('square',1,3)
        pred=kgnet.distributed_field(model,torch.as_tensor(f)[None],kgnet.fft_plan(model,32,self_scheme='disk')).numpy()[0]
        error=np.linalg.norm((pred-exact)[mask])/np.linalg.norm(exact[mask])
        self.assertAlmostEqual(float(error),0.001652816,delta=1e-8)

    def test_theta_square_symmetry(self):
        x=np.array([[40.,80.],[200.,210.],[400.,140.]])
        C=references.corrector('square',x,x)
        np.testing.assert_allclose(C,C.T,atol=2e-14,rtol=2e-14)
        self.assertTrue(np.isfinite(C).all())

    def test_theta_square_boundary(self):
        x=np.array([[0.,120.],[500.,260.],[210.,0.],[40.,500.]])
        xi=np.array([[220.,150.],[410.,100.]])
        green=references.corrector('square',x,xi)+references.phi(x,xi)
        np.testing.assert_allclose(green,0.,atol=3e-14)

    def test_theta_triangle_boundary(self):
        x=np.array([[0.,120.],[190.,0.],[210.,290.]])
        xi=np.array([[50.,150.],[220.,100.]])
        green=references.corrector('triangle',x,xi)+references.phi(x,xi)
        np.testing.assert_allclose(green,0.,atol=3e-14)

    def test_point_vectorized_vs_scalar(self):
        model=kgnet.load_model('square',1,3)
        X=np.array([[10.,20.],[40.,80.],[280.,300.]])
        xi=np.array([[100.,120.],[180.,210.]])
        batch=kgnet.point_field(model,X,xi).numpy()
        exact=np.stack([model.green_eval(X,s).cpu().numpy() for s in xi])
        np.testing.assert_allclose(batch,exact,atol=2e-14,rtol=2e-14)

    def test_merged_fft_grid(self):
        model=kgnet.load_model('square',1,3)
        data=kgnet.load_family('square',16)
        result=kgnet.distributed_field(model,data['f'][:2],kgnet.fft_plan(model,16))
        self.assertEqual(result.shape,(2,16,16));self.assertTrue(torch.isfinite(result).all())

    def test_runtime_independent(self):
        ns=runtime.recorded(ROOT/'outputs/unit_runtime')
        self.assertIn('DOMAINS',ns);self.assertEqual(ns['BOX_MFS_RCOND'],1e-12)
        fresh=runtime.fp32_namespace(ns,ROOT/'outputs/unit_runtime')
        self.assertEqual(fresh['GEOFNO_EARLY_STOP_TARGET'],-1.)
        self.assertIn('train_official_geofno',fresh)

    def test_portable_revision_import(self):
        out,E0,E1=runtime.revision(ROOT/'outputs/unit_revision')
        self.assertTrue((out/'environment.json').exists())
        self.assertTrue((out/'inputs/loads/loads_circle.json').exists())
        self.assertIs(E0.scope(out)['DOMAINS'],runtime.load(out)['DOMAINS'])

    def test_batched_gmres(self):
        runtime.flower()
        from cp6_kgnetv import gmres_batched
        A=torch.tensor([[4.,1.],[1.,3.]],dtype=torch.float64)
        b=torch.tensor([[1.,2.],[3.,4.]],dtype=torch.float64)
        x,it,rr=gmres_batched(lambda v:v@A.T,b,rtol=1e-10,restart=2,max_iter=4)
        np.testing.assert_allclose((x@A.T).numpy(),b.numpy(),atol=2e-12)
        self.assertTrue((rr<1e-10).all())

if __name__=='__main__':unittest.main()
