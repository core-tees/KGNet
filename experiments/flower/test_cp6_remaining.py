"""CPU tests only: no synthetic result is written to the scientific run folder."""
from pathlib import Path
import unittest
from unittest.mock import patch
import uuid
import numpy as np
import pandas as pd
import torch
from torch import nn

import cp6_networks as N
import cp6_sun_evaluation as S
import cp6_remaining_common as C
import cp6_neural as G
from cp6_driver import write_json


class DummyGreen(nn.Module):
    def __init__(self):
        super().__init__();self.anchor=nn.Parameter(torch.tensor(0.,dtype=torch.float64))
    def forward(self,x):
        return (x[:,0]**2+2*x[:,3]+.1*x[:,4]+self.anchor)[:,None]


class RemainingTests(unittest.TestCase):
    def test_shared_forward_matches_official_for_both_channel_counts(self):
        torch.set_default_dtype(torch.float32);torch.manual_seed(3)
        for channels in (1,2):
            model=N.GeoOperator(8,2,channels,M=8).float()
            x=torch.rand(2,11,channels)
            coords=.1+.8*torch.rand(11,2)
            a=model(x,coords);b=model.official_forward(x,coords)
            torch.testing.assert_close(a,b,rtol=3e-5,atol=3e-6)
            a.square().mean().backward()
            gradients={k:p.grad.clone() for k,p in model.named_parameters() if p.grad is not None}
            model.zero_grad(set_to_none=True)
            model.official_forward(x,coords).square().mean().backward()
            for name,p in model.named_parameters():
                if name in gradients:
                    torch.testing.assert_close(gradients[name],p.grad,rtol=1e-3,atol=2e-5)

    def test_sun_blocked_sum_matches_dense_half_cell_rule(self):
        model=DummyGreen()
        X=np.array([[.1,.2],[.3,-.1],[-.2,.4],[.5,.1],[-.3,-.2]])
        F=np.array([[1.,2.,3.,4.,5.],[.5,.2,.3,.4,.7]])
        hx,hy=.04,.05
        points=torch.tensor(X,dtype=torch.float64)
        x=points[:,None].expand(-1,len(X),-1).reshape(-1,2)
        y=points[None].expand(len(X),-1,-1).reshape(-1,2).clone()
        same=torch.all(x==y,dim=1);y[same,0]+=hx/4
        dense=S.network_pairs(model,x,y).reshape(len(X),len(X)).clone()
        dense[torch.arange(len(X)),torch.arange(len(X))]=S.self_values(model,points,hx,hy)
        expected=(dense@torch.tensor(F.T,dtype=torch.float64)*hx*hy).T.numpy()
        actual=S.direct_loads(model,X,F,hx,hy,chunk=2)
        np.testing.assert_allclose(actual,expected,rtol=1e-13,atol=1e-13)

    def test_sun_corrector_subtraction(self):
        model=DummyGreen();X=np.array([[.1,.2],[.2,.4],[-.4,.3]])
        xi=np.array([[0.,0.],[-.3,-.2]])
        coefficient=C.D.H_poly(1.)
        green=S.point_green(model,X,xi)
        expected=green-np.stack([C.D.phi(X,p)/(coefficient.s(X)*coefficient.s(p[None])[0]) for p in xi])
        np.testing.assert_allclose(S.corrector_fields(model,X,xi,coefficient),expected,rtol=1e-13,atol=1e-13)

    def test_source_bump_has_unit_discrete_mass(self):
        X=np.array([[0.,0.],[.1,0.],[0.,.2],[.1,.2]])
        values=C.encode_sources(X,np.array([[.03,.07],[.09,.19]]),.1,.2)
        np.testing.assert_allclose(values.sum(1)*.02,np.ones(2),rtol=2e-7)

    def test_configs_do_not_have_accuracy_target_stop(self):
        for stage in ('E5','E6','E7'):
            c=G.training_config(stage)
            self.assertFalse(c['accuracy_target_stop'])
            self.assertEqual(c['latent_grid_M'],64)
            self.assertEqual(c['logical_batch'],20)
        self.assertEqual(G.training_config('E6')['validate_every'],5)
        self.assertEqual(G.training_config('E5')['epochs'],1000)

    def test_label_blocks_resume_without_repeating_saved_solves(self):
        root=Path(__file__).parent/'test_artifacts'/('remaining_'+uuid.uuid4().hex[:10])
        (root/'neural_data').mkdir(parents=True)
        (root/'STOP_REMAINING').touch()
        original_grid=C.D.cell_grid;calls=[]
        class FakeReference:
            def __init__(self,M):
                p,m,_=original_grid(8);self.X=p[m.ravel()]
            def factor(self,coefficient):return self
            def solve_load(self,f):
                calls.append(1);return .2*f(self.X)
        with patch.object(C,'setup',side_effect=lambda d:Path(d)),\
             patch.object(C.D,'cell_grid',side_effect=lambda M:original_grid(8)),\
             patch.object(C,'SWReference',FakeReference):
            with self.assertRaises(C.PauseRequested):C.generate_data(root,'E5')
            self.assertEqual(len(calls),100)
            (root/'STOP_REMAINING').unlink()
            data=C.generate_data(root,'E5')
            self.assertEqual(len(calls),1200)
            torch.testing.assert_close(data['input_mean'],data['train_x'].mean((0,1)))
            self.assertEqual(data['train_x'].shape[0],1000)
            self.assertEqual(data['val_x'].shape[0],200)

    def test_e7_summary_pools_loads_instead_of_averaging_medians(self):
        root=Path(__file__).parent/'test_artifacts'/('e7_summary_'+uuid.uuid4().hex[:10])
        for folder in ('neural_jobs','remaining_cases'):
            (root/folder).mkdir(parents=True,exist_ok=True)
        pd.DataFrame([dict(item='E7',status='not_run',reason='test')]).to_csv(root/'delivery_status.csv',index=False)
        kgfields=[];kgloads=[]
        for field,family,errors in [('H1','H1',[4.,6.]),('H4a','H4',[1.,2.]),('H4b','H4',[3.,100.])]:
            kgfields.append(dict(field=field,family=family,configuration='accurate',M=64,
                E_mean_raw=np.mean(errors),E_max_raw=max(errors),A=1.,b=.1,a_coef=.01,status='ok'))
            kgloads.extend([dict(field=field,configuration='accurate',M=64,load_id=i,err_raw=e)
                for i,e in enumerate(errors)])
        pd.DataFrame(kgfields).to_csv(root/'e2_kgnetv_loads.csv',index=False)
        pd.DataFrame(kgloads).to_csv(root/'e2_kgnetv_loads_perload.csv',index=False)
        for width,modes,seed in [(w,m,G.SEEDS[0]) for w in (32,64) for m in (12,16)]+[(32,12,s) for s in G.SEEDS[1:]]:
            spec=dict(stage='E7',width=width,modes=modes,seed=seed,status='ok',
                best_val_loss=1. if (width,modes)==(32,12) else 2.,A=1.)
            tag=G.identifier(spec);write_json(root/'neural_jobs'/f'{tag}.json',spec)
            rows=[];errors=[]
            for r in kgfields:
                testset='in_distribution' if r['family']=='H4' else 'out_of_distribution'
                rows.append(dict(field=r['field'],family=r['family'],test_set=testset,
                    E_mean=r['E_mean_raw'],E_median=0.,E_max=r['E_max_raw'],b=.2))
                errors.extend([dict(field=v['field'],family=r['family'],test_set=testset,seed=seed,
                    load_id=v['load_id'],rel_l2_error=v['err_raw']) for v in kgloads if v['field']==r['field']])
            pd.DataFrame(rows).to_csv(root/'remaining_cases'/f'{tag}_fields.csv',index=False)
            pd.DataFrame(errors).to_csv(root/'remaining_cases'/f'{tag}_perload.csv',index=False)
        with patch.object(G,'setup',side_effect=lambda d:Path(d)),patch.object(G,'generate_data',return_value={}):
            G.run_stage(root,'E7')
        summary=pd.read_csv(root/'e7_geofno_a.csv').set_index('field_group')
        self.assertEqual(summary.loc['H4','E_median'],2.5)
        self.assertEqual(summary.loc['H4','KGNet_E_median'],2.5)
        self.assertEqual(summary.loc['H4','E_max'],100.)


if __name__=='__main__':
    unittest.main()
