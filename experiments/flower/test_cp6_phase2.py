"""Focused checks of E4 physical derivatives, data dimensions and exact E1 restriction."""
import ast
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

import cp6_sun_flower as S
import cp6_references as R


class Phase2Tests(unittest.TestCase):
    def test_author_depth_mapping(self):
        S.seed_all()
        model = S.make_model()
        calls = []
        for m in model.modules():
            if isinstance(m,torch.nn.Tanh):
                m.register_forward_hook(lambda *args:calls.append(1))
        model(torch.ones(2,5))
        self.assertEqual(len(calls),6)
        self.assertEqual(sum(isinstance(m,torch.nn.Linear) for m in model.modules()),8)

    def test_table3_samples(self):
        S.seed_all()
        a,b,c = S.make_data()
        self.assertEqual(tuple(a.shape),(102400,4))
        self.assertEqual(tuple(b.shape),(102400,4))
        self.assertEqual(tuple(c.shape),(640,200,4))
        np.testing.assert_allclose(torch.linalg.vector_norm(c[:,:,:2]-c[:,:,2:],dim=2).numpy(),
                                  np.repeat(np.array(S.CONFIG['radii'])[None,:,None],160,axis=0).reshape(640,1)*np.ones((640,200)),atol=1e-15)
        self.assertTrue(S.D.inside(a[:,:2].numpy()).all())
        self.assertTrue(S.D.inside(c[:,:,2:].numpy()).all())

    def test_transformed_residual(self):
        S.seed_all()
        x = torch.tensor([[.2,.3],[-.5,.1]],requires_grad=True)
        y = torch.tensor([[-.1,.1],[.4,-.3]])
        z = torch.log(torch.linalg.vector_norm(x-y,dim=1,keepdim=True))
        f = x[:,[0]]**2+3*x[:,[1]]**2+2*x[:,[0]]*z+.5*z**2
        grad = torch.autograd.grad(f,x,torch.ones_like(f),create_graph=True)[0]
        lap = sum(torch.autograd.grad(grad[:,i],x,torch.ones_like(grad[:,i]),retain_graph=True)[0][:,[i]] for i in range(2))
        actual = -(1+x[:,[0]]**2)*lap-2*x[:,[0]]*grad[:,[0]]
        n = (x-y)/torch.sum((x-y)**2,dim=1,keepdim=True)
        env = dict(torch=torch,np=np,smppts_reglr=torch.cat([x,y],dim=1),
                   Gx1x1_NN_reglr=torch.full_like(z,2),Gx2x2_NN_reglr=torch.full_like(z,6),
                   Gx1z_NN_reglr=torch.full_like(z,2),Gx2z_NN_reglr=torch.zeros_like(z),
                   Gzz_NN_reglr=torch.ones_like(z),normVec_reglr=n,
                   dist_xy_reglr=torch.linalg.vector_norm(x-y,dim=1,keepdim=True),
                   Gx1_NN_reglr=2*x[:,[0]]+2*z,Gz_NN_reglr=2*x[:,[0]]+z)
        tmp = Path(__file__).resolve().parent/'test_artifacts/phase2'
        tmp.mkdir(parents=True,exist_ok=True)
        S.author_train_function({},tmp)
        tree = ast.parse((tmp/'e4_sun_train_epoch_flower.py').read_text())
        assignment = next(n for n in ast.walk(tree) if isinstance(n,ast.Assign) and
                          isinstance(n.targets[0],ast.Name) and n.targets[0].id=='Residual_reglr')
        exec(compile(ast.fix_missing_locations(ast.Module(body=[assignment],type_ignores=[])),"test","exec"),env)
        torch.testing.assert_close(actual,env['Residual_reglr'],rtol=1e-12,atol=1e-12)

    def test_chunked_coefficients(self):
        coefficient = R.D.H_random(2.,.1,123)
        wrapped = R.ChunkedCoefficient(coefficient)
        x = np.random.default_rng(3).uniform(-.7,.7,(101,2))
        for name in ('a','s','q'):
            np.testing.assert_array_equal(getattr(wrapped,name)(x),getattr(coefficient,name)(x))
        wrapped.cache_receivers(x)
        self.assertIs(wrapped.s(x),wrapped.cache['s'])

    def test_exact_odd_restriction(self):
        old = R.D.BOX
        R.D.BOX = R.D.TIGHT_BOX
        try:
            ref = R.SWReference(48).factor(R.D.H_poly(1))
            values = ref.xa[:,0]+2*ref.xa[:,1]
            points,mask,_ = R.D.cell_grid(16)
            np.testing.assert_allclose(ref.restrict(values,16),
                                       points[mask.ravel(),0]+2*points[mask.ravel(),1],atol=1e-15)
        finally:
            R.D.BOX = old


if __name__ == '__main__':
    unittest.main()
