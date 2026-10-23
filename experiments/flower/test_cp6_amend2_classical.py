"""CPU algebraic checks for the E10 GPU-port code; no reported timings."""
import unittest
import numpy as np
import torch

from cp6_amend2_classical import ClassicalLaplace,trace_stencil,V,D


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.grid=V.Grid(16)
        cls.reference=V.B1Operator(cls.grid,64,.5)
        cls.port=ClassicalLaplace(16,64,.5,box=D.DEFAULT_BOX,device='cpu')

    def test_square_volume_operator_matches_supplied_implementation(self):
        rng=np.random.default_rng(7);g=rng.normal(size=(3,self.grid.n))
        expected=self.reference.S0(g.T).T
        actual=self.port.S0_apply(g).numpy()
        np.testing.assert_allclose(actual,expected,rtol=2e-10,atol=2e-12)

    def test_green_corrector_matches_supplied_implementation(self):
        xi=D.JCP_SOURCES
        expected=np.stack([self.reference.H(-V.phi(self.reference.fac['xb'],p[None])[:,0]) for p in xi])
        actual=self.port.corrector0(xi,self.grid.xa)
        np.testing.assert_allclose(actual,expected,rtol=2e-10,atol=2e-11)

    def test_square_trace_stencil_matches_sparse_reference(self):
        rng=np.random.default_rng(8);p=rng.normal(size=(self.grid.M+4)**2)
        ix,w=trace_stencil(self.reference.fac['xb'],D.DEFAULT_BOX,self.grid.h,self.grid.h,self.grid.M)
        expected=self.reference.T@p
        np.testing.assert_allclose(np.sum(p[ix]*w,axis=1),expected,rtol=2e-13,atol=2e-13)

    def test_rectangular_self_cell_and_polynomial_trace(self):
        box=(-.8,.95,-.91,.91);M=16;hx=(box[1]-box[0])/M;hy=(box[3]-box[2])/M
        boundary,_=D.boundary_points(128)
        ix,w=trace_stencil(boundary,box,hx,hy,M)
        x=box[0]+(np.arange(M+4)-1.5)*hx;y=box[2]+(np.arange(M+4)-1.5)*hy
        X,Y=np.meshgrid(x,y);values=(X**3+X*Y+Y**2).ravel()
        expected=boundary[:,0]**3+boundary[:,0]*boundary[:,1]+boundary[:,1]**2
        np.testing.assert_allclose(np.sum(values[ix]*w,axis=1),expected,rtol=2e-13,atol=2e-13)
        op=ClassicalLaplace(M,64,.5,box=box,device='cpu')
        self.assertEqual(op.self_value,float(D.phi_cell_mean(np.zeros(2),hx,hy,np.zeros(2))[0]))


if __name__=='__main__':unittest.main()
