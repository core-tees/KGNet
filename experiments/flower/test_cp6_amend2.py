"""Focused CPU tests for amendment 2; no scientific predictions are recomputed."""
from pathlib import Path
import unittest
import uuid
import numpy as np
import pandas as pd

from cp6_amend2_records import Resolution,statistic,correct_loads,save_version,read,D
from cp6_amend2_gpu import floor_metrics,selection
from cp6_driver import prepare_run


class Tests(unittest.TestCase):
    def folder(self):
        root=Path(__file__).parent/'test_artifacts'/('amend2_'+uuid.uuid4().hex[:12])
        (root/'resolution').mkdir(parents=True)
        return root

    def test_statistic_uses_matching_stat_not_global_max(self):
        result=statistic(.01,np.array([1e-6,2e-6,10.]),np.median)
        self.assertFalse(result['censored'])
        self.assertEqual(result['bound'],4e-6)
        result=statistic(1e-6,np.array([1e-6,2e-6,10.]),np.median)
        self.assertTrue(result['censored'])
        self.assertTrue(result['display'].startswith('< '))

    def test_corrector_and_masked_denominators_are_distinct(self):
        root=self.folder();source=root/'source';(source/'e1_references').mkdir(parents=True)
        X=np.array([[.2,0.],[.5,0.]]);xi=np.array([[0.,0.]])
        C=np.array([[-1.,2.]]);chk=C+np.array([[.001,.002]])
        common=dict(receivers=X,source_coordinates=xi,source_labels=np.array(['test']),
            loads=np.array([[1.,2.]]),jcp_load=np.array([1.,2.]))
        np.savez(source/'e1_references/H1_M64_reference.npz',sources=C,**common)
        np.savez(source/'e1_references/H1_M64_check.npz',sources=chk,**common)
        resolution=Resolution(source,root).calculate('H1',64)
        s=D.H_poly(1.);G=C[0]+D.phi(X,xi[0])/(s.s(X)*s.s(xi)[0])
        self.assertAlmostEqual(resolution['rho_corrector'][0],np.linalg.norm(C-chk)/np.linalg.norm(C))
        self.assertAlmostEqual(resolution['rho_masked'][0],np.linalg.norm(C-chk)/np.linalg.norm(G))
        self.assertNotEqual(resolution['rho_corrector'][0],resolution['rho_masked'][0])

    def test_load_proxy_and_unchanged_original_columns(self):
        root=self.folder();res=Resolution(root/'source',root)
        res.data['H2_theta64',64]=dict(rho_load=np.array([1e-6,2e-6,3e-6]),rho_jcp=np.array(4e-6))
        frame=pd.DataFrame([dict(field='H2_theta4',M=64,load_id=0,err_raw=.01,err=.01,below_reference_resolution=False)])
        frame.to_csv(root/'original.csv',index=False)
        corrected=correct_loads(read(root/'original.csv'),res)
        self.assertTrue(corrected.resolution_proxy.iloc[0])
        self.assertAlmostEqual(corrected.rho_load.iloc[0],2.9e-6)
        save_version(root,'corrected.csv',corrected,root/'original.csv')
        self.assertTrue((root/'corrected_v1.csv').exists())

    def test_repeat_and_additivity_metrics(self):
        a=np.array([[1.,2.],[1.,2.],[1.,2.]])
        rep,add,_=floor_metrics(a,np.array([3.,4.]),np.array([4.,6.]))
        self.assertEqual(rep,0.);self.assertEqual(add,0.)
        a[2,0]+=1e-6
        rep,add,_=floor_metrics(a,np.array([3.,4.]),np.array([4.,6.]))
        self.assertGreater(rep,0.)

    def test_v1_selection_has_five_load_and_two_source_cases(self):
        folder=self.folder();selected=selection(prepare_run(),folder)
        self.assertEqual(sum(r['stage']=='E2' for r in selected),5)
        self.assertEqual(sum(r['stage']=='E3' for r in selected),2)
        self.assertTrue(all(r['new_max_iter']==r['original_iteration_max']+10 for r in selected))


if __name__=='__main__':unittest.main()
