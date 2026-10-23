"""CPU-only E10 protocol tests, including a real cross-field reuse assertion."""
import copy
from pathlib import Path
import unittest
from unittest.mock import patch
import uuid

import numpy as np
import pandas as pd

import cp6_e10 as E
from cp6_driver import MATERIALS,read_json


class Tests(unittest.TestCase):
    def expected(self):
        return read_json(MATERIALS/'cp6_conformance_expected.json')

    def test_amendment1_comparator_not_relative_error_score(self):
        expected=self.expected();actual=copy.deepcopy(expected)
        field=next(iter(expected));actual[field]['err_load'][0]+=5e-9
        actual[field]['relres']=1e-10
        self.assertTrue(E.conformance_compare(expected,actual).passed.all())
        actual[field]['err_load'][0]+=2e-8
        self.assertFalse(E.conformance_compare(expected,actual).passed.all())

    def test_iteration_counts_and_true_residual_gate_remain_strict(self):
        expected=self.expected();actual=copy.deepcopy(expected)
        field=next(iter(expected));actual[field]['iters_src'][0]+=1
        self.assertFalse(E.conformance_compare(expected,actual).passed.all())
        actual=copy.deepcopy(expected);actual[field]['relres']=1.1e-8
        self.assertFalse(E.conformance_compare(expected,actual).passed.all())

    def candidate(self,Ns,A,b,median=.002,p95=.01):
        return dict(method='M-V',M=64,N_s=Ns,eta=1.,status='ok',A=A,b=b,
                    err_corrector_median=median,err_corrector_p95=p95)

    def test_matching_requires_both_point_statistics(self):
        rows=[self.candidate(32,.1,.0001,p95=.1),self.candidate(64,.2,.001)]
        best=E.choose(rows,'M-V',64,dict(median=.005,p95=.02))
        self.assertTrue(best['matched']);self.assertEqual(best['N_s'],64)

    def test_dominator_then_A_plus_1000b(self):
        rows=[self.candidate(32,1.,.001),self.candidate(64,.5,.003)]
        best=E.choose(rows,'M-V',64,dict(median=.005,p95=.02))
        self.assertEqual(best['N_s'],32)
        rows.append(self.candidate(128,.4,.0009))
        best=E.choose(rows,'M-V',64,dict(median=.005,p95=.02))
        self.assertEqual(best['N_s'],128)
        self.assertIn('No worse',best['selection_reason'])

    def test_no_match_is_explicit(self):
        rows=[self.candidate(32,.1,.001,median=.1,p95=.3)]
        best=E.choose(rows,'M-V',64,dict(median=.005,p95=.02))
        self.assertFalse(best['matched']);self.assertIn('No matching',best['selection_reason'])

    def test_cross_field_stage_reuses_one_operator_instance(self):
        out=Path(__file__).parent/'test_artifacts'/('e10_reuse_'+uuid.uuid4().hex[:10])
        out.mkdir(parents=True)
        op=object();kv=object();seen=[]
        chosen=dict(method='B1-V',M=64,N_s=32,eta=1.,status='ok')
        def fake_evaluate(source,directory,spec,coefficient,cross,shared):
            self.assertTrue(cross);seen.append(shared[0])
            return dict(field=coefficient.name,status='ok',projected_residual_met=True,gmres_final_residual_max=1e-9)
        with patch.object(E,'measure_classical_floor',return_value=dict(tau=1e-6)),\
             patch.object(E,'offline',return_value=dict(A=.01)),\
             patch.object(E,'ClassicalLaplace',return_value=op) as build,\
             patch.object(E,'solver',return_value=kv),\
             patch.object(E,'evaluate',side_effect=fake_evaluate),\
             patch.object(E,'pause'),patch.object(E,'cleanup'),patch.object(E,'delivery'):
            E.all_fields(out,out,[chosen])
            self.assertEqual(build.call_count,1)
        self.assertEqual(len(seen),30);self.assertTrue(all(v is op for v in seen))
        self.assertEqual(len(pd.read_csv(out/'e10c_classical_all_fields.csv')),30)


if __name__=='__main__':unittest.main()
