"""Implementation tests, not tuning or test-set measurements."""
import unittest

import numpy as np
import torch

from cp6_flower_runtime import D, configure, cleanup, FlowerAdapter, pocket_cells
from cp6_g0 import specifications, case_id


class FlowerWiringTests(unittest.TestCase):
    def tearDown(self):
        cleanup()

    def test_sweep_is_complete_and_unique(self):
        specs = specifications()
        self.assertEqual(len(specs), 60)
        self.assertEqual(len({case_id(s) for s in specs}), 60)

    def test_closed_pocket_cells_are_exterior(self):
        for box in (D.DEFAULT_BOX, D.TIGHT_BOX):
            cells = pocket_cells(box, 8)
            self.assertGreater(len(cells), 0)
            lower = np.array([box[0], box[2]])
            length = np.array([box[1]-box[0], box[3]-box[2]])
            t = np.linspace(0, 1, 31)
            xx, yy = np.meshgrid(t, t)
            offsets = np.column_stack([xx.ravel(), yy.ravel()])
            for cell in cells:
                points = lower + length * (cell+offsets)/8
                self.assertFalse(D.inside(points).any())

    def test_merged_fft_matches_direct_for_cellwise_and_pocket_images(self):
        for box in ("default", "tight"):
            for q, enrich in ((1, False), (2, False), (4, True), (8, True), (16, True)):
                with self.subTest(box=box, q=q, enrichment=enrich):
                    spec = dict(box=box, q=q, K=2, enrichment=enrich)
                    ns, domain = configure(spec)
                    J = ns["count_images_qK"](q, 2, domain=domain)
                    alpha = np.random.default_rng(742).normal(0, .02, 1+q*q*J)
                    alpha[0] = .17
                    model = ns["LGNNModel2D"](domain, q, 2, alpha, alpha_mode="cellwise")
                    adapter = FlowerAdapter(model, domain, 16)
                    self.assertLess(adapter.sparse_direct_check(), 1e-11)
                    self.assertEqual(adapter.corrector0(np.zeros((1, 2)), adapter.X[:5]).shape, (1, 5))
                    self.assertEqual(adapter.S0_apply(np.ones((2, len(adapter.X)))).dtype, torch.float64)
                    if box == "tight":
                        self.assertEqual(adapter.plan["freespace_self_scheme"], "analytic-rectangle-cell")
                    del adapter, model
                    cleanup()


if __name__ == "__main__":
    unittest.main()
