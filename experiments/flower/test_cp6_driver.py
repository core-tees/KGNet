"""Test the conformance gate without solving a PDE or fitting a model."""
import copy
import unittest

from cp6_driver import MATERIALS, numeric_comparison, read_json


class ConformanceComparisonTests(unittest.TestCase):
    def setUp(self):
        self.expected = read_json(MATERIALS/"cp6_conformance_expected.json")

    def test_identical_values_pass(self):
        result = numeric_comparison(self.expected, self.expected)
        self.assertEqual(len(result), 88)
        self.assertTrue(result.passed.all())

    def test_clocks_are_not_numerical_targets(self):
        changed = copy.deepcopy(self.expected)
        changed["H1"]["t_ref_s"] = 1e6
        changed["H1"]["t_loads_s"] = 1e6
        self.assertTrue(numeric_comparison(changed, self.expected).passed.all())

    def test_absolute_tolerance_is_not_silently_added(self):
        changed = copy.deepcopy(self.expected)
        changed["H1"]["err_corr"][2] += 1e-10
        result = numeric_comparison(changed, self.expected)
        self.assertFalse(result.passed.all())
        self.assertEqual((~result.passed).sum(), 1)

    def test_iteration_counts_must_match(self):
        changed = copy.deepcopy(self.expected)
        changed["H1"]["iters_src"][0] += 1
        self.assertFalse(numeric_comparison(changed, self.expected).passed.all())

    def test_mismatched_field_names_are_rejected(self):
        changed = copy.deepcopy(self.expected)
        del changed["H1"]
        with self.assertRaises(ValueError):
            numeric_comparison(changed, self.expected)


if __name__ == "__main__":
    unittest.main()
