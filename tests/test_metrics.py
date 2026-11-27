import unittest
import numpy as np
from mri.metrics import binary_overlap


class OverlapTests(unittest.TestCase):
    def test_partial_overlap(self):
        dice,iou=binary_overlap(np.array([1,1,0,0]),np.array([1,0,1,0]))
        self.assertAlmostEqual(dice,0.5)
        self.assertAlmostEqual(iou,1/3)

    def test_empty_and_disjoint_cases(self):
        self.assertEqual(binary_overlap(np.zeros(4),np.zeros(4)),(1.0,1.0))
        self.assertEqual(binary_overlap(np.array([1,0]),np.array([0,1])),(0.0,0.0))

    def test_invalid_inputs_rejected(self):
        for pred,target in [(np.array([.2]),np.array([1])),(np.zeros(2),np.zeros(3))]:
            with self.assertRaises(ValueError):binary_overlap(pred,target)
