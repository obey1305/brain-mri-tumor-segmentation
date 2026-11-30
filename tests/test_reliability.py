import unittest
import numpy as np
from mri.reliability import partition_patients,validate_mri,summarize

class ReliabilityTests(unittest.TestCase):
 def test_new_test_excludes_historical_patients_and_folds_cover_development(self):
  p=partition_patients([str(i) for i in range(40)],['0','1'],test_count=10)
  self.assertFalse(set(p['test'])&{'0','1'})
  self.assertFalse(set(p['test'])&set(p['development']))
  self.assertEqual(sum(p['validation_folds'],[]).__len__(),len(set(sum(p['validation_folds'],[]))))
  self.assertEqual(set(sum(p['validation_folds'],[])),set(p['development']))
 def test_flat_nonfinite_wrong_channels_rejected(self):
  for a in (np.zeros((64,64,3)),np.full((64,64,3),np.nan),np.zeros((64,64))):
   with self.assertRaises(ValueError):validate_mri(a)
 def test_false_positive_report_does_not_hide_negative_slices(self):
  r=summarize([dict(patient_id='a',dice=0.,iou=0.,reference_pixels=0,predicted_pixels=2,fp=2,fn=0)])
  self.assertEqual(r['negative_slice_false_positive_rate'],1)
  self.assertEqual(r['mean_patient_dice'],0)
