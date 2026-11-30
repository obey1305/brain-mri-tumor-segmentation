import unittest
import numpy as np
import torch
from mri.inference import sync_upload,predict_mask

class InferenceTests(unittest.TestCase):
 def test_rerun_preserves_result_and_new_upload_clears_it(self):
  state={'upload_key':'a','prediction':123,'confirmed_modalities':True}
  sync_upload(state,'a');self.assertEqual(state['prediction'],123)
  sync_upload(state,'b');self.assertNotIn('prediction',state);self.assertNotIn('confirmed_modalities',state)
 def test_prediction_matches_original_dimensions(self):
  class Constant(torch.nn.Module):
   def forward(self,x):return torch.ones((1,1,128,128))
  result=predict_mask(Constant(),np.zeros((90,170,3),dtype=np.uint8))
  self.assertEqual(result.shape,(90,170));self.assertTrue((result==1).all())
