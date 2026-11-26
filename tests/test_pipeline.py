import unittest
import numpy as np
import torch
from mri.pipeline import preprocess_pair, split_patients, build_model


class PipelineTests(unittest.TestCase):
    def test_preprocessing_preserves_binary_labels_and_normalizes_channels(self):
        image=np.zeros((8,8,3),dtype=np.uint8)
        image[1:7,1:7]=np.arange(36).reshape(6,6,1)+1
        mask=np.zeros((8,8),dtype=np.uint8);mask[2:6,2:6]=255
        x,y=preprocess_pair(image,mask,size=(16,16))
        self.assertEqual(x.shape,(3,16,16));self.assertEqual(y.shape,(1,16,16))
        self.assertEqual(set(torch.unique(y).tolist()),{0.,1.})
        self.assertTrue(torch.isfinite(x).all())
        original,_=preprocess_pair(image,mask,size=(8,8))
        self.assertAlmostEqual(float(original[:,image[...,0]>0].mean()),0,places=5)

    def test_patient_splits_are_disjoint_reproducible_and_cover_all_samples(self):
        records=[{'patient_id':f'p{i}','image':f'{i}_{j}.tif'} for i in range(5) for j in range(2)]
        splits=split_patients(records,seed=36)
        self.assertEqual(splits,split_patients(records,seed=36))
        groups=[{r['patient_id'] for r in rows} for rows in splits.values()]
        self.assertEqual(sorted(map(len,groups)),[1,1,3])
        self.assertFalse(groups[0]&groups[1] or groups[1]&groups[2] or groups[0]&groups[2])
        self.assertEqual(sum(map(len,splits.values())),10)

    def test_one_patient_cannot_make_three_independent_splits(self):
        with self.assertRaises(ValueError):split_patients([{'patient_id':'p1'}])

    def test_baseline_produces_finite_single_channel_logits_and_gradients(self):
        model=build_model()
        result=model(torch.randn(2,3,32,32))
        self.assertEqual(result.shape,(2,1,32,32))
        loss=torch.nn.functional.binary_cross_entropy_with_logits(result,torch.zeros_like(result))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_invalid_mask_and_nonfinite_image_rejected(self):
        for image,mask in [(np.full((4,4,3),np.nan),np.zeros((4,4))),
                           (np.zeros((4,4,3)),np.array([[0,1,2,0]]*4))]:
            with self.assertRaises(ValueError):preprocess_pair(image,mask)
